"""LangChain tools that give the analyst agent read access to the surveillance DB.

The same tool objects are used by every agent backend (Claude, Ollama via
LangGraph, and the offline rule-based planner), so answers are always grounded
in the indexed frames, events and alerts.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
from langchain_core.tools import BaseTool, tool

from database.db import Database
from database.frame_indexer import FrameIndexer
from detection.object_detection import TRUCK_WORDS, VAN_WORDS, is_entry


class AgentContext:
    """Session-scoped helpers shared by the tools."""

    def __init__(self, db: Database, session_id: Optional[str]) -> None:
        self.db = db
        self.session_id = session_id
        self.indexer = FrameIndexer(db)

    def bounds(self) -> tuple[Optional[datetime], Optional[datetime]]:
        s = self.db.stats(self.session_id)
        if not s["start"]:
            return None, None
        return datetime.fromisoformat(s["start"]), datetime.fromisoformat(s["end"])

    def parse_time(self, value: str, is_end: bool = False) -> Optional[datetime]:
        """Accept ISO timestamps, 'HH:MM', '12:01 AM', 'midnight', 'noon'."""
        if not value:
            return None
        v = value.strip().lower()
        try:
            return datetime.fromisoformat(value.strip())
        except ValueError:
            pass
        v = {"midnight": "00:00", "noon": "12:00"}.get(v, v)
        m = re.match(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$", v)
        if not m:
            return None
        h, mi, ap = int(m.group(1)), int(m.group(2) or 0), m.group(3)
        if ap == "pm" and h < 12:
            h += 12
        if ap == "am" and h == 12:
            h = 0
        t0, t1 = self.bounds()
        base = t0 or datetime.now()
        cands = [base.replace(hour=h % 24, minute=mi, second=59 if is_end else 0, microsecond=0) + timedelta(days=d)
                 for d in (-1, 0, 1)]
        if t0 and t1:  # choose the candidate closest to the session window
            mid = t0 + (t1 - t0) / 2
            return min(cands, key=lambda c: abs((c - mid).total_seconds()))
        return cands[1]

    @staticmethod
    def _clock(value: str) -> Optional[tuple[int, int]]:
        v = {"midnight": "00:00", "noon": "12:00"}.get(value.strip().lower(), value.strip().lower())
        m = re.match(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$", v)
        if not m:
            return None
        h, mi, ap = int(m.group(1)), int(m.group(2) or 0), m.group(3)
        if ap == "pm" and h < 12:
            h += 12
        if ap == "am" and h == 12:
            h = 0
        return h % 24, mi

    def _frame_times(self) -> list[datetime]:
        if not hasattr(self, "_ft"):
            f = self.db.frames(self.session_id)
            self._ft = sorted(datetime.fromisoformat(ts) for ts in f["ts"]) if not f.empty else []
        return self._ft

    def resolve_window(self, start: str = "", end: str = "") -> tuple[Optional[datetime], Optional[datetime]]:
        """Turn a clock-time window into absolute datetimes inside a (possibly multi-day) session.

        'between 23:55 and 00:05' becomes the occurrence of that window that covers the most frames, with the
        end rolled past midnight when needed. ISO timestamps are used as given."""
        def iso(v: str) -> Optional[datetime]:
            try:
                return datetime.fromisoformat(v.strip()) if v else None
            except ValueError:
                return None

        s_iso, e_iso = iso(start), iso(end)
        if (start and s_iso) or (end and e_iso):
            return s_iso or self.parse_time(start), e_iso or self.parse_time(end, True)
        cs, ce = (self._clock(start) if start else None), (self._clock(end) if end else None)
        times = self._frame_times()
        if not times or (cs is None and ce is None):
            return self.parse_time(start), self.parse_time(end, True)
        days = sorted({t.date() for t in times})
        days = [days[0] - timedelta(days=1), *days]
        best, best_n = (None, None), -1
        for d in days:
            day0 = datetime.combine(d, datetime.min.time())
            s = day0.replace(hour=cs[0], minute=cs[1]) if cs else None
            if ce:
                e = day0.replace(hour=ce[0], minute=ce[1], second=59)
                if s is not None and e < s:
                    e += timedelta(days=1)  # window crosses midnight
            else:
                e = None
            lo, hi = s or times[0], e or times[-1]
            n = sum(lo <= t <= hi for t in times)
            if n > best_n:
                best, best_n = (s, e), n
        return best


def _fmt_ts(ts: str) -> str:
    try:
        return datetime.fromisoformat(ts).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return ts


def _vehicle_filter(df: pd.DataFrame, vtype: str) -> pd.DataFrame:
    if not vtype or df.empty:
        return df
    words = {"truck": TRUCK_WORDS, "pickup": TRUCK_WORDS, "van": VAN_WORDS}.get(vtype.lower(), (vtype.lower(),))
    text = (df["label"].fillna("") + " " + df.get("make", pd.Series("", index=df.index)).fillna("")).str.lower()
    return df[text.apply(lambda t: any(w in t for w in words))]


def build_tools(ctx: AgentContext) -> list[BaseTool]:
    db, sid = ctx.db, ctx.session_id

    def _window(df: pd.DataFrame, start_time: str, end_time: str) -> pd.DataFrame:
        s, e = ctx.resolve_window(start_time, end_time)
        if s is not None:
            df = df[pd.to_datetime(df["ts"]) >= s]
        if e is not None:
            df = df[pd.to_datetime(df["ts"]) <= e]
        return df

    @tool
    def get_session_overview() -> str:
        """Get headline statistics for the current surveillance session: time span, number of frames,
        detections, unique objects, events and alerts (by severity), plus activity per zone."""
        st = db.stats(sid)
        alerts = db.alerts(sid)
        frames = db.frames(sid)
        sev = alerts["severity"].value_counts().to_dict() if not alerts.empty else {}
        zones = frames.groupby("zone")["object_count"].sum().to_dict() if not frames.empty else {}
        return json.dumps({**st, "alerts_by_severity": sev, "detections_by_zone": zones}, default=str)

    @tool
    def search_frames(query: str = "", category: str = "", color: str = "", zone: str = "",
                      start_time: str = "", end_time: str = "", limit: int = 15) -> str:
        """Full-text search over indexed video frames (descriptions + detected objects).
        Args: query – free text like 'blue truck' or 'person near gate'; category – person|vehicle|animal;
        color – e.g. 'blue'; zone – Main Gate|Parking Lot|Office|Warehouse|Loading Dock|Back Fence;
        start_time/end_time – 'HH:MM' or ISO timestamp; limit – max rows."""
        s, e = ctx.resolve_window(start_time, end_time)
        df = ctx.indexer.search(query, category, color, zone, s, e, sid, limit=200)
        if df.empty and query and (category or color or zone or s or e):  # relax text if other filters given
            df = ctx.indexer.search("", category, color, zone, s, e, sid, limit=200)
        rows = [{"frame_id": int(r.frame_id), "time": _fmt_ts(r.ts), "zone": r.zone, "description": r.description}
                for r in df.head(limit).itertuples()]
        return json.dumps({"matches": len(df), "frames": rows})

    @tool
    def list_events(category: str = "", vehicle_type: str = "", color: str = "", zone: str = "",
                    event_type: str = "", start_time: str = "", end_time: str = "", limit: int = 30) -> str:
        """List logged security events (first sightings, re-appearances, zone changes) in time order.
        Args: category – person|vehicle|animal; vehicle_type – truck|van|car; color; zone;
        event_type – object_detected|object_reappeared|zone_change; start_time/end_time – 'HH:MM' or ISO."""
        df = db.events(sid)
        objs = db.objects(sid)[["signature", "make", "color"]].drop_duplicates("signature")
        df = df.merge(objs, on="signature", how="left")
        if category:
            df = df[df["category"] == category.lower()]
        if color:
            df = df[df["color"].fillna("").str.lower() == color.lower()]
        if zone:
            df = df[df["zone"].str.lower() == zone.lower()]
        if event_type:
            df = df[df["event_type"] == event_type]
        df = _vehicle_filter(df, vehicle_type)
        df = _window(df, start_time, end_time)
        rows = [{"time": _fmt_ts(r.ts), "frame_id": int(r.frame_id), "type": r.event_type, "zone": r.zone,
                 "object": r.label, "description": r.description} for r in df.head(limit).itertuples()]
        return json.dumps({"count": len(df), "events": rows})

    @tool
    def list_alerts(severity: str = "", rule: str = "", zone: str = "", start_time: str = "",
                    end_time: str = "", limit: int = 30) -> str:
        """List security alerts, newest first.
        Args: severity – low|medium|high|critical (returns that level and above);
        rule – loitering|restricted_zone|perimeter_breach|repeated_vehicle|after_hours_activity|
        vehicle_after_hours|animal_activity|vlm_flag|low_battery; zone; start_time/end_time."""
        df = db.alerts(sid)
        order = ["low", "medium", "high", "critical"]
        if severity and severity.lower() in order:
            df = df[df["severity"].isin(order[order.index(severity.lower()):])]
        if rule:
            df = df[df["rule"] == rule]
        if zone:
            df = df[df["zone"].str.lower() == zone.lower()]
        df = _window(df, start_time, end_time)
        rows = [{"time": _fmt_ts(r.ts), "severity": r.severity, "rule": r.rule, "zone": r.zone,
                 "message": r.message, "recommendation": r.recommendation, "frame_id": int(r.frame_id)}
                for r in df.head(limit).itertuples()]
        return json.dumps({"count": len(df), "alerts": rows})

    @tool
    def object_history(keyword: str = "", category: str = "", zone: str = "") -> str:
        """Track history of recognised objects across frames: how many times and when each object
        (e.g. 'Ford F150', 'hoodie', 'van') was seen, number of separate visits, entries and zones visited.
        Args: keyword – matched against label/make/colour; category – person|vehicle|animal;
        zone – only sightings in this zone (e.g. 'Garage')."""
        objs = db.objects(sid)
        if objs.empty:
            return json.dumps({"objects": []})
        if category:
            objs = objs[objs["category"] == category.lower()]
        if zone:
            objs = objs[objs["zone"].str.lower() == zone.lower()]
        if keyword:
            kw = keyword.lower()
            words = TRUCK_WORDS if kw in ("truck", "pickup") else VAN_WORDS if kw == "van" else (kw,)
            text = (objs["label"] + " " + objs["make"] + " " + objs["color"]).str.lower()
            objs = objs[text.apply(lambda t: any(w in t for w in words))]
        ev = db.events(sid)
        out = []
        for sig, g in objs.groupby("signature"):
            g = g.assign(t_=pd.to_datetime(g["ts"])).sort_values("t_")
            ts = g["t_"]
            visit_no = (ts.diff() > pd.Timedelta(minutes=8)).cumsum()
            visits = int(visit_no.max() + 1)
            # an entry = first frame of a visit whose activity says entering/arriving (once per visit)
            entries = [f"{r.t_:%H:%M} at {r.zone}" for _, v in g.groupby(visit_no)
                       for r in v[v["activity"].fillna("").apply(is_entry)].head(1).itertuples()]
            out.append({
                "entries": entries,
                "object": g["label"].iloc[-1], "signature": sig, "visits": visits,
                "sightings": int(g["frame_id"].nunique()),
                "max_in_frame": int(g.groupby("frame_id").size().max()),
                "first_seen": ts.iloc[0].strftime("%Y-%m-%d %H:%M"),
                "last_seen": ts.iloc[-1].strftime("%Y-%m-%d %H:%M"),
                "zones": g["zone"].value_counts().to_dict(),
                "activities": list(dict.fromkeys(a for a in g["activity"] if a))[:6],
                "events": int((ev["signature"] == sig).sum()) if not ev.empty else 0,
            })
        out.sort(key=lambda d: -d["sightings"])
        return json.dumps({"objects": out})

    @tool
    def zone_activity(zone: str = "") -> str:
        """Per-zone activity breakdown: frames captured, detections by category and alerts.
        Args: zone – optional single zone name."""
        frames, objs, alerts = db.frames(sid), db.objects(sid), db.alerts(sid)
        zones = [zone] if zone else sorted(frames["zone"].unique()) if not frames.empty else []
        out = {}
        for z in zones:
            o = objs[objs["zone"] == z]
            a = alerts[alerts["zone"] == z]
            out[z] = {"frames": int((frames["zone"] == z).sum()),
                      "detections": o["category"].value_counts().to_dict(),
                      "alerts": a["severity"].value_counts().to_dict()}
        return json.dumps(out)

    return [get_session_overview, search_frames, list_events, list_alerts, object_history, zone_activity]
