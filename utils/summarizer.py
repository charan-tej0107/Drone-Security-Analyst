"""Bonus – Video / session summarisation.

`build_summary` produces a structured digest of a session straight from the
database (works offline). `narrative_summary` optionally asks Claude to turn
that digest into a short analyst briefing.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

import pandas as pd

import config
from database.db import Database
from models import SEVERITY_ORDER


def _span(t0: str, t1: str) -> str:
    """'23:30–00:25', or with seconds for clips shorter than two minutes ('23:58:00–23:58:04')."""
    a, b = datetime.fromisoformat(t0), datetime.fromisoformat(t1)
    fmt = "%H:%M:%S" if (b - a).total_seconds() < 120 else "%H:%M"
    return f"{a:{fmt}}–{b:{fmt}}"


def _n(n: int, word: str) -> str:
    """'1 frame', '3 frames'."""
    return f"{n} {word}{'' if n == 1 else 's'}"


def _times(n: int) -> str:
    return {1: "once", 2: "twice"}.get(n, f"{n} times")


def _hm(ts: str) -> str:
    return datetime.fromisoformat(ts).strftime("%H:%M")


def build_summary(db: Database, session_id: Optional[str]) -> dict:
    st = db.stats(session_id)
    frames, objs, events, alerts = (db.frames(session_id), db.objects(session_id),
                                    db.events(session_id), db.alerts(session_id))
    if frames.empty:
        return {"empty": True, "stats": st}

    threat = "none"
    if not alerts.empty:
        threat = max(alerts["severity"], key=lambda s: SEVERITY_ORDER[s])

    # objects of interest: by sightings, with visit counts
    interest = []
    if not objs.empty:
        for sig, g in objs.groupby("signature"):
            ts = pd.to_datetime(g["ts"]).sort_values()
            interest.append({
                "object": g["label"].iloc[-1], "category": g["category"].iloc[0],
                "sightings": int(g["frame_id"].nunique()),
                "max_in_frame": int(g.groupby("frame_id").size().max()),
                "visits": int(1 + (ts.diff() > pd.Timedelta(minutes=8)).sum()),
                "zones": sorted(g["zone"].unique()), "first": ts.iloc[0].strftime("%H:%M"),
                "last": ts.iloc[-1].strftime("%H:%M"),
                "authorized": sig in config.RULES.authorized_signatures,
                "alerts": int((alerts["signature"] == sig).sum()) if not alerts.empty else 0,
            })
        interest.sort(key=lambda d: (-d["alerts"], -d["sightings"]))

    timeline = [{"ts": r.ts, "kind": "event", "text": r.description, "frame_id": int(r.frame_id)}
                for r in events.itertuples()]
    timeline += [{"ts": r.ts, "kind": r.severity, "text": r.message, "frame_id": int(r.frame_id)}
                 for r in alerts.itertuples()]
    timeline.sort(key=lambda e: (e["ts"], e["kind"] != "event"))
    for e in timeline:
        e["time"] = _hm(e.pop("ts"))

    recs = []
    if not alerts.empty:
        top = alerts.copy()
        top["rank"] = top["severity"].map(SEVERITY_ORDER)
        for rule, g in top.sort_values("rank", ascending=False).groupby("rule", sort=False):
            recs.append({"rule": rule, "severity": g["severity"].iloc[0], "count": len(g),
                         "action": g["recommendation"].iloc[0]})
        recs.sort(key=lambda r: -SEVERITY_ORDER[r["severity"]])

    key_alerts = alerts.assign(rank=alerts["severity"].map(SEVERITY_ORDER)).sort_values(
        ["rank", "ts"], ascending=[False, True]).head(5) if not alerts.empty else alerts

    headline = (f"Patrol {_span(st['start'], st['end'])}: {st['frames']} frames, "
                f"{st['unique_objects']} distinct objects, {st['alerts']} alerts "
                f"(threat level: {threat.upper()}).")
    return {
        "empty": False, "stats": st, "threat_level": threat, "headline": headline,
        "objects_of_interest": interest, "timeline": timeline, "recommendations": recs,
        "key_alerts": [{"time": _hm(r.ts), "severity": r.severity, "zone": r.zone, "message": r.message,
                        "frame_id": int(r.frame_id)} for r in key_alerts.itertuples()],
        "zones": frames.groupby("zone")["object_count"].sum().sort_values(ascending=False).to_dict(),
    }


_RULE_VERB = {
    "perimeter_breach": "attempted entry", "restricted_zone": "entered a restricted zone", "loitering": "loitered",
    "after_hours_activity": "was active after hours", "repeated_vehicle": "kept returning",
    "vehicle_after_hours": "arrived after hours", "animal_activity": "wandered near the perimeter",
}


def one_sentence_summary(s: dict) -> str:
    """A single-sentence summary of the session (assignment bonus feature)."""
    if s.get("empty"):
        return "No frames were recorded."
    st = s["stats"]
    span = _span(st["start"], st["end"])
    parts = []
    for o in [o for o in s["objects_of_interest"] if not o["authorized"]][:3]:
        if o["alerts"]:
            zs = o["zones"][:3]
            zones = zs[0] if len(zs) == 1 else ", ".join(zs[:-1]) + " and " + zs[-1]
            who = o["object"]
            if o.get("max_in_frame", 1) > 1:
                who = f"up to {o['max_in_frame']} {'people' if o['category'] == 'person' else who + 's'} at once"
            parts.append(f"{who} {'were' if o.get('max_in_frame', 1) > 1 else 'was'} flagged at {zones} "
                         f"({_n(o['sightings'], 'frame')}, {_n(o['visits'], 'visit')})")
        elif o["category"] == "vehicle":
            parts.append(f"{o['object']} was seen {_times(o['sightings'])}")
    if not parts:
        return (f"Between {span} the drone analysed {st['frames']} frames and saw "
                f"{st['unique_objects']} distinct objects with no security concerns.")
    lead = parts[0][0].upper() + parts[0][1:]
    rest = (", while " + " and ".join(parts[1:])) if len(parts) > 1 else ""
    return (f"{lead}{rest} during the {span} patrol ({st['frames']} frames, {st['alerts']} alerts, "
            f"threat level {s['threat_level']}).")


def summary_markdown(s: dict, compact: bool = False) -> str:
    if s.get("empty"):
        return "No frames recorded yet."
    lines = [f"**{s['headline']}**", ""]
    if s["key_alerts"]:
        lines.append("**Key alerts**")
        lines += [f"- `{a['time']}` **{a['severity'].upper()}** · {a['zone']} – {a['message']}"
                  for a in s["key_alerts"]]
        lines.append("")
    sus = [o for o in s["objects_of_interest"] if not o["authorized"]][:4]
    if sus:
        lines.append("**Objects of interest**")
        crowd = lambda o: f" (up to {o['max_in_frame']} at once)" if o.get("max_in_frame", 1) > 1 else ""
        lines += [f"- {o['object']}{crowd(o)}: {_n(o['sightings'], 'sighting')} / {_n(o['visits'], 'visit')}, "
                  f"{o['first']}–{o['last']}, zones: {', '.join(o['zones'])}" for o in sus]
        lines.append("")
    if s["recommendations"] and not compact:
        lines.append("**Recommended actions**")
        lines += [f"- *{r['rule'].replace('_', ' ')}* ({r['count']}×): {r['action']}" for r in s["recommendations"]]
    elif s["recommendations"]:
        lines.append(f"**Next action:** {s['recommendations'][0]['action']}")
    return "\n".join(lines).strip()


def narrative_summary(s: dict) -> Optional[str]:
    """Ask Claude for a short shift-handover briefing (None if unavailable)."""
    if s.get("empty") or not config.claude_available():
        return None
    import json

    import anthropic

    client = anthropic.Anthropic()
    digest = {k: s[k] for k in ("headline", "key_alerts", "objects_of_interest", "recommendations", "zones")}
    digest["timeline"] = s["timeline"][:60]
    resp = client.messages.create(
        model=config.CLAUDE_MODEL,
        max_tokens=4000,
        output_config={"effort": "low"},
        system=("You write shift-handover briefings for a site security team. Use only the facts given. "
                "Write 4-7 short sentences of plain prose, most serious incident first, with times, then one "
                "line starting 'Recommended:' with the next action."),
        messages=[{"role": "user", "content": "Session digest (JSON):\n" + json.dumps(digest, default=str)}],
    )
    if resp.stop_reason == "refusal":
        return None
    return "\n".join(b.text for b in resp.content if b.type == "text").strip() or None
