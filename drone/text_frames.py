"""Text-described frames + telemetry, in the format used by the assignment brief.

Accepted line formats (one frame per line, blank lines and '#' comments ignored):

    Frame 1: Blue truck at gate
    Frame 2 | Time: 00:01 | Location: Gate | Person in black hoodie loitering
    Time: 12:00, Location: Garage, Frame: Blue Ford F150 parked
    00:05 Back Fence - person climbing fence

Missing times continue one minute after the previous frame; missing locations are inferred from the
text ("... at gate") or carried over from the previous frame. Times that go backwards roll over to the
next day, so a script can cross midnight.

A JSON list of {"frame", "time", "location", "description"} objects is accepted too.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Optional

import config

LOCATION_ALIASES = {
    "main gate": "Main Gate", "gate": "Main Gate", "entrance": "Main Gate", "front gate": "Main Gate",
    "garage": "Garage", "parking lot": "Parking Lot", "parking": "Parking Lot", "car park": "Parking Lot",
    "office": "Office", "reception": "Office", "warehouse": "Warehouse", "loading dock": "Loading Dock",
    "dock": "Loading Dock", "back fence": "Back Fence", "fence": "Back Fence", "perimeter": "Back Fence",
    "backyard": "Back Fence", "back door": "Warehouse",
}


@dataclass
class TextFrame:
    index: int
    timestamp: datetime
    zone: str
    text: str
    raw: str


def normalise_location(loc: str) -> str:
    loc = (loc or "").strip().lower()
    if not loc:
        return ""
    for z in config.ZONES:
        if z.lower() == loc:
            return z
    for alias in sorted(LOCATION_ALIASES, key=len, reverse=True):
        if alias in loc:
            return LOCATION_ALIASES[alias]
    return loc.title()


def _infer_location(text: str) -> str:
    m = re.search(r"\b(?:at|near|by|in|inside|outside|on)\s+(?:the\s+)?([a-z ]{3,20}?)(?:[,.;]|$)", text.lower())
    if m:
        z = normalise_location(m.group(1))
        if z in config.ZONES:
            return z
    for alias in sorted(LOCATION_ALIASES, key=len, reverse=True):
        if re.search(rf"\b{alias}\b", text.lower()):
            return LOCATION_ALIASES[alias]
    return ""


def _parse_time(s: str) -> Optional[tuple[int, int]]:
    m = re.match(r"^\s*(\d{1,2}):(\d{2})(?::\d{2})?\s*(am|pm)?\s*$", s.strip().lower())
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2))
    if m.group(3) == "pm" and h < 12:
        h += 12
    if m.group(3) == "am" and h == 12:
        h = 0
    return h, mi


def _fields(line: str) -> dict:
    """Pull Frame/Time/Location/description out of one line."""
    out: dict = {}
    rest = line.strip()
    m = re.match(r"^\s*frame\s*#?\s*(\d+)\s*[:|\-]?\s*", rest, re.I)
    if m:
        out["frame"] = int(m.group(1))
        rest = rest[m.end():]
    for key in ("time", "location", "loc", "zone", "frame", "description", "desc", "event"):
        mm = re.search(rf"\b{key}\s*[:=]\s*(.+?)(?=\s*(?:[|,;]\s*)?\b(?:time|location|loc|zone|frame|description|"
                       rf"desc|event)\b\s*[:=]|\s*\|\s*|$)", rest, re.I)
        if mm:
            val = mm.group(1).strip().strip("|,; ")
            k = {"loc": "location", "zone": "location", "desc": "description", "event": "description"}.get(key, key)
            if k == "frame" and val.isdigit():
                out["frame"] = int(val)
            elif k == "frame":
                out["description"] = val
            else:
                out[k] = val
            rest = rest[:mm.start()] + " | " + rest[mm.end():]
    leftovers = [p.strip(" ,;-") for p in re.split(r"\s*\|\s*", rest) if p.strip(" ,;-")]
    if "time" not in out and leftovers:  # "00:05 Back Fence - person climbing fence"
        mt = re.match(r"^(\d{1,2}:\d{2}(?:\s*[ap]m)?)\s+(.*)$", leftovers[0], re.I)
        if mt:
            out["time"] = mt.group(1)
            leftovers[0] = mt.group(2)
            ml = re.match(r"^(.+?)\s+-\s+(.*)$", leftovers[0])
            if ml and normalise_location(ml.group(1)) in config.ZONES:
                out.setdefault("location", ml.group(1))
                leftovers[0] = ml.group(2)
    if "description" not in out and leftovers:
        out["description"] = "; ".join(leftovers)
    return out


def parse_script(script: str, base_date: Optional[date] = None, default_start: str = "23:30") -> list[TextFrame]:
    """Parse a text script (or JSON) into time-ordered frames."""
    base_date = base_date or (datetime.now().date() - timedelta(days=1))
    script = script.strip()
    rows: list[dict]
    if script.startswith("["):
        rows = [{"frame": r.get("frame"), "time": r.get("time", ""), "location": r.get("location", ""),
                 "description": r.get("description", "")} for r in json.loads(script)]
        raws = [json.dumps(r) for r in rows]
    else:
        lines = [ln for ln in script.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        rows, raws = [_fields(ln) for ln in lines], lines

    frames: list[TextFrame] = []
    # Frames before the first explicit time are placed one minute apart, ending one minute before it
    # (so "Frame 1: Blue truck at gate" followed by "Time: 12:00 ..." is stamped 11:59, not 23:30).
    first_timed = next((i for i, r in enumerate(rows) if _parse_time(str(r.get("time") or ""))), None)
    if first_timed:
        fh, fm = _parse_time(str(rows[first_timed]["time"]))
        lead = datetime.combine(base_date, datetime.min.time()).replace(hour=fh, minute=fm)
        lead -= timedelta(minutes=first_timed)
        default_start = f"{lead:%H:%M}"
        if lead.date() < base_date:
            base_date = lead.date()
    h0, m0 = _parse_time(default_start) or (23, 30)
    current = datetime.combine(base_date, datetime.min.time()).replace(hour=h0, minute=m0)
    prev: Optional[datetime] = None
    zone = "Main Gate"
    for i, (r, raw) in enumerate(zip(rows, raws, strict=True)):
        t = _parse_time(str(r.get("time") or ""))
        if t:
            cand = current.replace(hour=t[0], minute=t[1])
            if prev and cand < prev:
                cand += timedelta(days=1)  # crossed midnight
            current = cand
        elif prev is not None:
            current = prev + timedelta(minutes=1)
        text = (r.get("description") or "").strip()
        zone = normalise_location(r.get("location", "")) or _infer_location(text) or zone
        frames.append(TextFrame(i, current, zone, text, raw.strip()))
        prev = current
    return frames


SAMPLE_SCRIPT = """# Assignment-style text frames: Frame N | Time | Location | what the camera sees
Frame 1 | Time: 11:58 | Location: Gate | No activity, gate closed
Frame 2 | Time: 12:00 | Location: Garage | Blue Ford F150 parked outside garage
Frame 3 | Time: 12:20 | Location: Gate | Blue Ford F150 exiting through gate
Frame 4 | Time: 18:40 | Location: Gate | Blue Ford F150 entering through gate
Frame 5 | Time: 18:42 | Location: Garage | Blue Ford F150 parked outside garage
Frame 6 | Time: 21:10 | Location: Loading Dock | White delivery van unloading, worker in hi-vis vest carrying boxes
Frame 7 | Time: 23:57 | Location: Gate | Person in black hoodie standing near gate
Frame 8 | Time: 23:59 | Location: Gate | Person in black hoodie pacing outside gate
Frame 9 | Time: 00:01 | Location: Gate | Person in black hoodie loitering at gate
Frame 10 | Time: 00:04 | Location: Back Fence | Person in black hoodie climbing fence
Frame 11 | Time: 00:06 | Location: Warehouse | Person in black hoodie trying side door
Frame 12 | Time: 00:09 | Location: Warehouse | Security guard inspecting side door
Frame 13 | Time: 00:15 | Location: Gate | Blue Ford F150 entering through gate
Frame 14 | Time: 00:30 | Location: Parking Lot | Silver Toyota Corolla parked, no people
"""
