"""Object normalisation, cross-frame tracking and event generation.

The tracker recognises the *same* object across frames by its signature
(category + colour + make/descriptor) and groups sightings into *visits*: a
new visit starts when an object has not been seen for `visit_gap_minutes`.
Events are emitted on first sighting, on re-appearance (new visit) and when an
already-tracked object moves to another zone – not on every frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

from models import DetectedObject, FrameRecord, SecurityEvent

TRUCK_WORDS = ("f150", "f-150", "silverado", "ram", "tundra", "pickup", "truck", "hilux")
VAN_WORDS = ("van", "sprinter", "transit")


def vehicle_type(o: DetectedObject) -> str:
    text = f"{o.label} {o.make}".lower()
    if any(w in text for w in TRUCK_WORDS):
        return "truck"
    if any(w in text for w in VAN_WORDS):
        return "van"
    if "motorcycle" in text or "bike" in text:
        return "motorcycle"
    return "car"


def object_keywords(o: DetectedObject) -> str:
    """Extra search keywords (synonyms) indexed with each object."""
    extra = []
    if o.category == "vehicle":
        vt = vehicle_type(o)
        extra += [vt, "vehicle"] + (["pickup"] if vt == "truck" else [])
    elif o.category == "person":
        extra += ["person", "people", "human", "intruder" if "climb" in o.activity or "door" in o.activity else ""]
    elif o.category == "animal":
        extra += ["animal"]
    return " ".join(w for w in extra if w)


def normalise(o: DetectedObject) -> DetectedObject:
    o.category = (o.category or "object").lower().strip()
    o.color = (o.color or "").lower().strip()
    o.make = (o.make or "").strip()
    return o


@dataclass
class Track:
    signature: str
    label: str
    category: str
    first_seen: datetime
    last_seen: datetime
    last_zone: str
    sightings: int = 0
    visits: int = 0
    zones: dict[str, int] = field(default_factory=dict)
    # timestamps of sightings in the current zone streak (for loitering)
    zone_streak_start: Optional[datetime] = None
    zone_streak_count: int = 0
    visit_starts: list[datetime] = field(default_factory=list)
    entries: int = 0
    last_entry_visit: int = 0


ENTRY_WORDS = ("enter", "arriv", "coming in", "drives in", "driving in", "pulls in")


def is_entry(activity: str) -> bool:
    a = (activity or "").lower()
    return any(w in a for w in ENTRY_WORDS)


def log_line(o: DetectedObject, zone: str, ts: datetime, etype: str, detail: str) -> str:
    """Log line in the assignment's format: 'Blue Ford F150 spotted at Garage, 12:00.' + context."""
    verb = {"object_reappeared": "spotted again at", "zone_change": "moved to"}.get(etype, "spotted at")
    act = f" – {o.activity}" if o.activity else ""
    return f"{o.label} {verb} {zone}, {ts:%H:%M}{act} ({detail})."


class ObjectTracker:
    def __init__(self, visit_gap_minutes: float = 8.0) -> None:
        self.gap = timedelta(minutes=visit_gap_minutes)
        self.tracks: dict[str, Track] = {}

    def update(self, rec: FrameRecord) -> list[SecurityEvent]:
        ts, zone = rec.telemetry.timestamp, rec.telemetry.zone
        events: list[SecurityEvent] = []
        seen_now: set[str] = set()
        for o in rec.analysis.objects:
            normalise(o)
            sig = o.signature
            if sig in seen_now:
                continue
            seen_now.add(sig)
            tr = self.tracks.get(sig)
            if tr is None:
                tr = Track(sig, o.label, o.category, ts, ts, zone, visits=1, visit_starts=[ts],
                           zone_streak_start=ts)
                self.tracks[sig] = tr
                etype, detail = "object_detected", "first sighting"
            elif ts - tr.last_seen > self.gap:
                tr.visits += 1
                tr.visit_starts.append(ts)
                tr.zone_streak_start, tr.zone_streak_count = ts, 0
                etype, detail = "object_reappeared", f"returned – visit #{tr.visits}"
            elif zone != tr.last_zone:
                tr.zone_streak_start, tr.zone_streak_count = ts, 0
                etype, detail = "zone_change", f"moved from {tr.last_zone}"
            else:
                etype, detail = "", ""
            # count entries onto the property (once per visit), e.g. "entered twice today"
            if is_entry(o.activity) and tr.last_entry_visit != tr.visits:
                tr.entries += 1
                tr.last_entry_visit = tr.visits
                detail += f"{'; ' if detail else ''}entry #{tr.entries}"
                etype = etype or "object_entered"
            tr.sightings += 1
            tr.zone_streak_count += 1
            tr.zones[zone] = tr.zones.get(zone, 0) + 1
            tr.last_seen, tr.last_zone, tr.label = ts, zone, o.label
            if etype:
                events.append(SecurityEvent(
                    timestamp=ts, frame_id=rec.frame_id, event_type=etype, zone=zone, category=o.category,
                    signature=sig, label=o.label, description=log_line(o, zone, ts, etype, detail),
                    sighting_count=tr.sightings,
                ))
        return events

    def repeated(self, min_visits: int = 2) -> list[Track]:
        return sorted((t for t in self.tracks.values() if t.visits >= min_visits), key=lambda t: -t.visits)
