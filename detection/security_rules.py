"""Module 5 – Security rules engine.

Rules look at the current frame plus the tracker's history and raise
`Alert`s. Identical alerts (same rule + object + zone) are de-duplicated
inside a cooldown window so operators are not flooded.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Callable, Optional

import config
from detection.object_detection import ObjectTracker, vehicle_type
from models import Alert, DetectedObject, FrameRecord

RECOMMENDATIONS = {
    "after_hours_activity": "Keep the drone on station and verify identity against the staff roster.",
    "loitering": "Hold position over the subject, enable spotlight/speaker warning, notify on-site guard.",
    "restricted_zone": "Dispatch guard immediately; lock down the zone and record continuous video.",
    "perimeter_breach": "Escalate to security lead / police; track subject with the drone until handover.",
    "repeated_vehicle": "Capture licence plate on next pass and check it against the visitor log.",
    "vehicle_after_hours": "Confirm the vehicle is expected; log plate and driver.",
    "animal_activity": "Low risk – check fence integrity at this location during daytime.",
    "vlm_flag": "Review the frame manually; the vision model flagged something unusual.",
    "low_battery": "Return drone to dock for charging; schedule backup coverage.",
}


class SecurityRulesEngine:
    def __init__(self, tracker: ObjectTracker, rules: config.RuleConfig = config.RULES) -> None:
        self.tracker = tracker
        self.cfg = rules
        self._last_fired: dict[tuple, datetime] = {}
        self.rules: list[Callable[[FrameRecord], list[Alert]]] = [
            self._after_hours, self._loitering, self._restricted_zone, self._perimeter_breach,
            self._repeated_vehicle, self._vehicle_after_hours, self._animal, self._vlm_flag, self._battery,
        ]

    # ------------------------------------------------------------------ helpers
    def is_night(self, ts: datetime) -> bool:
        s, e = self.cfg.night_start_hour, self.cfg.night_end_hour
        return ts.hour >= s or ts.hour < e if s > e else s <= ts.hour < e

    def authorized(self, o: DetectedObject) -> bool:
        return o.signature in self.cfg.authorized_signatures

    def _fire(self, key: tuple, ts: datetime, once: bool = False) -> bool:
        if once:  # fire at most once per key for the whole session
            if key in self._last_fired:
                return False
            self._last_fired[key] = ts
            return True
        last = self._last_fired.get(key)
        if last and ts - last < timedelta(minutes=self.cfg.alert_cooldown_minutes):
            return False
        self._last_fired[key] = ts
        return True

    def _alert(self, rec: FrameRecord, rule: str, severity: str, msg: str, sig: str = "",
               key_extra: str = "", once: bool = False) -> list[Alert]:
        ts = rec.telemetry.timestamp
        if not self._fire((rule, sig, key_extra or rec.telemetry.zone), ts, once):
            return []
        return [Alert(ts, rec.frame_id, rule, severity, rec.telemetry.zone, msg, sig, RECOMMENDATIONS.get(rule, ""))]

    def _people(self, rec: FrameRecord) -> list[DetectedObject]:
        return [o for o in rec.analysis.objects if o.category == "person" and not self.authorized(o)]

    # ------------------------------------------------------------------ rules
    def _after_hours(self, rec):
        t = rec.telemetry
        if not self.is_night(t.timestamp):
            return []
        out = []
        for o in self._people(rec):
            sev = "high" if t.zone in self.cfg.perimeter_zones else "medium"
            out += self._alert(rec, "after_hours_activity", sev,
                               f"{o.label} detected at {t.zone} at {t.timestamp:%H:%M} (after hours).",
                               o.signature, key_extra="any")
        return out

    def _loitering(self, rec):
        out = []
        for o in self._people(rec):
            tr = self.tracker.tracks.get(o.signature)
            if not tr or tr.zone_streak_start is None:
                continue
            dur = (rec.telemetry.timestamp - tr.zone_streak_start).total_seconds() / 60
            if tr.zone_streak_count >= self.cfg.loiter_min_sightings and dur >= self.cfg.loiter_minutes:
                night = " at night" if self.is_night(rec.telemetry.timestamp) else ""
                when = rec.telemetry.timestamp.strftime("%H:%M" if dur >= 1 else "%H:%M:%S")
                span = f"{dur:.0f} min" if dur >= 1 else f"{dur * 60:.0f} s"
                out += self._alert(
                    rec, "loitering", "high",
                    f"{o.label} loitering at {rec.telemetry.zone}, {when}{night} – {tr.zone_streak_count} "
                    f"sightings over {span} (since {tr.zone_streak_start:%H:%M:%S}).",
                    o.signature, key_extra=f"{rec.telemetry.zone}|{tr.zone_streak_start.isoformat()}",
                )
        return out

    def _restricted_zone(self, rec):
        t = rec.telemetry
        if t.zone not in self.cfg.restricted_zones:
            return []
        sev = "critical" if self.is_night(t.timestamp) else "high"
        return [a for o in self._people(rec) for a in self._alert(
            rec, "restricted_zone", sev, f"{o.label} inside restricted zone '{t.zone}' ({o.activity or 'present'}).",
            o.signature)]

    def _perimeter_breach(self, rec):
        words = ("climb", "cut", "jump", "breach", "forc", "trying", "break")
        return [a for o in self._people(rec) if any(w in o.activity.lower() for w in words)
                for a in self._alert(rec, "perimeter_breach", "critical",
                                     f"Possible intrusion: {o.label} {o.activity} at {rec.telemetry.zone}.",
                                     o.signature)]

    def _repeated_vehicle(self, rec):
        out = []
        window = timedelta(hours=self.cfg.repeat_vehicle_window_hours)
        for o in rec.analysis.objects:
            if o.category != "vehicle" or self.authorized(o):
                continue
            tr = self.tracker.tracks.get(o.signature)
            if not tr:
                continue
            visits = [v for v in tr.visit_starts if rec.telemetry.timestamp - v <= window]
            if len(visits) >= self.cfg.repeat_vehicle_threshold:
                sev = "high" if self.is_night(rec.telemetry.timestamp) and len(visits) > 3 else "medium"
                out += self._alert(
                    rec, "repeated_vehicle", sev,
                    f"{o.label} ({vehicle_type(o)}) seen on {len(visits)} separate visits in the last "
                    f"{self.cfg.repeat_vehicle_window_hours:.0f}h – latest at {rec.telemetry.zone}.",
                    o.signature, key_extra=f"visit{len(visits)}", once=True,
                )
        return out

    def _vehicle_after_hours(self, rec):
        t = rec.telemetry
        if not self.is_night(t.timestamp) or t.zone != "Main Gate":
            return []
        out = []
        for o in rec.analysis.objects:
            if o.category != "vehicle" or self.authorized(o):
                continue
            tr = self.tracker.tracks.get(o.signature)
            out += self._alert(rec, "vehicle_after_hours", "low",
                               f"{o.label} at the main gate after hours ({o.activity or 'present'}).",
                               o.signature, key_extra=f"visit{tr.visits if tr else 0}", once=True)
        return out

    def _animal(self, rec):
        t = rec.telemetry
        if t.zone not in self.cfg.perimeter_zones:
            return []
        return [a for o in rec.analysis.objects if o.category == "animal"
                for a in self._alert(rec, "animal_activity", "low", f"{o.label} near {t.zone}.",
                                     key_extra=f"animal|{t.zone}")]  # one per zone per cooldown

    def _vlm_flag(self, rec):
        hint = (rec.analysis.threat_hint or "").strip()
        if not hint or hint.lower() in {"none", "n/a", "no"}:
            return []
        return self._alert(rec, "vlm_flag", "medium", f"Vision model note: {hint}", key_extra=hint[:40])

    def _battery(self, rec):
        if rec.telemetry.battery_pct >= 25:
            return []
        return self._alert(rec, "low_battery", "medium",
                           f"Drone battery at {rec.telemetry.battery_pct:.0f}% – coverage at risk.",
                           "drone", key_extra="battery")

    # ------------------------------------------------------------------ entry point
    def evaluate(self, rec: FrameRecord) -> list[Alert]:
        alerts: list[Alert] = []
        for rule in self.rules:
            alerts.extend(rule(rec))
        return alerts


def threat_level(alerts: list[Alert]) -> Optional[str]:
    from models import SEVERITY_ORDER

    if not alerts:
        return None
    return max(alerts, key=lambda a: SEVERITY_ORDER[a.severity]).severity
