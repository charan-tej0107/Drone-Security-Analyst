"""Shared data models passed between pipeline stages."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class Telemetry:
    timestamp: datetime
    lat: float
    lon: float
    altitude_m: float
    battery_pct: float
    heading_deg: float
    speed_mps: float
    zone: str
    status: str = "PATROL"  # PATROL | INVESTIGATE | RETURN | DOCKED
    x: float = 0.0  # local metres (for site map)
    y: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d


@dataclass
class DetectedObject:
    label: str                      # free-text e.g. "Blue Ford F150"
    category: str                   # person | vehicle | animal | object
    color: str = ""
    make: str = ""                  # vehicle make/model or person descriptor
    activity: str = ""              # e.g. "walking", "parked", "entering"
    confidence: float = 0.9
    bbox: Optional[tuple[int, int, int, int]] = None  # x, y, w, h in pixels

    @property
    def signature(self) -> str:
        """Stable identity used to recognise the same object across frames."""
        parts = [self.category, (self.color or "unknown").lower()]
        if self.make:
            parts.append(self.make.lower())
        return ":".join(parts)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["signature"] = self.signature
        return d


@dataclass
class FrameAnalysis:
    description: str
    objects: list[DetectedObject] = field(default_factory=list)
    backend: str = "simulated"
    threat_hint: str = ""           # optional free-text risk note from the VLM


@dataclass
class FrameRecord:
    frame_id: int
    session_id: str
    telemetry: Telemetry
    analysis: FrameAnalysis
    image_path: str = ""
    annotated_path: str = ""
    source: str = "simulation"      # simulation | video


@dataclass
class SecurityEvent:
    timestamp: datetime
    frame_id: int
    event_type: str                 # object_detected | object_reappeared | zone_entry
    zone: str
    category: str
    signature: str
    label: str
    description: str
    sighting_count: int = 1
    id: Optional[int] = None


@dataclass
class Alert:
    timestamp: datetime
    frame_id: int
    rule: str
    severity: str                   # low | medium | high | critical
    zone: str
    message: str
    signature: str = ""
    recommendation: str = ""
    id: Optional[int] = None


SEVERITY_ORDER = {"low": 0, "medium": 1, "high": 2, "critical": 3}
