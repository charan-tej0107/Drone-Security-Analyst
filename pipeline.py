"""End-to-end surveillance pipeline.

    telemetry -> frame -> vision analysis -> index (SQLite) -> tracking/events
              -> security rules -> alerts

`SurveillancePipeline.run_simulation()` and `.run_video()` are generators that
yield a `FrameResult` per processed frame, so the dashboard can render live
progress and tests can consume them synchronously.
"""
from __future__ import annotations

import dataclasses
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator, Optional

import config
from database.db import Database, get_db
from database.frame_indexer import FrameIndexer
from detection.object_detection import ObjectTracker
from detection.security_rules import SecurityRulesEngine
from drone.scenario import NIGHT_PATROL, ScenarioStep
from drone.telemetry import DroneSimulator
from models import Alert, FrameRecord, SecurityEvent
from vision.frame_renderer import annotate, render_scene
from vision.image_analyzer import Analyzer, get_analyzer
from vision.video_processor import extract_frames, video_info


@dataclass
class FrameResult:
    record: FrameRecord
    events: list[SecurityEvent]
    alerts: list[Alert]
    total: int


def default_start_time() -> datetime:
    """Yesterday 23:30 – so the demo patrol crosses midnight."""
    d = datetime.now().replace(hour=23, minute=30, second=0, microsecond=0)
    return d - timedelta(days=1)


class SurveillancePipeline:
    def __init__(self, db: Optional[Database] = None, analyzer: Optional[Analyzer] = None) -> None:
        self.db = db or get_db()
        self.indexer = FrameIndexer(self.db)
        self.tracker = ObjectTracker()
        self.rules = SecurityRulesEngine(self.tracker)
        self.analyzer = analyzer
        self.session_id = ""
        self.save_images = True  # benchmarks / headless runs can skip writing JPEGs

    def _new_session(self, source: str, notes: str, rules: Optional[config.RuleConfig] = None) -> None:
        self.session_id = f"{source[:3].upper()}-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"
        self.tracker = ObjectTracker()
        self.rules = SecurityRulesEngine(self.tracker, rules or config.RULES)
        self.db.start_session(self.session_id, source, getattr(self.analyzer, "name", "?"), notes)

    def _process(self, frame_id: int, image, telemetry, source: str, gt=None, note="") -> tuple:
        analysis = self.analyzer.analyze(image, telemetry, gt, note)
        rec = FrameRecord(frame_id, self.session_id, telemetry, analysis, source=source)
        events = self.tracker.update(rec)
        alerts = self.rules.evaluate(rec)
        alert_sigs = {a.signature for a in alerts if a.severity in ("high", "critical")}
        warn_sigs = {a.signature for a in alerts} - alert_sigs
        if self.save_images:
            annotated = annotate(image, analysis.objects, alert_sigs, warn_sigs)
            rec.image_path, rec.annotated_path = self.indexer.save_images(self.session_id, frame_id, image,
                                                                          annotated)
        self.indexer.index(rec)
        for e in events:
            e.id = self.db.insert_event(self.session_id, e)
        for a in alerts:
            a.id = self.db.insert_alert(self.session_id, a)
        return rec, events, alerts

    # ------------------------------------------------------------------ simulation
    def run_simulation(
        self,
        steps: list[ScenarioStep] = NIGHT_PATROL,
        start_time: Optional[datetime] = None,
        backend: Optional[str] = None,
    ) -> Iterator[FrameResult]:
        self.analyzer = self.analyzer or get_analyzer("simulation", backend)
        start = start_time or default_start_time()
        self._new_session("simulation", f"Scripted night patrol starting {start:%Y-%m-%d %H:%M}")
        drone = DroneSimulator(start_time=start)
        prev_minute = 0
        try:
            for i, step in enumerate(steps):
                dt = max(1, step.minute - prev_minute) * 60 if i else 0.001
                prev_minute = step.minute
                telem = drone.step(dt_seconds=dt, target_zone=step.zone, investigate=bool(step.objects))
                telem.timestamp = start + timedelta(minutes=step.minute)
                telem.zone = step.zone
                image = render_scene(step.zone, step.objects, telem, i)
                rec, events, alerts = self._process(i, image, telem, "simulation", step.objects, step.note)
                yield FrameResult(rec, events, alerts, len(steps))
        finally:
            self.db.end_session(self.session_id)

    # ------------------------------------------------------------------ real video
    def run_video(
        self,
        path: str | Path,
        start_time: Optional[datetime] = None,
        every_seconds: float = config.FRAME_SAMPLE_SECONDS,
        max_frames: int = config.MAX_VIDEO_FRAMES,
        backend: Optional[str] = None,
        zone: Optional[str] = "Main Gate",
        loiter_seconds: float = 15.0,
        min_frames: int = 15,
    ) -> Iterator[FrameResult]:
        """Process an uploaded video.

        * A video file has no flight log, so telemetry is simulated. By default the drone is pinned over one
          `zone` (one clip = one camera view); `zone=None` makes it patrol.
        * `start_time` stamps the footage, so night-time rules can be exercised (e.g. 23:58).
        * Short clips are sampled more densely so at least `min_frames` frames are analysed.
        * Loitering is measured in seconds of footage (`loiter_seconds`), not patrol minutes.
        """
        self.analyzer = self.analyzer or get_analyzer("video", backend)
        start = start_time or datetime.now().replace(microsecond=0)
        duration = video_info(path)["duration_s"] or 0
        if duration:
            every_seconds = max(0.2, min(every_seconds, duration / min_frames))
        rules = dataclasses.replace(config.RULES, loiter_minutes=loiter_seconds / 60.0)
        self._new_session("video", f"Video: {Path(path).name} · start {start:%H:%M} · "
                                   f"{zone or 'patrol'} · every {every_seconds:.2f}s", rules)
        drone = DroneSimulator(start_time=start)
        frames = list(extract_frames(path, every_seconds, max_frames))
        try:
            for vf in frames:
                telem = drone.step(dt_seconds=every_seconds, target_zone=zone)
                telem.timestamp = start + timedelta(seconds=vf.offset_s)
                if zone:
                    telem.zone = zone
                rec, events, alerts = self._process(vf.index, vf.image, telem, "video")
                yield FrameResult(rec, events, alerts, len(frames))
        finally:
            self.db.end_session(self.session_id)


    # ------------------------------------------------------------------ text-described frames
    def run_text(
        self,
        script: str,
        base_date=None,
        backend: Optional[str] = None,
        render: bool = True,
    ) -> Iterator[FrameResult]:
        """Process frames given as text + telemetry (the assignment's simulated input format)."""
        from drone.text_frames import parse_script

        frames = parse_script(script, base_date)
        if not frames:
            return
        self.analyzer = self.analyzer or get_analyzer("text", backend)
        self._new_session("text", f"Text frames: {len(frames)} · {frames[0].timestamp:%Y-%m-%d %H:%M} → "
                                  f"{frames[-1].timestamp:%H:%M}")
        drone = DroneSimulator(start_time=frames[0].timestamp)
        prev = frames[0].timestamp
        try:
            for f in frames:
                known = f.zone if f.zone in config.ZONES else None
                telem = drone.step(dt_seconds=max(1.0, (f.timestamp - prev).total_seconds()), target_zone=known,
                                   investigate=bool(f.text))
                prev = f.timestamp
                telem.timestamp, telem.zone = f.timestamp, f.zone
                from vision.text_parser import parse_objects

                objs = parse_objects(f.text)
                image = render_scene(f.zone, objs, telem, f.index) if render and self.save_images else None
                if image is None:
                    import numpy as np

                    image = np.zeros((540, 960, 3), np.uint8)
                rec, events, alerts = self._process(f.index, image, telem, "text", objs, f.text)
                yield FrameResult(rec, events, alerts, len(frames))
        finally:
            self.db.end_session(self.session_id)


def run_demo(db: Optional[Database] = None, backend: str = "simulated") -> str:
    """Run the scripted patrol to completion and return the session id."""
    p = SurveillancePipeline(db, analyzer=get_analyzer("simulation", backend))
    for _ in p.run_simulation():
        pass
    return p.session_id
