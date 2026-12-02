"""Background missions for the dashboard.

A mission (simulated patrol, text frames or video) runs in its own thread, so the operator can switch
pages, or even close the tab, while frames are analysed. Results go straight to SQLite; the UI only
reads the mission's progress counters and the database.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from database.db import Database
from pipeline import SurveillancePipeline
from vision.image_analyzer import get_analyzer

log = logging.getLogger(__name__)


@dataclass
class MissionSpec:
    mode: str  # simulation | text | video
    backend: str = "auto"
    speed: float = 0.0  # seconds between frames (demo pacing)
    script: str = ""  # text mode
    video_path: Optional[Path] = None  # video mode
    start_time: Optional[datetime] = None
    every_seconds: float = 2.0
    zone: Optional[str] = None
    loiter_seconds: float = 15.0
    label: str = ""


@dataclass
class Mission:
    spec: MissionSpec
    status: str = "starting"  # starting | loading | running | done | error | stopped
    session_id: str = ""
    backend_name: str = ""
    done: int = 0
    total: int = 0
    n_alerts: int = 0
    n_events: int = 0
    last_frame_id: Optional[int] = None
    error: str = ""
    started: float = field(default_factory=time.time)
    finished: Optional[float] = None
    _stop: threading.Event = field(default_factory=threading.Event, repr=False)
    _thread: Optional[threading.Thread] = field(default=None, repr=False)

    @property
    def active(self) -> bool:
        return self.status in ("starting", "loading", "running")

    @property
    def progress(self) -> float:
        return self.done / self.total if self.total else 0.0

    def stop(self) -> None:
        self._stop.set()

    def start(self, db: Database) -> Mission:
        self._thread = threading.Thread(target=self._run, args=(db,), name="dsa-mission", daemon=True)
        self._thread.start()
        return self

    def join(self, timeout: Optional[float] = None) -> None:
        if self._thread:
            self._thread.join(timeout)

    def _run(self, db: Database) -> None:
        s = self.spec
        try:
            self.status = "loading"
            pipe = SurveillancePipeline(db, analyzer=get_analyzer(s.mode, s.backend))
            self.backend_name = getattr(pipe.analyzer, "name", "?")
            if s.mode == "simulation":
                gen = pipe.run_simulation()
            elif s.mode == "text":
                gen = pipe.run_text(s.script)
            else:
                gen = pipe.run_video(s.video_path, start_time=s.start_time, every_seconds=s.every_seconds,
                                     zone=s.zone, loiter_seconds=s.loiter_seconds)
            self.status = "running"
            for res in gen:
                self.session_id = pipe.session_id
                self.total = res.total
                self.done = res.record.frame_id + 1
                self.last_frame_id = res.record.frame_id
                self.n_alerts += len(res.alerts)
                self.n_events += len(res.events)
                if self._stop.is_set():
                    self.status = "stopped"
                    break
                if s.speed:
                    time.sleep(s.speed)
            else:
                self.status = "done"
        except Exception as e:
            log.exception("Mission failed")
            self.status, self.error = "error", f"{type(e).__name__}: {e}"
        finally:
            self.finished = time.time()


_lock = threading.Lock()
_current: Optional[Mission] = None


def current() -> Optional[Mission]:
    """The latest mission in this server process (running or finished)."""
    return _current


def start_mission(spec: MissionSpec, db: Database) -> Mission:
    """Start a mission unless one is already running; returns the running one in that case."""
    global _current
    with _lock:
        if _current is not None and _current.active:
            return _current
        _current = Mission(spec).start(db)
        return _current
