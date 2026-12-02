"""Module 4 – SQLite storage for sessions, frames, objects, events and alerts."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd

import config
from detection.object_detection import object_keywords
from models import Alert, FrameRecord, SecurityEvent

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    started_at TEXT, ended_at TEXT,
    source TEXT, vision_backend TEXT, notes TEXT
);
CREATE TABLE IF NOT EXISTS frames (
    frame_id INTEGER, session_id TEXT,
    ts TEXT, zone TEXT, lat REAL, lon REAL, x REAL, y REAL,
    altitude_m REAL, battery_pct REAL, heading_deg REAL, speed_mps REAL, drone_status TEXT,
    description TEXT, threat_hint TEXT, backend TEXT,
    object_count INTEGER, objects_json TEXT,
    image_path TEXT, annotated_path TEXT, source TEXT,
    PRIMARY KEY (session_id, frame_id)
);
CREATE INDEX IF NOT EXISTS ix_frames_ts ON frames(ts);
CREATE INDEX IF NOT EXISTS ix_frames_zone ON frames(zone);
CREATE TABLE IF NOT EXISTS objects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT, frame_id INTEGER, ts TEXT, zone TEXT,
    label TEXT, category TEXT, color TEXT, make TEXT, activity TEXT,
    signature TEXT, confidence REAL, bbox TEXT
);
CREATE INDEX IF NOT EXISTS ix_objects_sig ON objects(signature);
CREATE INDEX IF NOT EXISTS ix_objects_cat ON objects(category);
CREATE INDEX IF NOT EXISTS ix_objects_frame ON objects(session_id, frame_id, category, color);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT, frame_id INTEGER, ts TEXT, event_type TEXT, zone TEXT,
    category TEXT, signature TEXT, label TEXT, description TEXT, sighting_count INTEGER
);
CREATE INDEX IF NOT EXISTS ix_events_session ON events(session_id, ts);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT, frame_id INTEGER, ts TEXT, rule TEXT, severity TEXT, zone TEXT,
    message TEXT, signature TEXT, recommendation TEXT, acknowledged INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_alerts_session ON alerts(session_id, ts);
CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
    description, objects_text, zone, session_id UNINDEXED, frame_id UNINDEXED
);
"""


class Database:
    def __init__(self, path: str | Path = config.DB_PATH) -> None:
        self.path = str(path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------ writes
    def start_session(self, session_id: str, source: str, backend: str, notes: str = "") -> None:
        with self.tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO sessions VALUES (?,?,?,?,?,?)",
                (session_id, datetime.now().isoformat(timespec="seconds"), None, source, backend, notes),
            )

    def end_session(self, session_id: str) -> None:
        with self.tx() as c:
            c.execute("UPDATE sessions SET ended_at=? WHERE session_id=?",
                      (datetime.now().isoformat(timespec="seconds"), session_id))

    def insert_frame(self, rec: FrameRecord) -> None:
        t, a = rec.telemetry, rec.analysis
        objs = [o.to_dict() for o in a.objects]
        ts = t.timestamp.isoformat(timespec="seconds")
        with self.tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO frames VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (rec.frame_id, rec.session_id, ts, t.zone, t.lat, t.lon, t.x, t.y, t.altitude_m,
                 t.battery_pct, t.heading_deg, t.speed_mps, t.status, a.description, a.threat_hint,
                 a.backend, len(objs), json.dumps(objs), rec.image_path, rec.annotated_path, rec.source),
            )
            c.executemany(
                "INSERT INTO objects (session_id, frame_id, ts, zone, label, category, color, make, activity,"
                " signature, confidence, bbox) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [(rec.session_id, rec.frame_id, ts, t.zone, o.label, o.category, o.color, o.make, o.activity,
                  o.signature, o.confidence, json.dumps(o.bbox)) for o in a.objects],
            )
            objects_text = " ".join(
                f"{o.label} {o.category} {o.color} {o.make} {o.activity} {object_keywords(o)}" for o in a.objects
            )
            c.execute("INSERT INTO frames_fts VALUES (?,?,?,?,?)",
                      (a.description, objects_text, t.zone, rec.session_id, rec.frame_id))

    def insert_event(self, session_id: str, e: SecurityEvent) -> int:
        with self.tx() as c:
            cur = c.execute(
                "INSERT INTO events (session_id, frame_id, ts, event_type, zone, category, signature, label,"
                " description, sighting_count) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (session_id, e.frame_id, e.timestamp.isoformat(timespec="seconds"), e.event_type, e.zone,
                 e.category, e.signature, e.label, e.description, e.sighting_count),
            )
            return int(cur.lastrowid)

    def insert_alert(self, session_id: str, a: Alert) -> int:
        with self.tx() as c:
            cur = c.execute(
                "INSERT INTO alerts (session_id, frame_id, ts, rule, severity, zone, message, signature,"
                " recommendation) VALUES (?,?,?,?,?,?,?,?,?)",
                (session_id, a.frame_id, a.timestamp.isoformat(timespec="seconds"), a.rule, a.severity, a.zone,
                 a.message, a.signature, a.recommendation),
            )
            return int(cur.lastrowid)

    def acknowledge_alert(self, alert_id: int, value: bool = True) -> None:
        with self.tx() as c:
            c.execute("UPDATE alerts SET acknowledged=? WHERE id=?", (int(value), alert_id))

    def clear(self) -> None:
        with self.tx() as c:
            for t in ("sessions", "frames", "objects", "events", "alerts", "frames_fts"):
                c.execute(f"DELETE FROM {t}")

    # ------------------------------------------------------------------ reads
    def df(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        with self._lock:
            return pd.read_sql_query(sql, self._conn, params=params)

    def rows(self, sql: str, params: tuple = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def sessions(self) -> pd.DataFrame:
        return self.df(
            "SELECT s.*, (SELECT COUNT(*) FROM frames f WHERE f.session_id=s.session_id) AS frames,"
            " (SELECT COUNT(*) FROM alerts a WHERE a.session_id=s.session_id) AS alerts"
            " FROM sessions s ORDER BY started_at DESC"
        )

    def latest_session_id(self) -> Optional[str]:
        r = self.rows("SELECT session_id FROM sessions ORDER BY started_at DESC, rowid DESC LIMIT 1")
        return r[0]["session_id"] if r else None

    def _scope(self, session_id: Optional[str]) -> tuple[str, tuple]:
        return ("WHERE session_id=?", (session_id,)) if session_id else ("", ())

    def frames(self, session_id: Optional[str] = None) -> pd.DataFrame:
        w, p = self._scope(session_id)
        return self.df(f"SELECT * FROM frames {w} ORDER BY ts, frame_id", p)

    def objects(self, session_id: Optional[str] = None) -> pd.DataFrame:
        w, p = self._scope(session_id)
        return self.df(f"SELECT * FROM objects {w} ORDER BY ts", p)

    def events(self, session_id: Optional[str] = None) -> pd.DataFrame:
        w, p = self._scope(session_id)
        return self.df(f"SELECT * FROM events {w} ORDER BY ts, id", p)

    def alerts(self, session_id: Optional[str] = None) -> pd.DataFrame:
        w, p = self._scope(session_id)
        return self.df(f"SELECT * FROM alerts {w} ORDER BY ts DESC, id DESC", p)

    def frame(self, session_id: str, frame_id: int) -> Optional[dict]:
        r = self.rows("SELECT * FROM frames WHERE session_id=? AND frame_id=?", (session_id, frame_id))
        return r[0] if r else None

    def stats(self, session_id: Optional[str] = None) -> dict:
        w, p = self._scope(session_id)
        one = lambda sql: self.rows(sql, p)[0]
        f = one(f"SELECT COUNT(*) n, MIN(ts) t0, MAX(ts) t1, MIN(battery_pct) bat FROM frames {w}")
        o = one(f"SELECT COUNT(*) n, COUNT(DISTINCT signature) u FROM objects {w}")
        e = one(f"SELECT COUNT(*) n FROM events {w}")
        a = one(f"SELECT COUNT(*) n, SUM(severity IN ('high','critical')) hi,"
                f" SUM(acknowledged=0) open FROM alerts {w}")
        return {
            "frames": f["n"], "start": f["t0"], "end": f["t1"], "min_battery": f["bat"],
            "detections": o["n"], "unique_objects": o["u"], "events": e["n"],
            "alerts": a["n"], "high_alerts": a["hi"] or 0, "open_alerts": a["open"] or 0,
        }


_default: Optional[Database] = None


def get_db() -> Database:
    global _default
    if _default is None:
        _default = Database()
    return _default
