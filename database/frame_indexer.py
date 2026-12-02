"""Module 4 – Frame indexing and search.

Stores each analysed frame (image + metadata) and offers search by free text
(SQLite FTS5), object category/colour/make, zone and time range.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd

import config
from database.db import Database
from models import FrameRecord


class FrameIndexer:
    def __init__(self, db: Database, frames_dir: Path = config.FRAMES_DIR) -> None:
        self.db = db
        self.frames_dir = frames_dir

    def save_images(self, session_id: str, frame_id: int, raw: np.ndarray, annotated: np.ndarray) -> tuple[str, str]:
        d = self.frames_dir / session_id
        d.mkdir(parents=True, exist_ok=True)
        raw_p, ann_p = d / f"frame_{frame_id:04d}.jpg", d / f"frame_{frame_id:04d}_annot.jpg"
        cv2.imwrite(str(raw_p), raw, [cv2.IMWRITE_JPEG_QUALITY, 88])
        cv2.imwrite(str(ann_p), annotated, [cv2.IMWRITE_JPEG_QUALITY, 88])
        return str(raw_p), str(ann_p)

    def index(self, rec: FrameRecord) -> None:
        self.db.insert_frame(rec)

    # ------------------------------------------------------------------ search
    @staticmethod
    def _fts_query(text: str) -> str:
        words = [w for w in re.findall(r"[A-Za-z0-9]+", text.lower()) if len(w) > 1]
        stop = {"the", "show", "all", "any", "me", "find", "frames", "frame", "with", "of", "at", "in", "near",
                "was", "were", "is", "are", "a", "an", "and", "what", "when", "did", "see", "seen", "events",
                "event", "recorded", "today", "list", "there", "detected"}
        words = [w for w in words if w not in stop]
        return " OR ".join(f'"{w}"*' for w in words)

    def search(
        self,
        text: str = "",
        category: str = "",
        color: str = "",
        zone: str = "",
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        session_id: Optional[str] = None,
        limit: int = 200,
    ) -> pd.DataFrame:
        """Return matching frames (newest last) with a relevance rank when text is given."""
        where, params = [], []
        join = ""
        q = self._fts_query(text) if text else ""
        if q:
            join = ("JOIN (SELECT session_id AS fs, frame_id AS ff, bm25(frames_fts) AS rank FROM frames_fts"
                    " WHERE frames_fts MATCH ?) m ON m.fs=f.session_id AND m.ff=f.frame_id")
            params.append(q)
        if session_id:
            where.append("f.session_id=?")
            params.append(session_id)
        if zone:
            where.append("LOWER(f.zone)=LOWER(?)")
            params.append(zone)
        if start:
            where.append("f.ts>=?")
            params.append(start.isoformat(timespec="seconds"))
        if end:
            where.append("f.ts<=?")
            params.append(end.isoformat(timespec="seconds"))
        if category or color:
            sub, sp = [], []
            if category:
                sub.append("o.category=?")
                sp.append(category.lower())
            if color:
                sub.append("o.color=?")
                sp.append(color.lower())
            where.append("EXISTS (SELECT 1 FROM objects o WHERE o.session_id=f.session_id AND"
                         " o.frame_id=f.frame_id AND " + " AND ".join(sub) + ")")
            params.extend(sp)
        sql = f"SELECT f.*{', m.rank' if q else ''} FROM frames f {join}"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY f.ts LIMIT ?"
        params.append(limit)
        return self.db.df(sql, tuple(params))
