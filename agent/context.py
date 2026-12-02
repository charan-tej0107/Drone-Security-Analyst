"""Context management for the analyst agent.

Two layers of context keep answers grounded across a long video and a long conversation:

1. **SessionContext** – a compact, bounded digest of the *whole* surveillance session (time span,
   counts, tracked objects with visit/entry counts, top alerts). It is rebuilt from the database
   and handed to LLM backends with every question, so the agent "remembers" the entire video
   without stuffing every frame into the prompt. Details are fetched on demand through tools.

2. **ConversationMemory** – the dialogue state:
   * the last `max_turns` Q/A pairs are kept verbatim;
   * older turns are compressed into a one-line-per-turn running summary (so context stays
     bounded however long the conversation runs);
   * the entities last talked about (object, zone, category, time window) are tracked so
     follow-ups like "when was it last seen?" or "what about the warehouse?" resolve correctly.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

import config
from database.db import Database
from models import SEVERITY_ORDER
from vision.text_parser import MAKES, VEHICLE_WORDS

PRONOUNS = re.compile(r"\b(it|its|that|this|they|them|their|he|him|his|she|her|same|there|that one|the vehicle|"
                      r"the person|the car|the truck)\b", re.I)
OBJECT_HINTS = ("hoodie", "guard", "worker", "dog", "cat", "animal", "intruder")
COLOR_WORDS = ("blue", "black", "white", "silver", "red", "navy", "orange", "brown", "green", "gray", "yellow")


def extract_object_ref(q: str) -> str:
    """The object a question refers to, as a search keyword ('' if none)."""
    ql = q.lower()
    for k in sorted(MAKES, key=len, reverse=True):
        if k in ql:
            return MAKES[k][0].lower()
    if re.search(r"\bford\b", ql):
        return "ford"
    for w in OBJECT_HINTS:
        if re.search(rf"\b{w}\b", ql):
            return w
    for k, v in VEHICLE_WORDS.items():
        if k != "vehicle" and re.search(rf"\b{k}s?\b", ql):
            return v
    return ""


@dataclass
class ConversationMemory:
    max_turns: int = 6
    turns: list[tuple[str, str]] = field(default_factory=list)
    summary: list[str] = field(default_factory=list)  # compressed older turns
    last_object: str = ""
    last_zone: str = ""
    last_category: str = ""

    def resolve(self, question: str) -> tuple[str, list[str]]:
        """Rewrite a follow-up so it names the entity it refers to. Returns (question, notes)."""
        notes: list[str] = []
        q = question
        has_obj = bool(extract_object_ref(q)) or re.search(r"\b(person|people|vehicle|car|truck|van|animal)s?\b",
                                                            q, re.I)
        if self.last_object and PRONOUNS.search(q) and not has_obj:
            q = f"{q} ({self.last_object})"
            notes.append(f"'{PRONOUNS.search(question).group(0)}' → {self.last_object}")
        has_zone = any(z.lower() in q.lower() for z in config.ZONES) or re.search(r"\bgate|fence|dock\b", q, re.I)
        if self.last_zone and re.search(r"\b(there|that (place|area|zone))\b", q, re.I) and not has_zone:
            q = f"{q} at {self.last_zone}"
            notes.append(f"'there' → {self.last_zone}")
        return q, notes

    def update(self, question: str, answer: str, zone: str = "") -> None:
        ref = extract_object_ref(question)
        if ref:
            self.last_object = ref
        if zone:
            self.last_zone = zone
        self.turns.append((question, answer))
        while len(self.turns) > self.max_turns:  # compress the oldest turn into one line
            q, a = self.turns.pop(0)
            first = next((ln for ln in a.splitlines() if ln.strip()), "")[:140]
            self.summary.append(f"Q: {q[:100]} → {first}")
        self.summary = self.summary[-20:]

    def as_prompt(self) -> str:
        parts = []
        if self.summary:
            parts.append("Earlier in this conversation (compressed):\n" + "\n".join(f"- {s}" for s in self.summary))
        ents = [f"object={self.last_object}" if self.last_object else "", f"zone={self.last_zone}" if self.last_zone
                else ""]
        ents = [e for e in ents if e]
        if ents:
            parts.append("Entities in focus: " + ", ".join(ents))
        return "\n\n".join(parts)


class SessionContext:
    """Bounded digest of the whole session for LLM prompts (~2 KB regardless of video length)."""

    def __init__(self, db: Database, session_id: Optional[str], max_objects: int = 12, max_alerts: int = 8) -> None:
        self.db, self.sid = db, session_id
        self.max_objects, self.max_alerts = max_objects, max_alerts

    def build(self) -> str:
        if not self.sid:
            return "No session recorded yet."
        st = self.db.stats(self.sid)
        if not st["frames"]:
            return "Session has no frames."
        objs, alerts = self.db.objects(self.sid), self.db.alerts(self.sid)
        lines = [f"Session {self.sid}: {st['frames']} frames from {st['start']} to {st['end']}; "
                 f"{st['unique_objects']} distinct objects, {st['events']} events, {st['alerts']} alerts "
                 f"({st['high_alerts']} high/critical)."]
        if not objs.empty:
            lines.append("Tracked objects (label | sightings | visits | zones | first–last):")
            g = objs.groupby("signature")
            rows = []
            for sig, d in g:
                ts = pd.to_datetime(d["ts"]).sort_values()
                visits = int(1 + (ts.diff() > pd.Timedelta(minutes=8)).sum())
                auth = " [authorised]" if sig in config.RULES.authorized_signatures else ""
                n = int(d['frame_id'].nunique())
                rows.append((n, f"- {d['label'].iloc[-1]}{auth} | {n} | {visits} | "
                                     f"{', '.join(sorted(d['zone'].unique()))} | "
                                     f"{ts.iloc[0]:%H:%M}–{ts.iloc[-1]:%H:%M}"))
            lines += [r for _, r in sorted(rows, reverse=True)[: self.max_objects]]
        if not alerts.empty:
            a = alerts.assign(r=alerts["severity"].map(SEVERITY_ORDER)).sort_values(["r", "ts"],
                                                                                       ascending=[False, True])
            lines.append("Top alerts:")
            lines += [f"- {x.ts[11:16]} {x.severity.upper()} {x.zone}: {x.message}"
                      for x in a.head(self.max_alerts).itertuples()]
        return "\n".join(lines)
