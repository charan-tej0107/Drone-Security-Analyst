"""Module 6 – AI Security Analyst agent.

Answers natural-language questions about the surveillance history using the
LangChain tools in `agent.tools`. Backends:

* **claude**  – Claude (Anthropic SDK) runs a tool-use loop over the LangChain tools.
* **ollama**  – a local model via LangGraph's prebuilt ReAct agent.
* **offline** – deterministic intent planner that calls the same tools and
  formats the answer. Always available; also the fallback if an LLM fails.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

import config
from agent.context import ConversationMemory, SessionContext, extract_object_ref
from agent.tools import AgentContext, build_tools
from database.db import Database, get_db

log = logging.getLogger(__name__)

SYSTEM_PROMPT = f"""You are the AI Security Analyst for {config.SITE_NAME}, a gated warehouse property \
patrolled at night by an autonomous docked drone. Zones: {", ".join(config.ZONES)}. Restricted zones: \
{", ".join(config.RULES.restricted_zones)}. After-hours window: {config.RULES.night_start_hour}:00–\
{config.RULES.night_end_hour}:00.

Answer the operator's questions about what the drone observed. Always ground answers in the tools – \
never invent detections, times or alerts. Cite times (HH:MM) and frame ids for key facts. Keep answers \
short and scannable: a one-line answer first, then a compact list or table if useful. When there is risk, \
end with a concrete recommended next action. If the data does not contain the answer, say so."""


@dataclass
class AgentAnswer:
    text: str
    backend: str
    tool_calls: list[dict] = field(default_factory=list)  # {"tool", "args", "result_preview"}
    frame_ids: list[int] = field(default_factory=list)
    context_notes: list[str] = field(default_factory=list)  # how follow-ups were resolved


def _frames_from(result: str) -> list[int]:
    return [int(x) for x in re.findall(r'"frame_id":\s*(\d+)', result)]


# =========================================================================== offline planner
COLORS = ("blue", "black", "white", "silver", "red", "navy", "orange", "brown", "green", "gray", "yellow")
SEVERITIES = ("critical", "high", "medium", "low")


class OfflineAnalyst:
    name = "offline"

    def __init__(self, tools: dict) -> None:
        self.t = tools

    def _call(self, calls: list, name: str, **args) -> dict:
        res = self.t[name].invoke(args)
        calls.append({"tool": name, "args": args, "result_preview": res[:300]})
        return json.loads(res)

    @staticmethod
    def _zone(q: str) -> str:
        for z in config.ZONES:
            if z.lower() in q or z.lower().split()[0] in q.split():
                return z
        if "gate" in q:
            return "Main Gate"
        if "fence" in q or "perimeter" in q:
            return "Back Fence"
        if "dock" in q:
            return "Loading Dock"
        return ""

    @staticmethod
    def _times(q: str) -> tuple[str, str]:
        tm = r"(\d{1,2}(?::\d{2})?\s*(?:am|pm)?|midnight|noon)"
        m = re.search(rf"between {tm} and {tm}", q) or re.search(rf"from {tm} to {tm}", q)
        if m:
            return m.group(1), m.group(2)
        if "after midnight" in q:
            return "00:00", "05:00"
        if m := re.search(rf"after {tm}", q):
            return m.group(1), ""
        if m := re.search(rf"before {tm}", q):
            return "", m.group(1)
        if m := re.search(rf"(?:at|around) {tm}", q):
            return m.group(1), m.group(1)
        return "", ""

    def answer(self, question: str) -> AgentAnswer:
        q = question.lower().strip()
        calls: list[dict] = []
        zone = self._zone(q)
        start, end = self._times(q)
        color = next((c for c in COLORS if re.search(rf"\b{c}\b", q)), "")
        vtype = "truck" if re.search(r"\btrucks?\b|pickup|f150|f-150|ford", q) else \
            "van" if re.search(r"\bvans?\b", q) else ""
        category = ("vehicle" if vtype or re.search(r"vehicle|car\b|cars\b", q) else
                    "person" if re.search(r"person|people|someone|intruder|human|man|woman|hoodie|guard", q) else
                    "animal" if re.search(r"animal|dog|cat|deer", q) else "")
        severity = next((s for s in SEVERITIES if s in q), "")
        obj_ref = extract_object_ref(q)

        # ---- inventory: "what objects were in the video?"
        if re.search(r"what (objects|things|did (you|the drone|it) see)|which objects|list (all )?(the )?objects|"
                     r"objects (were|in)|what was (seen|in the video|detected)|inventory|everything (you )?saw", q):
            d = self._call(calls, "object_history", category=category, zone=zone)
            if not d["objects"]:
                where = f" at {zone}" if zone else " in this session"
                return AgentAnswer(f"No objects were detected{where}.", self.name, calls)
            by_cat: dict[str, list] = {}
            for o in d["objects"]:
                by_cat.setdefault(o["signature"].split(":")[0], []).append(o)
            lines = []
            for cat in ("person", "vehicle", "animal", "object"):
                for o in by_cat.get(cat, []):
                    auth = " · authorised" if o["signature"] in config.RULES.authorized_signatures else ""
                    crowd = f" (up to {o['max_in_frame']} at once)" if o.get("max_in_frame", 1) > 1 else ""
                    lines.append(f"| {cat} | {o['object']}{crowd} | {o['sightings']} | {o['visits']} | "
                                 f"{', '.join(o['zones'])} | {o['first_seen'][-5:]}–{o['last_seen'][-5:]}{auth} |")
            n = {c: len(v) for c, v in by_cat.items()}
            head = ", ".join(f"{v} {c}{'s' if v > 1 else ''}" for c, v in n.items())
            where = f" at **{zone}**" if zone else ""
            n_obj = len(d["objects"])
            noun_verb = "object** was" if n_obj == 1 else "objects** were"
            return AgentAnswer(f"**{n_obj} distinct {noun_verb} seen{where} ({head}):\n\n"
                               "| Type | Object | Sightings | Visits | Zones | Seen |\n|---|---|---|---|---|---|\n"
                               + "\n".join(lines), self.name, calls)

        # ---- counts: "how many people were seen?", "how many trucks?"
        mcount = re.search(r"how many (?:\w+ )?(people|persons|men|women|vehicles|cars|trucks|vans|animals|dogs|"
                           r"objects|things)", q)
        if mcount:
            noun = mcount.group(1)
            kw = {"trucks": "truck", "vans": "van", "dogs": "dog"}.get(noun, "")
            cat = ("person" if noun in ("people", "persons", "men", "women") else
                   "vehicle" if noun in ("vehicles", "cars", "trucks", "vans") else
                   "animal" if noun in ("animals", "dogs") else "")
            d = self._call(calls, "object_history", keyword=kw, category=cat, zone=zone)
            objs = d["objects"]
            where = f" at {zone}" if zone else ""
            if not objs:
                return AgentAnswer(f"No {noun} were seen{where}.", self.name, calls)
            peak = max(o.get("max_in_frame", 1) for o in objs)
            frames = sum(o["sightings"] for o in objs)
            lines = [f"- **{o['object']}**: {o['sightings']} frame(s), {o['visits']} visit(s), "
                     f"{o['first_seen'][-5:]}–{o['last_seen'][-5:]}, {', '.join(o['zones'])}" for o in objs]
            note = (f" Up to **{peak}** were in view at the same time; the vision model can't always tell "
                    "individuals apart, so treat distinct counts as a lower bound.") if peak > 1 else ""
            singular = {"people": "person", "persons": "person", "men": "man", "women": "woman"}.get(
                noun, noun[:-1] if noun.endswith("s") else noun)
            label = singular if len(objs) == 1 else noun
            return AgentAnswer(f"**{len(objs)} distinct {label}** recorded{where}, seen in {frames} frame(s) in "
                               f"total.{note}\n\n" + "\n".join(lines), self.name, calls)

        # ---- entries / visit counts: "did the blue Ford F150 enter twice today?"
        nums = {"once": 1, "twice": 2, "thrice": 3, "three times": 3, "two times": 2, "four times": 4}
        if obj_ref and re.search(r"\benter|entr(y|ies)|\btwice\b|\bonce\b|\bthrice\b|times\b|how (many|often)|"
                                 r"\bvisits?\b|\bagain\b|\breturn", q):
            d = self._call(calls, "object_history", keyword=obj_ref, category=category)
            if not d["objects"]:
                return AgentAnswer(f"No {obj_ref} was recorded in this session.", self.name, calls)
            o = d["objects"][0]
            asked = next((v for k, v in nums.items() if k in q), None)
            if re.search(r"\benter|entr(y|ies)", q):
                n, what = len(o["entries"]), "entered the property"
                detail = ("; ".join(o["entries"])) if o["entries"] else "no entering movement was observed"
            else:
                n, what = o["visits"], "visited (separate passes)"
                detail = f"{o['sightings']} sightings across {', '.join(o['zones'])}"
            verdict = ""
            if asked is not None:
                verdict = "**Yes** – " if n == asked else f"**No** – it was not {asked}×: "
            times = "once" if n == 1 else "twice" if n == 2 else f"{n} times"
            ans = (f"{verdict}the **{o['object']}** {what} **{times}** ({detail}). "
                   f"In total it was seen on {o['visits']} separate visit(s), {o['first_seen'][-5:]}–"
                   f"{o['last_seen'][-5:]}.")
            ans = ans[0].upper() + ans[1:]
            if o["visits"] >= config.RULES.repeat_vehicle_threshold and o["signature"].startswith("vehicle"):
                ans += "\n\n**Recommended:** capture the licence plate on its next pass and check the visitor log."
            return AgentAnswer(ans, self.name, calls)

        # ---- first / last seen
        if obj_ref and re.search(r"\b(last|first) (seen|spotted|sighting)|\bwhen (was|did)|\bwhere (was|is|did)", q):
            d = self._call(calls, "object_history", keyword=obj_ref)
            if not d["objects"]:
                return AgentAnswer(f"No {obj_ref} was recorded in this session.", self.name, calls)
            o = d["objects"][0]
            ev = self._call(calls, "list_events", start_time="", end_time="")
            mine = [e for e in ev["events"] if e["object"] == o["object"]]
            last = mine[-1] if mine else None
            ans = (f"The **{o['object']}** was first seen at {o['first_seen'][-5:]} and last seen at "
                   f"{o['last_seen'][-5:]} ({', '.join(f'{z} ×{c}' for z, c in o['zones'].items())}).")
            if last:
                ans += f"\n\nLatest logged event: {last['description']} (frame #{last['frame_id']})"
            return AgentAnswer(ans, self.name, calls, [last["frame_id"]] if last else [])

        # ---- what happened in one zone: events + alerts there
        if zone and re.search(r"what happened|activity|going on|anything", q) and not severity:
            ev = self._call(calls, "list_events", zone=zone, start_time=start, end_time=end)
            al = self._call(calls, "list_alerts", zone=zone, start_time=start, end_time=end)
            if not ev["count"] and not al["count"]:
                return AgentAnswer(f"No activity recorded at {zone} – the area was clear on every pass.",
                                   self.name, calls)
            items = [(e["time"], 0, f"- `{e['time'][-5:]}` {e['description']} (frame #{e['frame_id']})")
                     for e in ev["events"]]
            items += [(a["time"], 1, f"- `{a['time'][-5:]}` ⚠ **{a['severity'].upper()}** {a['message']}")
                      for a in al["alerts"]]
            lines = [s for *_, s in sorted(items)]  # times are full 'YYYY-MM-DD HH:MM' -> chronological
            ans = (f"**{zone}:** {ev['count']} event(s), {al['count']} alert(s).\n\n" + "\n".join(lines))
            if al["alerts"]:
                worst = max(al["alerts"], key=lambda a: SEVERITIES[::-1].index(a["severity"]))
                ans += f"\n\n**Recommended ({worst['severity']}):** {worst['recommendation']}"
            return AgentAnswer(ans, self.name, calls,
                               [e["frame_id"] for e in ev["events"]] + [a["frame_id"] for a in al["alerts"]])

        # ---- summary / overview
        if re.search(r"summar|overview|what happened|brief|report|status|tl;?dr", q):
            from utils.summarizer import build_summary, one_sentence_summary, summary_markdown
            calls.append({"tool": "get_session_overview", "args": {}, "result_preview": ""})
            s = build_summary(self.t["_db"], self.t["_sid"])
            if re.search(r"\b(one|1|single)[- ](sentence|line)|tl;?dr|in short|briefly|short summary", q):
                return AgentAnswer(one_sentence_summary(s), self.name, calls)
            return AgentAnswer(summary_markdown(s, compact=True), self.name, calls)

        # ---- recommendations
        if re.search(r"recommend|what should|next step|action", q):
            d = self._call(calls, "list_alerts", severity="high")
            if not d["alerts"]:
                return AgentAnswer("No high or critical alerts – routine patrol can continue.", self.name, calls)
            seen, lines = set(), []
            for a in d["alerts"]:
                if a["rule"] in seen:
                    continue
                seen.add(a["rule"])
                lines.append(f"- **{a['rule'].replace('_', ' ').title()}** ({a['zone']}, {a['time'][-5:]}): "
                             f"{a['recommendation']}")
            return AgentAnswer(f"Based on {d['count']} high/critical alerts, recommended actions:\n\n" +
                               "\n".join(lines), self.name, calls, [a["frame_id"] for a in d["alerts"]])

        # ---- alerts
        if re.search(r"alert|suspicious|threat|incident|danger|breach|loiter|intru|restricted", q):
            rule = ("loitering" if "loiter" in q else "perimeter_breach" if "breach" in q or "intru" in q
                    else "restricted_zone" if "restricted" in q else "")
            d = self._call(calls, "list_alerts", severity=severity, rule=rule, zone=zone,
                           start_time=start, end_time=end)
            if not d["count"]:
                return AgentAnswer("No matching alerts were raised in this session.", self.name, calls)
            lines = [f"| {a['time'][-5:]} | {a['severity'].upper()} | {a['zone']} | {a['message']} | #{a['frame_id']} |"
                     for a in d["alerts"][:15]]
            head = f"**{d['count']} alert(s)** match" + (f" (rule: {rule})" if rule else "") + ":\n\n"
            table = "| Time | Severity | Zone | Alert | Frame |\n|---|---|---|---|---|\n" + "\n".join(lines)
            top = d["alerts"][0]
            tail = f"\n\n**Recommended:** {top['recommendation']}" if top["recommendation"] else ""
            return AgentAnswer(head + table + tail, self.name, calls, [a["frame_id"] for a in d["alerts"]])

        # ---- how many times / history of an object
        if re.search(r"how many times|how often|history|repeated|again|track|visits?", q):
            kw = vtype or color or ("hoodie" if "hoodie" in q else "")
            d = self._call(calls, "object_history", keyword=kw, category=category)
            if not d["objects"]:
                return AgentAnswer("No matching objects were recorded.", self.name, calls)
            lines = [f"- **{o['object']}** – {o['sightings']} sightings over {o['visits']} visit(s), "
                     f"{o['first_seen'][-5:]} → {o['last_seen'][-5:]}; zones: "
                     + ", ".join(f"{z} ×{n}" for z, n in o["zones"].items()) for o in d["objects"][:8]]
            return AgentAnswer("Object history:\n\n" + "\n".join(lines), self.name, calls)

        # ---- events about a type of object / zone / time
        if category or vtype or color or zone or start:
            d = self._call(calls, "list_events", category=category, vehicle_type=vtype, color=color, zone=zone,
                           start_time=start, end_time=end)
            if d["count"] == 0:
                d2 = self._call(calls, "search_frames", query=question, category=category, color=color,
                                zone=zone, start_time=start, end_time=end)
                if not d2["matches"]:
                    return AgentAnswer("Nothing matching that was recorded in this session.", self.name, calls)
                lines = [f"- {f['time'][-5:]} · {f['zone']} · {f['description']} (frame #{f['frame_id']})"
                         for f in d2["frames"]]
                return AgentAnswer(f"**{d2['matches']} frame(s)** match:\n\n" + "\n".join(lines), self.name,
                                   calls, [f["frame_id"] for f in d2["frames"]])
            what = " ".join(x for x in (color, vtype or category) if x) or "matching"
            lines = [f"| {e['time'][-5:]} | {e['zone']} | {e['description']} | #{e['frame_id']} |" for e in d["events"]]
            ans = (f"**{d['count']} {what} event(s)** recorded" + (f" at {zone}" if zone else "") + ":\n\n"
                   "| Time | Zone | Event | Frame |\n|---|---|---|---|\n" + "\n".join(lines))
            return AgentAnswer(ans, self.name, calls, [e["frame_id"] for e in d["events"]])

        # ---- fallback: full-text search
        d = self._call(calls, "search_frames", query=question)
        if not d["matches"]:
            return AgentAnswer("I couldn't find anything relevant. Try asking about alerts, vehicles, people, a zone "
                               "(e.g. *Main Gate*) or a time window (e.g. *between 23:50 and 00:10*).",
                               self.name, calls)
        lines = [f"- {f['time'][-5:]} · {f['zone']} · {f['description']} (frame #{f['frame_id']})" for f in d["frames"]]
        return AgentAnswer(f"**{d['matches']} frame(s)** match:\n\n" + "\n".join(lines), self.name, calls,
                           [f["frame_id"] for f in d["frames"]])


def with_context(question: str, memory: ConversationMemory, session_digest: str) -> str:
    """Wrap the user's question with the session digest and compressed conversation memory."""
    parts = [f"<session_context>\n{session_digest}\n</session_context>"]
    mem = memory.as_prompt()
    if mem:
        parts.append(f"<conversation_memory>\n{mem}\n</conversation_memory>")
    parts.append(f"Operator question: {question}")
    return "\n\n".join(parts)


# =========================================================================== Claude
class ClaudeAnalyst:
    name = "claude"

    def __init__(self, tools: list, model: str = config.CLAUDE_MODEL) -> None:
        import anthropic
        from langchain_core.utils.function_calling import convert_to_openai_tool

        self.client = anthropic.Anthropic()
        self.model = model
        self.tools = {t.name: t for t in tools}
        self.tool_defs = []
        for t in tools:
            fn = convert_to_openai_tool(t)["function"]
            self.tool_defs.append({"name": fn["name"], "description": fn.get("description", ""),
                                   "input_schema": fn.get("parameters", {"type": "object", "properties": {}})})

    def answer(self, question: str, memory: ConversationMemory, session_digest: str) -> AgentAnswer:
        messages: list = []
        for q, a in memory.turns:  # recent turns verbatim; older ones are in memory.as_prompt()
            messages += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        messages.append({"role": "user", "content": with_context(question, memory, session_digest)})
        calls: list[dict] = []
        frames: list[int] = []
        for _ in range(8):
            resp = self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                tools=self.tool_defs,
                messages=messages,
                output_config={"effort": "medium"},
                betas=["server-side-fallback-2026-07-01"],
                extra_body={"fallbacks": "default"},
            )
            if resp.stop_reason == "refusal":
                raise RuntimeError("model declined the request")
            messages.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason != "tool_use":
                text = "\n".join(b.text for b in resp.content if b.type == "text").strip()
                return AgentAnswer(text or "(no answer)", self.name, calls, frames)
            results = []
            for b in resp.content:
                if b.type != "tool_use":
                    continue
                tool = self.tools.get(b.name)
                try:
                    out = tool.invoke(dict(b.input)) if tool else f"Unknown tool {b.name}"
                    err = tool is None
                except Exception as e:  # noqa: BLE001 - any tool failure is reported back to the model, not raised
                    out, err = f"Tool error: {e}", True
                calls.append({"tool": b.name, "args": dict(b.input), "result_preview": str(out)[:300]})
                frames += _frames_from(str(out))
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": str(out), "is_error": err})
            messages.append({"role": "user", "content": results})
        return AgentAnswer("I hit the tool-call limit before finishing; please narrow the question.",
                           self.name, calls, frames)


# =========================================================================== Ollama (LangGraph)
class OllamaAnalyst:
    name = "ollama"

    def __init__(self, tools: list, model: str = config.OLLAMA_MODEL) -> None:
        from langchain_ollama import ChatOllama
        from langgraph.prebuilt import create_react_agent

        self.graph = create_react_agent(ChatOllama(model=model, temperature=0), tools, prompt=SYSTEM_PROMPT)

    def answer(self, question: str, memory: ConversationMemory, session_digest: str) -> AgentAnswer:
        msgs = []
        for q, a in memory.turns:
            msgs += [("user", q), ("assistant", a)]
        msgs.append(("user", with_context(question, memory, session_digest)))
        out = self.graph.invoke({"messages": msgs})
        calls, frames = [], []
        for m in out["messages"]:
            for tc in getattr(m, "tool_calls", []) or []:
                calls.append({"tool": tc["name"], "args": tc["args"], "result_preview": ""})
            if m.type == "tool":
                frames += _frames_from(str(m.content))
        return AgentAnswer(str(out["messages"][-1].content), self.name, calls, frames)


# =========================================================================== facade
class SecurityAnalystAgent:
    def __init__(self, db: Optional[Database] = None, session_id: Optional[str] = None,
                 backend: Optional[str] = None) -> None:
        self.db = db or get_db()
        self.session_id = session_id or self.db.latest_session_id()
        self.ctx = AgentContext(self.db, self.session_id)
        self.tools = build_tools(self.ctx)
        tool_map = {t.name: t for t in self.tools}
        tool_map["_db"], tool_map["_sid"] = self.db, self.session_id
        self.offline = OfflineAnalyst(tool_map)
        self.memory = ConversationMemory()
        self.session_context = SessionContext(self.db, self.session_id)
        self.llm = None
        backend = (backend or config.AGENT_BACKEND).lower()
        try:
            if backend in ("claude", "auto") and config.claude_available():
                self.llm = ClaudeAnalyst(self.tools)
            elif backend in ("ollama", "auto") and config.OLLAMA_MODEL:
                self.llm = OllamaAnalyst(self.tools)
        except Exception as e:  # noqa: BLE001 - optional backend; any setup problem means offline mode
            log.warning("LLM backend unavailable (%s); using offline analyst", e)
        self.backend = self.llm.name if self.llm else "offline"

    def ask(self, question: str) -> AgentAnswer:
        if not self.session_id:
            return AgentAnswer("No surveillance data yet – run a patrol or process a video first.", "offline")
        ans: Optional[AgentAnswer] = None
        resolved, notes = self.memory.resolve(question)
        if self.llm:
            try:
                ans = self.llm.answer(question, self.memory, self.session_context.build())
            except Exception as e:  # noqa: BLE001 - never let an LLM error lose the answer
                log.warning("LLM analyst failed (%s); falling back to offline", e)
                if type(e).__name__ in ("AuthenticationError", "PermissionDeniedError"):
                    self.llm, self.backend = None, "offline"  # don't retry a bad credential every turn
        if ans is None:
            ans = self.offline.answer(resolved)
        ans.context_notes = notes
        self.memory.update(resolved, ans.text, OfflineAnalyst._zone(resolved.lower()))
        ans.frame_ids = list(dict.fromkeys(ans.frame_ids))
        return ans

    @property
    def history(self) -> list[tuple[str, str]]:
        return self.memory.turns
