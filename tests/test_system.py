"""End-to-end and unit tests. Run:  python -m pytest -q"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from agent.security_agent import SecurityAnalystAgent
from agent.tools import AgentContext, build_tools
from database.db import Database
from database.frame_indexer import FrameIndexer
from detection.object_detection import ObjectTracker, vehicle_type
from detection.security_rules import SecurityRulesEngine
from drone.telemetry import DroneSimulator, zone_at
from models import DetectedObject, FrameAnalysis, FrameRecord, Telemetry
from pipeline import SurveillancePipeline
from utils.summarizer import build_summary, summary_markdown
from vision.image_analyzer import OpenCVAnalyzer, SimulatedAnalyzer
from vision.video_processor import extract_frames, video_info, write_video


# --------------------------------------------------------------------------- fixtures
@pytest.fixture()
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FRAMES_DIR", tmp_path / "frames")
    d = Database(tmp_path / "test.db")
    yield d
    d.close()


@pytest.fixture()
def demo(db, tmp_path):
    p = SurveillancePipeline(db, analyzer=SimulatedAnalyzer())
    p.indexer.frames_dir = tmp_path / "frames"
    results = list(p.run_simulation(start_time=datetime(2026, 12, 1, 23, 30)))
    return db, p.session_id, results


def _rec(i: int, ts: datetime, zone: str, objs: list[DetectedObject]) -> FrameRecord:
    t = Telemetry(ts, 0, 0, 40, 90, 0, 0, zone)
    return FrameRecord(i, "S", t, FrameAnalysis("x", objs))


def _person(activity="standing"):
    return DetectedObject("Person in black hoodie", "person", "black", "hoodie", activity)


def _truck():
    return DetectedObject("Blue Ford F150", "vehicle", "blue", "Ford F150", "driving")


# --------------------------------------------------------------------------- drone
def test_drone_telemetry_moves_and_drains_battery():
    d = DroneSimulator(start_time=datetime(2026, 1, 1, 22, 0))
    first = d.step(60, "Main Gate")
    later = [d.step(60) for _ in range(10)][-1]
    assert first.zone == "Main Gate"
    assert later.timestamp == datetime(2026, 1, 1, 22, 11)
    assert later.battery_pct < first.battery_pct <= 100
    assert 18 < first.lat < 19 and 73 < first.lon < 74


def test_zone_lookup():
    for z in config.ZONES.values():
        assert zone_at(*z.center) == z.name


# --------------------------------------------------------------------------- tracking & rules
def test_tracker_counts_visits_and_zone_changes():
    tr = ObjectTracker(visit_gap_minutes=8)
    t0 = datetime(2026, 1, 1, 23, 0)
    ev1 = tr.update(_rec(0, t0, "Main Gate", [_truck()]))
    ev2 = tr.update(_rec(1, t0 + timedelta(minutes=2), "Main Gate", [_truck()]))
    ev3 = tr.update(_rec(2, t0 + timedelta(minutes=3), "Parking Lot", [_truck()]))
    ev4 = tr.update(_rec(3, t0 + timedelta(minutes=30), "Main Gate", [_truck()]))
    assert [e.event_type for e in ev1] == ["object_detected"]
    assert ev2 == []  # same place, same visit -> no duplicate event
    assert ev3[0].event_type == "zone_change"
    assert ev4[0].event_type == "object_reappeared"
    assert tr.tracks["vehicle:blue:ford f150"].visits == 2


def test_midnight_loitering_alert():
    tr = ObjectTracker()
    eng = SecurityRulesEngine(tr)
    t0 = datetime(2026, 1, 1, 23, 58)
    fired = []
    for i in range(5):
        rec = _rec(i, t0 + timedelta(minutes=i), "Main Gate", [_person()])
        tr.update(rec)
        fired += eng.evaluate(rec)
    rules = [a.rule for a in fired]
    assert "after_hours_activity" in rules
    assert rules.count("loitering") == 1  # de-duplicated
    loiter = next(a for a in fired if a.rule == "loitering")
    assert loiter.severity == "high" and "night" in loiter.message


def test_no_night_alert_during_day_or_for_staff():
    tr = ObjectTracker()
    eng = SecurityRulesEngine(tr)
    guard = DetectedObject("Security guard", "person", "navy", "Security Guard", "patrolling")
    day = _rec(0, datetime(2026, 1, 1, 14, 0), "Main Gate", [_person()])
    night_guard = _rec(1, datetime(2026, 1, 1, 23, 0), "Warehouse", [guard])
    for r in (day, night_guard):
        tr.update(r)
    assert eng.evaluate(day) == []
    assert eng.evaluate(night_guard) == []


def test_restricted_zone_and_breach_are_critical_at_night():
    tr = ObjectTracker()
    eng = SecurityRulesEngine(tr)
    rec = _rec(0, datetime(2026, 1, 1, 0, 5), "Back Fence", [_person("climbing fence")])
    tr.update(rec)
    alerts = {a.rule: a for a in eng.evaluate(rec)}
    assert alerts["restricted_zone"].severity == "critical"
    assert alerts["perimeter_breach"].severity == "critical"


def test_repeated_vehicle_alert_once_per_visit_count():
    tr = ObjectTracker(visit_gap_minutes=8)
    eng = SecurityRulesEngine(tr)
    t0 = datetime(2026, 1, 1, 12, 0)
    fired = []
    for i, m in enumerate([0, 1, 20, 40, 41, 42]):
        rec = _rec(i, t0 + timedelta(minutes=m), "Parking Lot", [_truck()])
        tr.update(rec)
        fired += [a for a in eng.evaluate(rec) if a.rule == "repeated_vehicle"]
    assert len(fired) == 1 and "3 separate visits" in fired[0].message


def test_vehicle_type_synonyms():
    assert vehicle_type(_truck()) == "truck"
    assert vehicle_type(DetectedObject("White delivery van", "vehicle", "white", "Delivery Van")) == "van"


# --------------------------------------------------------------------------- full pipeline + DB
def test_simulation_pipeline_indexes_everything(demo):
    db, sid, results = demo
    st = db.stats(sid)
    assert st["frames"] == len(results) == 30
    assert st["events"] > 10 and st["alerts"] >= 8
    rules = set(db.alerts(sid)["rule"])
    assert {"loitering", "restricted_zone", "perimeter_breach", "repeated_vehicle"} <= rules
    f = db.frame(sid, 1)
    assert Path(f["annotated_path"]).exists()
    assert json.loads(f["objects_json"])[0]["signature"] == "vehicle:blue:ford f150"


def test_frame_search(demo):
    db, sid, _ = demo
    idx = FrameIndexer(db)
    trucks = idx.search("truck", session_id=sid)
    assert len(trucks) >= 6 and trucks["description"].str.contains("F150").all()
    gate_people = idx.search("", category="person", zone="Main Gate", session_id=sid)
    assert len(gate_people) >= 5
    after_midnight = idx.search("hoodie", session_id=sid, start=datetime(2026, 12, 2, 0, 0))
    assert set(after_midnight["zone"]) >= {"Back Fence", "Warehouse"}


def test_agent_tools_and_offline_answers(demo):
    db, sid, _ = demo
    tools = {t.name: t for t in build_tools(AgentContext(db, sid))}
    ev = json.loads(tools["list_events"].invoke({"vehicle_type": "truck"}))
    assert ev["count"] >= 4 and all("F150" in e["object"] for e in ev["events"])
    hist = json.loads(tools["object_history"].invoke({"keyword": "ford"}))
    assert hist["objects"][0]["visits"] == 4

    agent = SecurityAnalystAgent(db, sid, backend="offline")
    a = agent.ask("Show all truck events recorded today")
    assert "truck event" in a.text and "23:32" in a.text and a.frame_ids
    a = agent.ask("Was anyone loitering near the main gate?")
    assert "loitering" in a.text.lower() and "00:01" in a.text
    a = agent.ask("Any critical alerts after midnight?")
    assert "CRITICAL" in a.text and "Back Fence" in a.text
    a = agent.ask("What happened at the Back Fence?")
    assert "Stray dog" in a.text and "climbing" in a.text


def test_time_parsing_resolves_across_midnight(demo):
    db, sid, _ = demo
    ctx = AgentContext(db, sid)
    assert ctx.parse_time("00:05") == datetime(2026, 12, 2, 0, 5)
    assert ctx.parse_time("11:50 pm") == datetime(2026, 12, 1, 23, 50)
    assert ctx.parse_time("midnight") == datetime(2026, 12, 2, 0, 0)


def test_summary(demo):
    db, sid, _ = demo
    s = build_summary(db, sid)
    assert s["threat_level"] == "critical"
    assert s["objects_of_interest"][0]["object"] == "Person in black hoodie"
    md = summary_markdown(s)
    assert "Recommended actions" in md and "Key alerts" in md


# --------------------------------------------------------------------------- video
def test_video_pipeline_with_opencv(db, tmp_path):
    from drone.scenario import NIGHT_PATROL
    from vision.frame_renderer import render_scene

    d = DroneSimulator(start_time=datetime(2026, 12, 1, 23, 30))
    frames = []
    for i, step in enumerate(NIGHT_PATROL[:6]):
        t = d.step(60, step.zone)
        frames.append(render_scene(step.zone, step.objects, t, i))
    path = write_video(frames, tmp_path / "clip.mp4", fps=2, hold_frames=2)
    info = video_info(path)
    assert info["frames"] == 12 and info["width"] == 960
    sampled = list(extract_frames(path, every_seconds=1.0, max_frames=10))
    assert len(sampled) == 6

    p = SurveillancePipeline(db, analyzer=OpenCVAnalyzer())
    p.indexer.frames_dir = tmp_path / "frames"
    res = list(p.run_video(path, every_seconds=1.0, zone="Main Gate"))
    # a 6 s clip is densified to every frame (12) so short footage still gets enough samples
    assert len(res) == 12 and db.stats(p.session_id)["frames"] == 12
    assert any(r.record.analysis.objects for r in res)  # detects at least the vehicles


def test_video_night_rules_with_pinned_zone(db, tmp_path):
    """A clip of a person at the warehouse, stamped at night, must raise restricted-zone + loitering."""
    from vision.frame_renderer import render_scene

    d = DroneSimulator(start_time=datetime(2026, 12, 1, 23, 58))
    person = lambda: [_person("standing near door")]
    frames = [render_scene("Warehouse", person(), d.step(1, "Warehouse"), i) for i in range(4)]
    path = write_video(frames, tmp_path / "wh.mp4", fps=1, hold_frames=2)  # 8 s clip

    p = SurveillancePipeline(db, analyzer=SimulatedAnalyzer())
    p.indexer.frames_dir = tmp_path / "frames"
    gt = person()
    p.analyzer.analyze = lambda img, t, g=None, n="": FrameAnalysis("Warehouse: person", [*gt])  # fixed detection
    list(p.run_video(path, start_time=datetime(2026, 12, 1, 23, 58), zone="Warehouse", loiter_seconds=4))
    rules = {a.rule: a for a in db.alerts(p.session_id).itertuples()}
    assert rules["restricted_zone"].severity == "critical"
    assert "loitering" in rules and " s (since" in rules["loitering"].message


# --------------------------------------------------------------------------- assignment-format text frames
from agent.context import ConversationMemory, SessionContext  # noqa: E402
from drone.text_frames import SAMPLE_SCRIPT, parse_script  # noqa: E402
from utils.summarizer import one_sentence_summary  # noqa: E402
from vision.text_parser import parse_objects  # noqa: E402


def test_text_parser_extracts_every_object():
    objs = parse_objects("Blue Ford F150 entering gate, person in black hoodie loitering near fence")
    assert [(o.label, o.category) for o in objs] == [("Blue Ford F150", "vehicle"),
                                                    ("Person in black hoodie", "person")]
    assert objs[0].activity == "entering gate" and objs[1].signature == "person:black:hoodie"
    assert [o.category for o in parse_objects("a man walking a dog")] == ["person", "animal"]
    assert [o.category for o in parse_objects("two people standing next to a red car")] == \
        ["person", "person", "vehicle"]
    assert parse_objects("No activity, gate closed") == []


def test_text_script_formats_and_midnight_rollover():
    frames = parse_script("Frame 1: Blue truck at gate\n"
                          "Time: 00:01, Location: Gate, Frame: Person loitering\n"
                          "00:05 Back Fence - person climbing fence\n"
                          "Time: 12:00 Location: garage Description: Blue Ford F150 spotted",
                          base_date=datetime(2026, 12, 1).date())
    assert [f.zone for f in frames] == ["Main Gate", "Main Gate", "Back Fence", "Garage"]
    # an untimed leading frame is placed one minute before the first explicit time
    assert frames[0].timestamp == datetime(2026, 12, 1, 0, 0)
    assert frames[1].timestamp == datetime(2026, 12, 1, 0, 1)
    assert frames[3].timestamp == datetime(2026, 12, 1, 12, 0)
    # times that go backwards roll over to the next day
    night = parse_script("Time: 23:59, Location: Gate, Frame: Person at gate\n"
                         "Time: 00:01, Location: Gate, Frame: Person loitering",
                         base_date=datetime(2026, 12, 1).date())
    assert night[1].timestamp == datetime(2026, 12, 2, 0, 1)


def test_time_window_across_days_and_midnight(text_demo):
    """'between 23:55 and 00:05' must find the person even when the session spans several days."""
    db, sid, _ = text_demo
    tools = {t.name: t for t in build_tools(AgentContext(db, sid))}
    ev = json.loads(tools["list_events"].invoke({"category": "person", "start_time": "23:55",
                                                 "end_time": "00:05"}))
    assert ev["count"] >= 1 and all("hoodie" in e["object"] for e in ev["events"])
    agent = SecurityAnalystAgent(db, sid, backend="offline")
    assert "Person in black hoodie" in agent.ask("show people between 23:55 and 00:05").text
    garage = agent.ask("what did you see at the garage?").text
    assert "at **Garage**" in garage and "Person in black hoodie" not in garage
    assert agent.ask("How many people were seen?").text.startswith("**")
    one = agent.ask("Give me a one sentence summary").text
    assert "\n" not in one and one.endswith(").")


@pytest.fixture()
def text_demo(db, tmp_path):
    p = SurveillancePipeline(db)
    p.indexer.frames_dir = tmp_path / "frames"
    results = list(p.run_text(SAMPLE_SCRIPT, base_date=datetime(2026, 12, 1).date()))
    return db, p.session_id, results


def test_assignment_sample_outputs(text_demo):
    """The three sample outputs from the brief: log line, midnight loitering alert, truck query."""
    db, sid, _ = text_demo
    events = db.events(sid)
    assert "Blue Ford F150 spotted at Garage, 12:00" in " ".join(events["description"])
    loiter = db.alerts(sid).query("rule == 'loitering'").iloc[0]
    assert loiter["message"].startswith("Person in black hoodie loitering at Main Gate, 00:01")
    trucks = FrameIndexer(db).search("truck", session_id=sid)
    assert len(trucks) == 5 and set(trucks["zone"]) == {"Garage", "Main Gate"}


def test_battery_recharges_on_dock_between_sorties(text_demo):
    db, sid, _ = text_demo
    assert db.frames(sid)["battery_pct"].min() > 50  # 12:00 → 00:30 with long gaps never drains the drone
    assert "low_battery" not in set(db.alerts(sid)["rule"])


def test_agent_answers_brief_follow_up_questions(text_demo):
    db, sid, _ = text_demo
    agent = SecurityAnalystAgent(db, sid, backend="offline")
    a = agent.ask("What objects were in the video?")
    assert "6 distinct objects" in a.text and "Blue Ford F150" in a.text and "Security guard" in a.text
    a = agent.ask("Did the blue Ford F150 enter twice today?")
    assert a.text.startswith("**Yes**") and "18:40" in a.text and "00:15" in a.text
    a = agent.ask("When was it last seen?")  # pronoun → F150 from the previous turn
    assert "Blue Ford F150" in a.text and "00:15" in a.text and a.context_notes
    a = agent.ask("Was anyone loitering near the main gate?")
    a = agent.ask("What happened there?")  # 'there' → Main Gate
    assert a.text.startswith("**Main Gate:**")


def test_conversation_memory_is_bounded_and_compresses():
    m = ConversationMemory(max_turns=3)
    for i in range(10):
        m.update(f"question {i} about the ford f150", f"answer {i}\nmore detail")
    assert len(m.turns) == 3 and len(m.summary) == 7
    assert m.summary[0].startswith("Q: question 0") and "answer 0" in m.summary[0]
    assert m.last_object == "ford f150"
    q, notes = m.resolve("when was it last seen?")
    assert "ford f150" in q and notes


def test_session_context_is_bounded(text_demo):
    db, sid, _ = text_demo
    digest = SessionContext(db, sid).build()
    assert "Blue Ford F150" in digest and "Top alerts" in digest and len(digest) < 4000


def test_one_sentence_summary(text_demo):
    db, sid, _ = text_demo
    s = one_sentence_summary(build_summary(db, sid))
    assert s.count(".") <= 2 and "Person in black hoodie" in s and "Blue Ford F150" in s


@pytest.mark.skipif(not os.environ.get("DSA_TEST_HF"), reason="set DSA_TEST_HF=1 to run the HF VLM (slow)")
def test_hf_vlm_describes_real_frame():
    from vision.hf_analyzer import HuggingFaceVLMAnalyzer, hf_available

    assert hf_available()
    img = np.full((360, 640, 3), 200, np.uint8)
    cv2.rectangle(img, (200, 120), (440, 260), (40, 40, 200), -1)
    r = HuggingFaceVLMAnalyzer().analyze(img, Telemetry(datetime.now(), 0, 0, 40, 90, 0, 0, "Main Gate"))
    assert r.description.startswith("Main Gate:") and len(r.description) > 20 and r.backend == "hf-blip"


def test_background_mission_runs_without_the_page(db):
    """Missions run in a worker thread, so switching dashboard pages doesn't stop processing."""
    import mission_runner as mr

    m = mr.start_mission(mr.MissionSpec(mode="text", script=SAMPLE_SCRIPT, label="Text frames"), db)
    assert mr.start_mission(mr.MissionSpec(mode="simulation"), db) is m  # one mission at a time
    m.join(60)
    assert m.status == "done" and m.done == m.total == 14
    assert len(db.frames(m.session_id)) == 14 and m.n_alerts == len(db.alerts(m.session_id)) > 0

    stopped = mr.start_mission(mr.MissionSpec(mode="simulation", speed=0.2), db)
    stopped.stop()
    stopped.join(60)
    assert stopped.status == "stopped" and stopped.done < 30
