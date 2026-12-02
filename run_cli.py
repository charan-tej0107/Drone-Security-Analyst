"""Command-line runner – prints logs, alerts and query answers in the assignment's format.

Examples:
    python run_cli.py --text sample_data/text_frames.txt --ask "show all truck events" --summary
    python run_cli.py --simulate --ask "Did the blue Ford F150 enter twice today?"
    python run_cli.py --video sample_videos/night_patrol_sample.mp4 --backend hf --start 23:58 --zone "Main Gate"
    python run_cli.py --ask "What objects were in the video?"          # query the latest session
"""
from __future__ import annotations

import argparse
import io
import sys
from datetime import datetime
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from agent.security_agent import SecurityAnalystAgent  # noqa: E402
from database.db import get_db  # noqa: E402
from drone.text_frames import SAMPLE_SCRIPT  # noqa: E402
from pipeline import SurveillancePipeline  # noqa: E402
from utils.summarizer import build_summary, one_sentence_summary, summary_markdown  # noqa: E402
from vision.image_analyzer import get_analyzer  # noqa: E402

SEV = {"low": "LOW ", "medium": "MED ", "high": "HIGH", "critical": "CRIT"}


def _print_result(r, verbose: bool) -> None:
    t = r.record.telemetry
    if verbose:
        print(f"Frame {r.record.frame_id + 1}: {r.record.analysis.description}   "
              f"[Time: {t.timestamp:%H:%M}, Location: {t.zone}, Alt: {t.altitude_m:.0f} m, Bat: {t.battery_pct:.0f}%]")
    for e in r.events:
        print(f"  Log:   {e.description}")
    for a in r.alerts:
        print(f"  Alert: [{SEV[a.severity]}] {a.message}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--text", help="text-frame script file ('-' for the built-in sample)")
    src.add_argument("--simulate", action="store_true", help="scripted night patrol (synthetic frames)")
    src.add_argument("--video", help="video file to process")
    ap.add_argument("--backend", default=None, help="vision backend: auto|hf|claude|opencv|simulated|text")
    ap.add_argument("--start", default="23:58", help="video: timestamp of first frame (HH:MM)")
    ap.add_argument("--zone", default="Main Gate", help="video: zone the drone is over ('patrol' to move)")
    ap.add_argument("--ask", action="append", default=[], help="question for the analyst agent (repeatable)")
    ap.add_argument("--summary", action="store_true", help="print the session summary")
    ap.add_argument("-q", "--quiet", action="store_true", help="only logs/alerts, no per-frame lines")
    args = ap.parse_args()

    db = get_db()
    sid = db.latest_session_id()
    if args.text or args.simulate or args.video:
        mode = "text" if args.text else "simulation" if args.simulate else "video"
        pipe = SurveillancePipeline(db, analyzer=get_analyzer(mode, args.backend))
        if args.text:
            script = SAMPLE_SCRIPT if args.text == "-" else Path(args.text).read_text(encoding="utf-8")
            gen = pipe.run_text(script)
        elif args.simulate:
            gen = pipe.run_simulation()
        else:
            h, m = map(int, args.start.split(":"))
            gen = pipe.run_video(args.video, start_time=datetime.now().replace(hour=h, minute=m, second=0,
                                                                                 microsecond=0),
                                 zone=None if args.zone == "patrol" else args.zone)
        print(f"== Session {pipe.session_id or '(starting)'} · vision backend: {pipe.analyzer.name}")
        for r in gen:
            _print_result(r, not args.quiet)
        sid = pipe.session_id
        st = db.stats(sid)
        print(f"\n== {st['frames']} frames indexed · {st['events']} events · {st['alerts']} alerts "
              f"({st['high_alerts']} high/critical)")

    if not sid:
        print("No sessions in the database yet – run with --text, --simulate or --video first.")
        return
    if args.summary:
        s = build_summary(db, sid)
        print("\n== Summary (1 sentence)\n" + one_sentence_summary(s))
        print("\n== Session digest\n" + summary_markdown(s))
    if args.ask:
        agent = SecurityAnalystAgent(db, sid)
        print(f"\n== Analyst agent ({agent.backend})")
        for q in args.ask:
            a = agent.ask(q)
            print(f"\nQ: {q}\nA: {a.text}")


if __name__ == "__main__":
    main()
