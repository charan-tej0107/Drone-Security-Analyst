"""Render the scripted night patrol into an mp4 for testing the video pipeline.

    python scripts/make_sample_video.py  ->  sample_videos/night_patrol_sample.mp4
"""
from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from drone.scenario import NIGHT_PATROL
from drone.telemetry import DroneSimulator
from pipeline import default_start_time
from vision.frame_renderer import render_scene
from vision.video_processor import write_video


def main(out: Path = config.SAMPLE_VIDEOS_DIR / "night_patrol_sample.mp4", seconds_per_step: int = 2) -> Path:
    start = default_start_time()
    drone = DroneSimulator(start_time=start)
    frames = []
    for i, step in enumerate(NIGHT_PATROL):
        t = drone.step(60, step.zone)
        t.timestamp, t.zone = start + timedelta(minutes=step.minute), step.zone
        frames.append(render_scene(step.zone, step.objects, t, i))
    fps = 4
    path = write_video(frames, out, fps=fps, hold_frames=fps * seconds_per_step)
    print(f"wrote {path} ({len(frames)} scenes, {len(frames) * seconds_per_step}s)")
    return path


if __name__ == "__main__":
    main()
