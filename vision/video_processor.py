"""Module 2 – Video processing: sample frames from a video file with OpenCV."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

import config


@dataclass
class VideoFrame:
    index: int            # sequential sampled-frame index
    source_frame: int     # frame number in the original video
    offset_s: float       # seconds from video start
    image: np.ndarray     # BGR


def video_info(path: str | Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    info = {
        "fps": round(fps, 2),
        "frames": n,
        "duration_s": round(n / fps, 1) if fps else 0,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info


def extract_frames(
    path: str | Path,
    every_seconds: float = config.FRAME_SAMPLE_SECONDS,
    max_frames: int = config.MAX_VIDEO_FRAMES,
    resize_width: int = 960,
) -> Iterator[VideoFrame]:
    """Yield one frame every `every_seconds` seconds (resized to `resize_width`)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(fps * every_seconds))
    idx = src = 0
    try:
        while idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if src % step == 0:
                if resize_width and frame.shape[1] != resize_width:
                    scale = resize_width / frame.shape[1]
                    frame = cv2.resize(frame, (resize_width, int(frame.shape[0] * scale)))
                yield VideoFrame(idx, src, round(src / fps, 2), frame)
                idx += 1
            src += 1
    finally:
        cap.release()


def write_video(frames: list[np.ndarray], path: str | Path, fps: float = 2.0, hold_frames: int = 1) -> Path:
    """Write BGR frames to an mp4 (each frame repeated `hold_frames` times)."""
    path = Path(path)
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        for _ in range(hold_frames):
            vw.write(f)
    vw.release()
    return path
