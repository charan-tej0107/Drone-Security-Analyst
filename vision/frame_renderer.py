"""Synthetic drone-camera frames for simulation mode, plus detection overlays.

Frames look like a low-light aerial feed with an on-screen display (OSD), so
the dashboard and the vision backends have a real image to work with even
without recorded footage.
"""
from __future__ import annotations

import hashlib
import math
from typing import Iterable, Optional

import cv2
import numpy as np

from models import DetectedObject, Telemetry

W, H = 960, 540

# BGR colour names used both for drawing and for colour classification
COLOR_BGR = {
    "blue": (180, 90, 30),
    "silver": (175, 175, 170),
    "white": (235, 235, 235),
    "black": (35, 35, 35),
    "navy": (90, 45, 20),
    "orange": (20, 130, 245),
    "brown": (40, 75, 120),
    "red": (40, 40, 200),
    "green": (60, 150, 60),
    "gray": (120, 120, 120),
    "yellow": (40, 210, 230),
}


def _seed(*parts: object) -> int:
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


# --------------------------------------------------------------------------- backgrounds
def _ground(zone: str, rng: np.random.Generator) -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    base = {"Back Fence": (38, 48, 40), "Warehouse": (46, 48, 50)}.get(zone, (52, 54, 56))
    img[:] = base
    noise = rng.normal(0, 6, (H, W, 1)).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    if zone == "Parking Lot":
        for i in range(9):
            x = 80 + i * 95
            cv2.line(img, (x, 60), (x, 230), (150, 150, 140), 2)
            cv2.line(img, (x, 310), (x, 480), (150, 150, 140), 2)
        cv2.line(img, (0, 270), (W, 270), (90, 140, 150), 2)
    elif zone == "Main Gate":
        cv2.rectangle(img, (0, 0), (W, 150), (30, 34, 36), -1)  # street
        for x in range(0, W, 80):
            cv2.line(img, (x, 75), (x + 40, 75), (120, 170, 190), 3)
        cv2.rectangle(img, (0, 150), (W, 170), (85, 85, 85), -1)  # fence line
        cv2.rectangle(img, (380, 140), (580, 178), (70, 110, 120), 2)  # gate
        for x in range(385, 580, 14):
            cv2.line(img, (x, 142), (x, 176), (90, 120, 130), 2)
        cv2.rectangle(img, (620, 190), (700, 260), (60, 70, 75), -1)  # guard hut
        cv2.putText(img, "GATE", (450, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (110, 140, 150), 1)
    elif zone == "Warehouse":
        cv2.rectangle(img, (120, 70), (840, 470), (70, 72, 74), -1)
        for x in range(140, 840, 60):
            cv2.line(img, (x, 70), (x, 470), (82, 84, 86), 2)
        cv2.rectangle(img, (820, 260), (850, 330), (40, 90, 110), -1)  # side door
        for cx in (300, 520, 700):
            cv2.circle(img, (cx, 200), 18, (95, 98, 100), -1)  # roof vents
    elif zone == "Loading Dock":
        cv2.rectangle(img, (0, 0), (W, 120), (68, 70, 72), -1)
        for i, x in enumerate(range(60, W, 180)):
            cv2.rectangle(img, (x, 80), (x + 120, 125), (40, 110, 150) if i == 1 else (55, 58, 60), -1)
        for x in range(0, W, 120):
            cv2.line(img, (x, 140), (x + 60, 500), (90, 120, 130), 1)
    elif zone == "Back Fence":
        for y in range(0, H, 40):
            cv2.line(img, (700, y), (712, y + 40), (110, 110, 105), 2)
        cv2.line(img, (706, 0), (706, H), (120, 120, 115), 3)
        cv2.rectangle(img, (712, 0), (W, H), (28, 40, 32), -1)  # outside: scrub
        for _ in range(60):
            c = (int(rng.integers(25, 50)), int(rng.integers(45, 70)), int(rng.integers(30, 45)))
            cv2.circle(img, (int(rng.integers(720, W)), int(rng.integers(0, H))), int(rng.integers(6, 20)), c, -1)
    elif zone == "Garage":
        cv2.rectangle(img, (120, 40), (840, 200), (66, 68, 72), -1)  # garage building
        for x in range(160, 820, 220):  # roller doors
            cv2.rectangle(img, (x, 120), (x + 170, 200), (88, 92, 96), -1)
            for yy in range(126, 200, 10):
                cv2.line(img, (x + 4, yy), (x + 166, yy), (72, 76, 80), 1)
        cv2.rectangle(img, (0, 200), (W, H), (58, 60, 62), -1)  # apron
        for x in range(60, W, 160):
            cv2.line(img, (x, 230), (x, 500), (120, 140, 140), 2)
    elif zone == "Office":
        cv2.rectangle(img, (200, 60), (760, 330), (75, 78, 82), -1)
        for x in range(230, 740, 70):
            cv2.rectangle(img, (x, 90), (x + 40, 120), (90, 190, 210), -1)  # lit windows
        cv2.rectangle(img, (430, 330), (530, 360), (95, 95, 95), -1)
    return img


# --------------------------------------------------------------------------- objects
def _object_anchor(obj: DetectedObject, zone: str, idx: int) -> tuple[int, int]:
    s = _seed(obj.signature, zone, obj.activity)
    if obj.category == "vehicle":
        if zone == "Main Gate":
            a = obj.activity
            if "outside" in a or "approaching" in a or "driving away" in a:
                return 300 + (s % 200), 60
            return 440, 230
        return 140 + (idx * 260 + s % 120) % 640, 330 if idx % 2 else 120
    if zone == "Main Gate":
        if "talking" in obj.activity:
            return 520, 85
        return 330 + (s % 300), 100 + (s % 30)
    if zone == "Back Fence":
        return 680 + (s % 40), 200 + (s % 160)
    if zone == "Warehouse" and "door" in obj.activity:
        return 790, 280
    return 200 + (s % 560), 200 + (s % 240)


def _draw_vehicle(img: np.ndarray, x: int, y: int, obj: DetectedObject) -> tuple[int, int, int, int]:
    big = "van" in obj.make.lower() or "f150" in obj.make.lower()
    w, h = (190, 90) if big else (160, 76)
    col = COLOR_BGR.get(obj.color, COLOR_BGR["gray"])
    cv2.rectangle(img, (x + 6, y + 8), (x + w + 6, y + h + 8), (20, 20, 20), -1)  # shadow
    cv2.rectangle(img, (x, y), (x + w, y + h), col, -1)
    shade = tuple(int(c * 0.55) for c in col)
    if "f150" in obj.make.lower():  # pickup bed
        cv2.rectangle(img, (x + 8, y + 10), (x + 85, y + h - 10), shade, -1)
        cv2.rectangle(img, (x + 100, y + 12), (x + 135, y + h - 12), (60, 50, 40), -1)
    else:
        cv2.rectangle(img, (x + w - 70, y + 10), (x + w - 40, y + h - 10), (60, 50, 40), -1)
    if "lights off" not in obj.activity:
        for yy in (y + 14, y + h - 14):
            cv2.circle(img, (x + w - 4, yy), 6, (200, 255, 255), -1)
    return x, y, w + 8, h + 8


def _draw_person(img: np.ndarray, x: int, y: int, obj: DetectedObject) -> tuple[int, int, int, int]:
    col = COLOR_BGR.get(obj.color, COLOR_BGR["gray"])
    cv2.ellipse(img, (x + 8, y + 40), (20, 9), 0, 0, 360, (22, 22, 22), -1)  # shadow
    cv2.ellipse(img, (x, y + 22), (18, 26), 0, 0, 360, col, -1)  # body / shoulders
    cv2.circle(img, (x, y), 11, (120, 150, 185), -1)  # head
    if obj.color in ("black", "navy"):
        cv2.ellipse(img, (x, y + 22), (18, 26), 0, 0, 360, (110, 110, 110), 1)  # rim light
    return x - 26, y - 18, 52, 72


def _draw_animal(img: np.ndarray, x: int, y: int, obj: DetectedObject) -> tuple[int, int, int, int]:
    col = COLOR_BGR.get(obj.color, COLOR_BGR["brown"])
    cv2.ellipse(img, (x, y), (26, 11), 15, 0, 360, col, -1)
    cv2.circle(img, (x + 26, y + 6), 8, col, -1)
    return x - 32, y - 18, 72, 38


def render_scene(zone: str, objects: list[DetectedObject], telemetry: Telemetry, frame_id: int) -> np.ndarray:
    """Draw the scene and set each object's ground-truth `bbox` in place."""
    rng = np.random.default_rng(_seed(zone, frame_id))
    img = _ground(zone, rng)
    for i, obj in enumerate(objects):
        x, y = _object_anchor(obj, zone, i)
        if obj.category == "vehicle":
            obj.bbox = _draw_vehicle(img, x, y, obj)
        elif obj.category == "person":
            obj.bbox = _draw_person(img, x, y, obj)
        else:
            obj.bbox = _draw_animal(img, x, y, obj)

    # low-light look: darken, green-cyan tint, vignette, sensor noise
    night = telemetry.timestamp.hour >= 20 or telemetry.timestamp.hour < 6
    f = img.astype(np.float32)
    if night:
        f *= np.array([0.95, 1.05, 0.85], np.float32) * 1.08
    yy, xx = np.mgrid[0:H, 0:W]
    vign = 1 - 0.35 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / 2
    f *= vign[..., None]
    f += rng.normal(0, 4, f.shape)
    img = np.clip(f, 0, 255).astype(np.uint8)
    draw_osd(img, telemetry, zone)
    return img


def draw_osd(img: np.ndarray, t: Telemetry, zone: str) -> None:
    """Drone camera on-screen display."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    c = (210, 230, 220)
    cv2.putText(img, f"DRONE-01  CAM-GIMBAL  {zone.upper()}", (18, 30), font, 0.55, c, 1, cv2.LINE_AA)
    cv2.putText(img, t.timestamp.strftime("%Y-%m-%d %H:%M:%S"), (W - 210, 30), font, 0.55, c, 1, cv2.LINE_AA)
    cv2.circle(img, (W - 228, 25), 6, (40, 40, 230), -1)
    cv2.putText(
        img,
        f"ALT {t.altitude_m:5.1f}m   HDG {t.heading_deg:05.1f}   SPD {t.speed_mps:4.1f}m/s   "
        f"{t.lat:.5f}, {t.lon:.5f}   BAT {t.battery_pct:4.1f}%",
        (18, H - 18), font, 0.48, c, 1, cv2.LINE_AA,
    )
    cx, cy = W // 2, H // 2  # reticle
    for a, b in (((cx - 30, cy), (cx - 10, cy)), ((cx + 10, cy), (cx + 30, cy)),
                 ((cx, cy - 30), (cx, cy - 10)), ((cx, cy + 10), (cx, cy + 30))):
        cv2.line(img, a, b, c, 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- overlays
TEAL = (170, 212, 45)
AMBER = (40, 175, 245)
RED = (70, 70, 235)


def annotate(
    img: np.ndarray, objects: Iterable[DetectedObject], alert_signatures: Optional[set[str]] = None,
    warn_signatures: Optional[set[str]] = None,
) -> np.ndarray:
    """Draw bounding boxes with labels (teal = normal, amber = watch, red = alert)."""
    out = img.copy()
    alert_signatures = alert_signatures or set()
    warn_signatures = warn_signatures or set()
    for o in objects:
        if not o.bbox:
            continue
        x, y, w, h = map(int, o.bbox)
        col = RED if o.signature in alert_signatures else AMBER if o.signature in warn_signatures else TEAL
        overlay = out.copy()
        cv2.rectangle(overlay, (x, y), (x + w, y + h), col, -1)
        out = cv2.addWeighted(overlay, 0.12, out, 0.88, 0)
        cv2.rectangle(out, (x, y), (x + w, y + h), col, 2, cv2.LINE_AA)
        # corner ticks
        L = max(8, min(w, h) // 5)
        for (px, py, dx, dy) in ((x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)):
            cv2.line(out, (px, py), (px + dx * L, py), col, 4)
            cv2.line(out, (px, py), (px, py + dy * L), col, 4)
        text = f"{o.label.upper()}  {o.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = y - 8 if y - th - 10 > 0 else y + h + th + 8
        cv2.rectangle(out, (x, ty - th - 6), (x + tw + 10, ty + 4), col, -1)
        cv2.putText(out, text, (x + 5, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 15, 15), 1, cv2.LINE_AA)
    return out


def nearest_color(bgr: tuple[float, float, float]) -> str:
    """Map a mean BGR colour to the closest named colour."""
    best, best_d = "gray", math.inf
    for name, ref in COLOR_BGR.items():
        d = sum((a - b) ** 2 for a, b in zip(bgr, ref, strict=True))
        if d < best_d:
            best, best_d = name, d
    return best
