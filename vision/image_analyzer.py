"""Module 3 – AI vision analysis.

Three interchangeable backends behind one interface:

* ``ClaudeVisionAnalyzer`` – a Vision-Language Model (Claude) returns a
  structured description + object list for each frame.
* ``OpenCVAnalyzer`` – classical CV fallback (motion / saliency blobs, HOG
  person detector, colour naming). Fully offline.
* ``SimulatedAnalyzer`` – returns scenario ground truth; used for the
  scripted demo and for deterministic tests.
"""
from __future__ import annotations

import base64
import logging
from typing import Optional, Protocol

import cv2
import numpy as np

import config
from models import DetectedObject, FrameAnalysis, Telemetry
from vision.frame_renderer import nearest_color

log = logging.getLogger(__name__)


class Analyzer(Protocol):
    name: str

    def analyze(
        self, image: np.ndarray, telemetry: Telemetry, ground_truth: Optional[list[DetectedObject]] = None,
        note: str = "",
    ) -> FrameAnalysis: ...


# --------------------------------------------------------------------------- simulated
class SimulatedAnalyzer:
    name = "simulated"

    def analyze(self, image, telemetry, ground_truth=None, note=""):
        from drone.scenario import ScenarioStep, describe

        objs = [DetectedObject(**{k: getattr(o, k) for k in o.__dataclass_fields__}) for o in (ground_truth or [])]
        desc = describe(ScenarioStep(0, telemetry.zone, objs, note))
        return FrameAnalysis(description=desc, objects=objs, backend=self.name)


# --------------------------------------------------------------------------- OpenCV
class OpenCVAnalyzer:
    """Offline detector: motion + saliency blobs classified by size/shape/colour."""

    name = "opencv"

    def __init__(self) -> None:
        self._bg = cv2.createBackgroundSubtractorMOG2(history=30, varThreshold=32, detectShadows=False)
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self._last_zone: Optional[str] = None

    def _blobs(self, image: np.ndarray, zone: str) -> list[tuple[int, int, int, int]]:
        if zone != self._last_zone:  # scene cut -> reset motion model
            self._bg = cv2.createBackgroundSubtractorMOG2(history=30, varThreshold=32, detectShadows=False)
            self._last_zone = zone
        motion = self._bg.apply(image)
        # saliency: pixels that differ strongly from a heavily blurred background
        # (Lab colour distance, so dark-on-dark and colour-on-grey objects both stand out)
        small = cv2.GaussianBlur(image, (5, 5), 0)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        bg = np.dstack([cv2.medianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[..., k], 61) for k in range(3)])
        dist = np.linalg.norm(lab - bg.astype(np.float32), axis=2)
        sal = (dist > 24).astype(np.uint8) * 255
        gray = lab[..., 0]
        mask = cv2.bitwise_or(sal, motion if motion.mean() < 60 else np.zeros_like(motion))
        # ignore OSD text rows
        mask[:45] = 0
        mask[-40:] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cnts:
            area = cv2.contourArea(c)
            if area < 900:
                continue
            x, y, w, h = cv2.boundingRect(c)
            extent = area / float(w * h)
            # local contrast: blob interior vs a ring around it
            m = np.zeros(gray.shape, np.uint8)
            cv2.drawContours(m, [c], -1, 255, -1)
            ring = cv2.dilate(m, np.ones((21, 21), np.uint8)) & ~m
            contrast = float(np.linalg.norm(lab[m > 0].mean(axis=0) - lab[ring > 0].mean(axis=0))) \
                if ring.any() else 0.0
            out.append(((x, y, w, h), extent, contrast))
        return sorted(out, key=lambda b: -b[0][2] * b[0][3])[:12]

    def analyze(self, image, telemetry, ground_truth=None, note=""):
        objects: list[DetectedObject] = []
        w_img = image.shape[1]
        scale = w_img / 960
        for (x, y, w, h), extent, contrast in self._blobs(image, telemetry.zone):
            area = (w * h) / (scale * scale)
            if contrast < 22:
                continue  # blends into the surroundings – texture, shadows, vegetation
            if area < 6000 and extent > 0.9:
                continue  # small perfect rectangles are structures (windows, doors, signs)
            roi = image[y:y + h, x:x + w]
            color = nearest_color(tuple(float(c) for c in roi.reshape(-1, 3).mean(axis=0)))
            aspect = w / max(h, 1)
            if (area > 9000 and aspect > 1.3) or area > 16000:
                cat, label = "vehicle", f"{color.title()} vehicle"
            elif 1200 < area < 9000 and 0.4 < aspect < 1.3 and extent < 0.9:
                cat, label = "person", f"Person ({color} clothing)"
            elif area < 4000 and aspect >= 1.4:
                cat, label = "animal", "Small animal"
            else:
                continue  # unclassified structure
            # Colour estimates from blob pixels flicker between frames, so keep colour in the label
            # but out of the identity signature – otherwise one object becomes many tracks.
            sig_color = ""
            objects.append(DetectedObject(label, cat, sig_color, "", "", 0.6, (int(x), int(y), int(w), int(h))))

        # HOG people detector helps on real footage
        try:
            rects, weights = self._hog.detectMultiScale(image, winStride=(8, 8), padding=(8, 8), scale=1.05)
            for (x, y, w, h), wt in zip(rects, np.ravel(weights), strict=True):
                if wt > 0.6 and not any(_iou((x, y, w, h), o.bbox) > 0.3 for o in objects if o.bbox):
                    objects.append(DetectedObject("Person", "person", "", "", "", float(min(0.95, wt)),
                                                  (int(x), int(y), int(w), int(h))))
        except cv2.error:
            pass

        if not objects:
            desc = f"{telemetry.zone}: no significant objects detected."
        else:
            counts: dict[str, int] = {}
            for o in objects:
                counts[o.category] = counts.get(o.category, 0) + 1
            desc = f"{telemetry.zone}: " + ", ".join(f"{n} {c}{'s' if n > 1 else ''}" for c, n in counts.items())
            desc += " detected (" + "; ".join(o.label for o in objects[:5]) + ")."
        return FrameAnalysis(description=desc, objects=objects, backend=self.name)


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / float(aw * ah + bw * bh - inter + 1e-6)


# --------------------------------------------------------------------------- Claude VLM
try:
    from pydantic import BaseModel, Field

    class _VLMObject(BaseModel):
        label: str = Field(description="Short human label, e.g. 'Blue Ford F150' or 'Person in black hoodie'")
        category: str = Field(description="One of: person, vehicle, animal, object")
        color: str = Field(description="Dominant colour, lowercase, e.g. 'blue'")
        make: str = Field(description="Vehicle make/model or clothing descriptor; empty string if unknown")
        activity: str = Field(description="What it is doing, e.g. 'entering through gate', 'loitering'")
        confidence: float = Field(description="0-1 confidence")
        bbox: list[int] = Field(description="[x, y, width, height] in pixels of the given image; [] if unsure")

    class _VLMFrame(BaseModel):
        description: str = Field(description="One or two sentence security-oriented description of the scene")
        objects: list[_VLMObject]
        threat_hint: str = Field(description="Anything suspicious a security analyst should know; empty if none")

except ImportError:  # pragma: no cover - pydantic missing
    _VLMFrame = None  # type: ignore


VLM_SYSTEM = (
    "You are the vision module of an autonomous security drone patrolling a private property. "
    "For each camera frame, list every person, vehicle, animal or notable object you can see, with colour, "
    "make/model (vehicles) or clothing (people), and current activity. Be literal: do not invent objects that "
    "are not visible. Ignore the on-screen display text (timestamp, altitude, coordinates)."
)


class ClaudeVisionAnalyzer:
    name = "claude"

    def __init__(self, model: str = config.CLAUDE_VISION_MODEL) -> None:
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model

    def analyze(self, image, telemetry, ground_truth=None, note=""):
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise ValueError("could not JPEG-encode frame")
        b64 = base64.standard_b64encode(buf.tobytes()).decode()
        h, w = image.shape[:2]
        prompt = (
            f"Frame from drone camera over zone '{telemetry.zone}' at "
            f"{telemetry.timestamp:%Y-%m-%d %H:%M} (image {w}x{h}px, altitude {telemetry.altitude_m} m). "
            "Describe it for the security log."
        )
        resp = self.client.messages.parse(
            model=self.model,
            max_tokens=4000,
            system=VLM_SYSTEM,
            output_config={"effort": "low"},
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
                    {"type": "text", "text": prompt},
                ],
            }],
            output_format=_VLMFrame,
        )
        if resp.stop_reason == "refusal" or resp.parsed_output is None:
            raise RuntimeError(f"VLM returned no structured output (stop_reason={resp.stop_reason})")
        parsed = resp.parsed_output
        objs = []
        for o in parsed.objects:
            cat = o.category.lower().strip()
            cat = cat if cat in {"person", "vehicle", "animal", "object"} else "object"
            bbox = tuple(int(v) for v in o.bbox[:4]) if len(o.bbox) >= 4 else None
            objs.append(DetectedObject(o.label, cat, o.color.lower(), o.make, o.activity,
                                       float(max(0.0, min(1.0, o.confidence))), bbox))
        return FrameAnalysis(parsed.description, objs, self.name, parsed.threat_hint)


class FallbackAnalyzer:
    """Wraps a primary analyzer; uses the fallback when the primary raises."""

    def __init__(self, primary: Analyzer, fallback: Analyzer) -> None:
        self.primary, self.fallback = primary, fallback
        self.name = primary.name
        self.errors = 0

    def analyze(self, image, telemetry, ground_truth=None, note=""):
        try:
            return self.primary.analyze(image, telemetry, ground_truth, note)
        except Exception as e:  # noqa: BLE001 - network / quota / parsing problems must not stop the patrol
            self.errors += 1
            log.warning("Vision backend %s failed (%s); using %s", self.primary.name, e, self.fallback.name)
            return self.fallback.analyze(image, telemetry, ground_truth, note)


def get_analyzer(mode: str = "simulation", backend: Optional[str] = None) -> Analyzer:
    """Pick a vision backend.

    mode: 'simulation' (synthetic scripted frames) | 'video' (real footage) | 'text' (text-described frames)
    backend: 'auto' | 'claude' | 'hf' | 'opencv' | 'simulated' | 'text'

    auto, video  -> Claude VLM if ANTHROPIC_API_KEY, else local Hugging Face BLIP+YOLOS if cached, else OpenCV
    auto, simulation -> scenario ground truth (synthetic drawings are not meaningful VLM input)
    auto, text   -> text parser (the frame text *is* the description)
    """
    from vision.hf_analyzer import get_hf_analyzer, hf_available

    backend = (backend or config.VISION_BACKEND).lower()
    if mode == "text" or backend == "text":
        return TextFrameAnalyzer()
    offline: Analyzer = SimulatedAnalyzer() if mode == "simulation" else OpenCVAnalyzer()
    if backend == "simulated":
        return SimulatedAnalyzer()
    if backend == "opencv":
        return OpenCVAnalyzer()
    if backend == "claude" or (backend == "auto" and mode == "video"):
        if config.claude_available():
            return FallbackAnalyzer(ClaudeVisionAnalyzer(), offline)
    if backend == "hf" or (backend == "auto" and mode == "video" and hf_available()):
        hf = get_hf_analyzer()
        if hf is not None:
            return FallbackAnalyzer(hf, offline)
    return offline


class TextFrameAnalyzer:
    """Frames supplied as text (assignment format: "Frame 1: Blue truck at gate").

    The note carries the frame text; objects are extracted with the same parser used for VLM captions.
    """

    name = "text"

    def analyze(self, image, telemetry, ground_truth=None, note=""):
        from vision.text_parser import parse_objects

        objs = list(ground_truth) if ground_truth else parse_objects(note)
        text = note.strip().rstrip(".")
        return FrameAnalysis(f"{telemetry.zone}: {text}." if text else f"{telemetry.zone}: no activity.",
                             objs, self.name)
