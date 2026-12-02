"""Local Vision-Language backend built on Hugging Face Transformers (runs on CPU, no API key).

* **BLIP** (`Salesforce/blip-image-captioning-base`): captions each frame, conditioned on the drone's
  viewpoint ("an aerial security camera view of …"). The caption becomes the frame description.
* **YOLOS-tiny** (`hustvl/yolos-tiny`): a transformer object detector trained on COCO. It returns boxes
  for people, vehicles and animals.
* The two are fused: YOLOS supplies *what and where*, pixel colour supplies the colour, and the BLIP
  caption supplies make/type and activity words when it names the same kind of object (parsed with
  `vision.text_parser`).

Why BLIP rather than CLIP: CLIP only scores image–text similarity against labels you already have,
while BLIP *generates* a free-text description, which is what the security log needs.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Optional

import cv2
import numpy as np

from models import DetectedObject, FrameAnalysis, Telemetry
from vision.frame_renderer import nearest_color
from vision.text_parser import parse_objects

log = logging.getLogger(__name__)

BLIP_MODEL = "Salesforce/blip-image-captioning-base"
DETECTOR_MODEL = "hustvl/yolos-tiny"

# COCO label -> (category, display name)
COCO_MAP = {
    "person": ("person", "Person"), "car": ("vehicle", "Car"), "truck": ("vehicle", "Truck"),
    "bus": ("vehicle", "Bus"), "motorcycle": ("vehicle", "Motorcycle"), "bicycle": ("vehicle", "Bicycle"),
    "dog": ("animal", "Dog"), "cat": ("animal", "Cat"), "bird": ("animal", "Bird"), "horse": ("animal", "Horse"),
    "cow": ("animal", "Cow"), "sheep": ("animal", "Sheep"), "backpack": ("object", "Backpack"),
    "handbag": ("object", "Handbag"), "suitcase": ("object", "Suitcase"),
}

_MODELS: dict = {}


def hf_available() -> bool:
    """True when transformers/torch are installed and both models are in the local HF cache."""
    import importlib.util  # find_spec checks the install without importing torch (~9 s)

    if any(importlib.util.find_spec(m) is None for m in ("torch", "transformers", "huggingface_hub")):
        return False
    from huggingface_hub import try_to_load_from_cache
    return all(isinstance(try_to_load_from_cache(r, "config.json"), str) for r in (BLIP_MODEL, DETECTOR_MODEL))


def _load():
    if not _MODELS:
        import torch
        from transformers import (
            BlipForConditionalGeneration,
            BlipProcessor,
            YolosForObjectDetection,
            YolosImageProcessor,
        )

        torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
        t = time.time()
        _MODELS["blip_proc"] = BlipProcessor.from_pretrained(BLIP_MODEL)
        _MODELS["blip"] = BlipForConditionalGeneration.from_pretrained(BLIP_MODEL).eval()
        _MODELS["det_proc"] = YolosImageProcessor.from_pretrained(DETECTOR_MODEL)
        _MODELS["det"] = YolosForObjectDetection.from_pretrained(DETECTOR_MODEL).eval()
        log.info("Loaded HF vision models in %.1fs", time.time() - t)
    return _MODELS


def _region_color(image: np.ndarray, box: tuple[int, int, int, int], category: str) -> str:
    x, y, w, h = box
    if category == "person":  # torso: middle band, avoids head and legs
        x0, x1, y0, y1 = x + w // 4, x + 3 * w // 4, y + h // 5, y + h // 2
    else:  # central 60 %
        x0, x1, y0, y1 = x + w // 5, x + 4 * w // 5, y + h // 5, y + 4 * h // 5
    roi = image[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)]
    if roi.size == 0:
        return ""
    return nearest_color(tuple(float(c) for c in np.median(roi.reshape(-1, 3), axis=0)))


def clean_caption(text: str) -> str:
    """Drop BLIP's degenerate tails, e.g. "with the text ` ` ` ` …" on frames with on-screen overlays."""
    text = re.sub(r"(?:\s*[`'\".,:;|_-]){3,}.*$", "", text.strip())
    text = re.sub(r"\s*,?\s*with the text\s*$", "", text)
    return text.strip(" ,")


class HuggingFaceVLMAnalyzer:
    name = "hf-blip"

    def __init__(self, det_threshold: float = 0.5) -> None:
        self.m = _load()
        self.det_threshold = det_threshold
        self.last_timing: dict[str, float] = {}

    def caption(self, rgb: np.ndarray) -> str:
        import torch

        proc, model = self.m["blip_proc"], self.m["blip"]
        with torch.inference_mode():
            inputs = proc(images=rgb, text="a security camera view of", return_tensors="pt")
            out = model.generate(**inputs, max_new_tokens=40, num_beams=3, repetition_penalty=1.3)
        return clean_caption(proc.decode(out[0], skip_special_tokens=True))

    def detect(self, rgb: np.ndarray) -> list[tuple[str, float, tuple[int, int, int, int]]]:
        import torch

        proc, model = self.m["det_proc"], self.m["det"]
        h, w = rgb.shape[:2]
        with torch.inference_mode():
            inputs = proc(images=rgb, return_tensors="pt")
            outputs = model(**inputs)
        res = proc.post_process_object_detection(outputs, threshold=self.det_threshold,
                                                 target_sizes=torch.tensor([[h, w]]))[0]
        dets = []
        for score, label, box in zip(res["scores"], res["labels"], res["boxes"], strict=True):
            name = model.config.id2label[int(label)]
            if name not in COCO_MAP:
                continue
            x0, y0, x1, y1 = [round(v) for v in box.tolist()]
            x0, y0 = max(0, x0), max(0, y0)
            dets.append((name, float(score), (x0, y0, max(1, min(w, x1) - x0), max(1, min(h, y1) - y0))))
        return dets

    def analyze(self, image: np.ndarray, telemetry: Telemetry, ground_truth=None, note: str = "") -> FrameAnalysis:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        t0 = time.time()
        caption = self.caption(rgb)
        t1 = time.time()
        dets = self.detect(rgb)
        t2 = time.time()
        self.last_timing = {"caption_s": round(t1 - t0, 2), "detect_s": round(t2 - t1, 2)}

        cap_objs = parse_objects(caption, confidence=0.6)
        objects: list[DetectedObject] = []
        used: set[int] = set()
        for name, score, box in sorted(dets, key=lambda d: -d[1]):
            cat, disp = COCO_MAP[name]
            color = _region_color(image, box, cat)
            # borrow make/type + activity from a caption object of the same category
            match = next((i for i, o in enumerate(cap_objs) if o.category == cat and i not in used), None)
            activity, make = "", ""
            if match is not None:
                used.add(match)
                activity = cap_objs[match].activity
                if cat == "vehicle" and cap_objs[match].make and cap_objs[match].make.lower() not in ("vehicle",):
                    make = cap_objs[match].make
            if cat == "vehicle":
                make = make or disp
                label = f"{color.title()} {make}".strip()
                objects.append(DetectedObject(label, cat, color, make, activity, round(score, 2), box))
            elif cat == "person":
                # torso colour is in the label; left out of the signature because it flickers between frames
                label = f"Person ({color} clothing)" if color else "Person"
                objects.append(DetectedObject(label, cat, "", "", activity, round(score, 2), box))
            else:
                objects.append(DetectedObject(disp if cat == "object" else f"{disp}", cat, "", disp.lower(),
                                              activity, round(score, 2), box))

        if not any(o.category in ("person", "vehicle") for o in objects):
            # YOLOS is trained on photos and misses small or drawn figures (e.g. the synthetic sample video);
            # the OpenCV shape detector adds lower-confidence candidates so the frame is not reported empty.
            from vision.image_analyzer import OpenCVAnalyzer

            extra = [o for o in OpenCVAnalyzer().analyze(image, telemetry).objects
                     if o.category in ("person", "vehicle")]
            objects.extend(extra)
            if extra:
                self.last_timing["opencv_assist"] = len(extra)

        counts: dict[str, int] = {}
        for o in objects:
            counts[o.category] = counts.get(o.category, 0) + 1
        detected = (", ".join(f"{n} {c}{'s' if n > 1 else ''}" for c, n in counts.items())
                    or "no people or vehicles detected")
        description = f"{telemetry.zone}: {caption[0].upper() + caption[1:] if caption else 'Scene'} — {detected}."
        hint = ""
        risky = ("climbing", "breaking", "fire", "smoke", "weapon", "gun", "knife", "fight", "lying on the ground")
        if any(w in caption.lower() for w in risky):
            hint = f"caption mentions: {caption}"
        return FrameAnalysis(description, objects, self.name, hint)


def benchmark(image: np.ndarray, telemetry: Telemetry, n: int = 3) -> dict:
    a = HuggingFaceVLMAnalyzer()
    a.analyze(image, telemetry)  # warm-up
    t = time.time()
    for _ in range(n):
        a.analyze(image, telemetry)
    return {"sec_per_frame": round((time.time() - t) / n, 2), **a.last_timing}


def get_hf_analyzer() -> Optional[HuggingFaceVLMAnalyzer]:
    try:
        return HuggingFaceVLMAnalyzer() if hf_available() else None
    except Exception as e:  # noqa: BLE001 - optional backend; any load failure falls back to OpenCV
        log.warning("HF vision backend unavailable: %s", e)
        return None
