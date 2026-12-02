"""Turn free-text scene descriptions into structured objects.

Used in two places:
* **text-frame mode** – frames given as text, as in the assignment brief
  ("Frame 1: Blue Ford F150 at gate");
* **Hugging Face VLM** – to pull make/model, colour and activity out of BLIP captions.

Example: "Blue Ford F150 entering gate, person in black hoodie loitering"
    -> [vehicle/blue/Ford F150/entering gate, person/black/hoodie/loitering]
"""
from __future__ import annotations

import re

from models import DetectedObject

COLORS = ("blue", "black", "white", "silver", "grey", "gray", "red", "navy", "orange", "brown", "green",
          "yellow", "dark", "beige")

# multi-word makes first so "ford f150" wins over "ford"
MAKES = {
    "ford f150": ("Ford F150", "truck"), "ford f-150": ("Ford F150", "truck"), "f150": ("Ford F150", "truck"),
    "toyota corolla": ("Toyota Corolla", "car"), "toyota hilux": ("Toyota Hilux", "truck"),
    "honda civic": ("Honda Civic", "car"), "tesla": ("Tesla", "car"), "silverado": ("Chevrolet Silverado", "truck"),
    "delivery van": ("Delivery Van", "van"), "sprinter": ("Mercedes Sprinter", "van"),
}
VEHICLE_WORDS = {
    "pickup truck": "truck", "pickup": "truck", "truck": "truck", "lorry": "truck", "suv": "car", "sedan": "car",
    "car": "car", "van": "van", "bus": "bus", "motorcycle": "motorcycle", "motorbike": "motorcycle",
    "scooter": "motorcycle", "bicycle": "bicycle", "bike": "bicycle", "forklift": "forklift", "vehicle": "vehicle",
}
PERSON_WORDS = ("security guard", "guard", "worker", "intruder", "person", "people", "persons", "man", "men",
                "woman", "women", "boy", "girl", "child", "pedestrian", "someone", "individual", "figure")
ANIMAL_WORDS = ("dog", "cat", "deer", "bird", "fox", "cow", "horse", "animal")
CLOTHING = ("hoodie", "jacket", "hi-vis vest", "vest", "uniform", "coat", "shirt", "t-shirt", "helmet", "mask",
            "backpack", "cap")
ACTIVITY_WORDS = ("entering", "exiting", "leaving", "arriving", "parked", "parking", "driving", "walking",
                  "running", "standing", "loitering", "pacing", "climbing", "crouching", "sitting", "talking",
                  "carrying", "unloading", "loading", "waiting", "approaching", "trying", "looking", "hiding",
                  "wandering", "riding", "crossing", "stopped", "idling", "inspecting", "breaking", "jumping")

_SPLIT = re.compile(r"\s*(?:;|,|\band\b|\bwhile\b|\bwith\b(?=\s+(?:a|an|two|three)\b)|\.)\s*", re.I)
_NUM = {"two": 2, "three": 3, "four": 4, "several": 3, "2": 2, "3": 3, "4": 4}
_ACT = re.compile(r"\b(" + "|".join(ACTIVITY_WORDS) + r")\b((?:\s+[a-z0-9-]+){0,3})")


def _norm_color(w: str) -> str:
    return {"grey": "gray", "dark": "black"}.get(w, w)


def _color_before(chunk: str, pos: int) -> str:
    """Colour word within the 4 words before `pos` (e.g. 'blue ford f150', 'black hoodie')."""
    for w in reversed(re.findall(r"[a-z-]+", chunk[:pos])[-4:]):
        if w in COLORS:
            return _norm_color(w)
    return ""


def _activity(segment: str) -> str:
    """First activity verb in `segment` plus up to 3 following words."""
    m = _ACT.search(segment)
    if not m:
        return ""
    phrase = (m.group(1) + m.group(2)).strip()
    return re.sub(r"\s+(at|near|by|in|on|a|an|the|of|to|next|with)$", "", phrase)


def _mentions(chunk: str) -> list[tuple[int, int, str, str]]:
    """All object mentions as (start, end, kind, key): non-overlapping, in order."""
    found = []
    for kind, keys, plural in (("make", MAKES, ""), ("vehicle", VEHICLE_WORDS, "s?"),
                               ("person", PERSON_WORDS, ""), ("animal", ANIMAL_WORDS, "s?")):
        for k in keys:
            for m in re.finditer(r"\b" + re.escape(k) + plural + r"\b", chunk):
                found.append((m.start(), m.end(), kind, k))
    found.sort(key=lambda f: (f[0], -(f[1] - f[0])))  # earliest first, then longest
    out: list[tuple[int, int, str, str]] = []
    for f in found:
        if out and f[0] < out[-1][1]:
            continue  # overlaps a longer/earlier mention
        # 'ford f150 truck' is one vehicle: drop a generic vehicle word right after a make/vehicle
        if out and f[2] == "vehicle" and out[-1][2] in ("make", "vehicle") and f[0] - out[-1][1] <= 1:
            continue
        out.append(f)
    return out


def parse_objects(text: str, confidence: float = 0.85) -> list[DetectedObject]:
    """Extract people, vehicles and animals from a free-text description."""
    objs: list[DetectedObject] = []
    for raw in _SPLIT.split(text or ""):
        chunk = raw.lower().strip()
        if not chunk or re.search(r"\bno (one|people|person|vehicles?|activity)\b|\bempty\b|\bclear\b", chunk):
            continue
        ms = _mentions(chunk)
        for i, (s0, e0, kind, key) in enumerate(ms):
            seg = chunk[e0:ms[i + 1][0] if i + 1 < len(ms) else len(chunk)]
            activity = _activity(seg) or (_activity(chunk) if len(ms) == 1 else "")
            color = _color_before(chunk, s0)
            if kind == "make":
                name = MAKES[key][0]
                objs.append(DetectedObject(f"{color.title() + ' ' if color else ''}{name}", "vehicle", color, name,
                                           activity, confidence))
            elif kind == "vehicle":
                vtype = VEHICLE_WORDS[key]
                objs.append(DetectedObject(f"{color + ' ' if color else ''}{vtype}".capitalize(), "vehicle", color,
                                           vtype.title(), activity, confidence))
            elif kind == "person":
                cloth = next((c for c in CLOTHING if c in seg), "")
                ccolor = _color_before(seg, seg.index(cloth)) if cloth else color
                if key in ("security guard", "guard"):
                    label, make, ccolor = "Security guard", "Security Guard", ccolor or "navy"
                elif key == "worker" or "hi-vis" in seg:
                    label, make, ccolor = "Worker in hi-vis vest", "Hi-Vis Worker", "orange"
                else:
                    desc = (f" in {ccolor + ' ' if ccolor else ''}{cloth}" if cloth
                            else (f" in {ccolor}" if ccolor else ""))
                    label, make = f"Person{desc}", cloth
                n = 1
                if key in ("people", "persons", "men", "women"):
                    m = re.search(r"\b(two|three|four|several|2|3|4)\s+(?:\w+\s+)?$", chunk[:s0])
                    n = _NUM.get(m.group(1), 2) if m else 2
                objs += [DetectedObject(label, "person", ccolor, make, activity, confidence) for _ in range(n)]
            else:
                objs.append(DetectedObject(f"{color + ' ' if color else ''}{key}".capitalize(), "animal", color,
                                           key, activity, confidence))
    return objs


