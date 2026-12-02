"""Scripted night-patrol scenario used for simulation mode.

Each step is one camera frame: which zone the drone looks at and what is
actually there (ground truth). The simulated vision backend reads this ground
truth; the Claude / OpenCV backends ignore it and look at the rendered image.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from models import DetectedObject


def _ford(activity: str) -> DetectedObject:
    return DetectedObject("Blue Ford F150", "vehicle", "blue", "Ford F150", activity, 0.94)


def _corolla() -> DetectedObject:
    return DetectedObject("Silver Toyota Corolla", "vehicle", "silver", "Toyota Corolla", "parked", 0.91)


def _van(activity: str) -> DetectedObject:
    return DetectedObject("White delivery van", "vehicle", "white", "Delivery Van", activity, 0.93)


def _hoodie(activity: str) -> DetectedObject:
    return DetectedObject("Person in black hoodie", "person", "black", "hoodie", activity, 0.88)


def _guard(activity: str) -> DetectedObject:
    return DetectedObject("Security guard", "person", "navy", "Security Guard", activity, 0.9)


def _worker(activity: str) -> DetectedObject:
    return DetectedObject("Worker in hi-vis vest", "person", "orange", "Hi-Vis Worker", activity, 0.9)


@dataclass
class ScenarioStep:
    minute: int
    zone: str
    objects: list[DetectedObject] = field(default_factory=list)
    note: str = ""  # scene context used in the generated description


NIGHT_PATROL: list[ScenarioStep] = [
    ScenarioStep(0, "Main Gate", [], "gate closed, street quiet"),
    ScenarioStep(2, "Main Gate", [_ford("entering through gate")], "gate open"),
    ScenarioStep(4, "Parking Lot", [_ford("parking"), _corolla()], ""),
    ScenarioStep(6, "Office", [], "office lights on, no one visible"),
    ScenarioStep(8, "Loading Dock", [_van("unloading"), _worker("unloading pallets")], "dock door open"),
    ScenarioStep(10, "Warehouse", [], "roof and doors secure"),
    ScenarioStep(12, "Back Fence", [], "fence line intact"),
    ScenarioStep(14, "Main Gate", [], "gate closed"),
    ScenarioStep(16, "Parking Lot", [_ford("parked"), _corolla()], ""),
    ScenarioStep(18, "Loading Dock", [_van("departing")], "dock door closing"),
    ScenarioStep(20, "Main Gate", [_van("exiting through gate")], "gate open"),
    ScenarioStep(22, "Warehouse", [], "roof and doors secure"),
    ScenarioStep(24, "Back Fence", [DetectedObject("Stray dog", "animal", "brown", "dog", "wandering", 0.82)], ""),
    ScenarioStep(26, "Main Gate", [_ford("exiting through gate")], "gate open"),
    ScenarioStep(28, "Main Gate", [_hoodie("standing near gate")], "gate closed"),
    ScenarioStep(29, "Main Gate", [_hoodie("pacing outside gate")], "gate closed"),
    ScenarioStep(30, "Main Gate", [_hoodie("looking through gate bars")], "gate closed"),
    ScenarioStep(31, "Main Gate", [_hoodie("standing near gate")], "gate closed"),
    ScenarioStep(33, "Main Gate", [_hoodie("walking along fence")], "gate closed"),
    ScenarioStep(35, "Back Fence", [_hoodie("climbing fence")], "fence line"),
    ScenarioStep(37, "Warehouse", [_hoodie("trying side door")], "side door"),
    ScenarioStep(39, "Parking Lot", [_corolla()], ""),
    ScenarioStep(41, "Main Gate", [_ford("entering through gate slowly")], "gate open"),
    ScenarioStep(43, "Main Gate", [_ford("parked inside gate, lights off")], "gate closed"),
    ScenarioStep(45, "Loading Dock", [], "dock doors shut"),
    ScenarioStep(47, "Warehouse", [_guard("inspecting side door")], "side door"),
    ScenarioStep(49, "Main Gate", [_guard("talking to driver"), _ford("parked inside gate")], "gate closed"),
    ScenarioStep(51, "Main Gate", [_ford("driving away")], "gate closed"),
    ScenarioStep(53, "Back Fence", [], "fence section damaged"),
    ScenarioStep(55, "Office", [_guard("filing report")], "office lights on"),
]


def describe(step: ScenarioStep) -> str:
    """Natural-language frame description (what a VLM would return)."""
    if not step.objects:
        return f"{step.zone}: no people or vehicles visible; {step.note or 'area clear'}."
    parts = [f"{o.label} {o.activity}".strip() for o in step.objects]
    s = f"{step.zone}: " + "; ".join(parts)
    if step.note:
        s += f" ({step.note})"
    return s + "."
