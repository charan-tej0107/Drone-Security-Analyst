"""Central configuration for the Drone Security Analyst Agent.

Everything is overridable through environment variables (or a `.env` file),
so the same code runs fully offline for demos and switches to a real
Vision-Language Model / LLM when credentials are available.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FRAMES_DIR = DATA_DIR / "frames"
SAMPLE_VIDEOS_DIR = BASE_DIR / "sample_videos"
DB_PATH = Path(os.getenv("DSA_DB_PATH", DATA_DIR / "drone_security.db"))

for _d in (DATA_DIR, FRAMES_DIR, SAMPLE_VIDEOS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


# --------------------------------------------------------------------------- AI backends
# Vision backend: "auto" | "claude" | "opencv" | "simulated"
VISION_BACKEND = os.getenv("DSA_VISION_BACKEND", "auto").lower()
# Agent backend: "auto" | "claude" | "ollama" | "offline"
AGENT_BACKEND = os.getenv("DSA_AGENT_BACKEND", "auto").lower()

CLAUDE_MODEL = os.getenv("DSA_CLAUDE_MODEL", "claude-opus-5-5")
CLAUDE_VISION_MODEL = os.getenv("DSA_CLAUDE_VISION_MODEL", CLAUDE_MODEL)
OLLAMA_MODEL = os.getenv("DSA_OLLAMA_MODEL", "")  # e.g. "llama3.1" – empty disables


def claude_available() -> bool:
    """True when the Anthropic SDK is installed and an API key is explicitly configured."""
    import importlib.util  # find_spec checks the install without paying the ~10 s import cost

    return bool(os.getenv("ANTHROPIC_API_KEY")) and importlib.util.find_spec("anthropic") is not None


# --------------------------------------------------------------------------- property / site
@dataclass(frozen=True)
class Zone:
    name: str
    x: float  # local metres east of site origin
    y: float  # local metres north of site origin
    w: float
    h: float
    restricted: bool = False
    perimeter: bool = False

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2


# A fictional gated warehouse property (~200 m x 140 m).
SITE_NAME = "Northgate Logistics Yard"
SITE_ORIGIN = (18.56420, 73.77310)  # lat, lon of the south-west corner (fictional site)
DOCK_POSITION = (100.0, 70.0)  # drone dock, local metres

ZONES: dict[str, Zone] = {
    "Main Gate": Zone("Main Gate", 0, 55, 30, 30, perimeter=True),
    "Parking Lot": Zone("Parking Lot", 35, 10, 60, 45),
    "Office": Zone("Office", 35, 95, 40, 35),
    "Garage": Zone("Garage", 78, 95, 24, 35),
    "Warehouse": Zone("Warehouse", 105, 60, 60, 70, restricted=True),
    "Loading Dock": Zone("Loading Dock", 105, 10, 60, 40),
    "Back Fence": Zone("Back Fence", 175, 10, 25, 120, restricted=True, perimeter=True),
}

# --------------------------------------------------------------------------- security rules
@dataclass
class RuleConfig:
    night_start_hour: int = 22          # activity window considered "after hours"
    night_end_hour: int = 5
    loiter_minutes: float = 3.0         # same person in same zone for >= this long
    loiter_min_sightings: int = 3
    repeat_vehicle_threshold: int = 3   # sightings of same vehicle within window
    repeat_vehicle_window_hours: float = 24.0
    alert_cooldown_minutes: float = 10.0  # suppress identical alerts inside this window
    restricted_zones: tuple[str, ...] = field(
        default_factory=lambda: tuple(z.name for z in ZONES.values() if z.restricted)
    )
    perimeter_zones: tuple[str, ...] = field(
        default_factory=lambda: tuple(z.name for z in ZONES.values() if z.perimeter)
    )
    # Registered vehicles / staff never trigger "unknown object" style alerts.
    authorized_signatures: tuple[str, ...] = (
        "vehicle:white:delivery van",
        "vehicle:silver:toyota corolla",
        "person:navy:security guard",
        "person:orange:hi-vis worker",
    )


RULES = RuleConfig()

# --------------------------------------------------------------------------- processing
FRAME_SAMPLE_SECONDS = float(os.getenv("DSA_FRAME_SAMPLE_SECONDS", "2.0"))
MAX_VIDEO_FRAMES = int(os.getenv("DSA_MAX_VIDEO_FRAMES", "60"))
DEBUG = _env_bool("DSA_DEBUG")
