"""Module 1 – Drone simulation.

Simulates a docked drone that patrols a property: position (local metres and
lat/lon), altitude, heading, speed, battery drain and mission status.
"""
from __future__ import annotations

import math
import random
from datetime import datetime, timedelta
from typing import ClassVar, Iterator, Optional

import config
from models import Telemetry

_M_PER_DEG_LAT = 111_320.0


def local_to_latlon(x: float, y: float) -> tuple[float, float]:
    lat0, lon0 = config.SITE_ORIGIN
    lat = lat0 + y / _M_PER_DEG_LAT
    lon = lon0 + x / (_M_PER_DEG_LAT * math.cos(math.radians(lat0)))
    return round(lat, 6), round(lon, 6)


def zone_at(x: float, y: float) -> str:
    for z in config.ZONES.values():
        if z.x <= x <= z.x + z.w and z.y <= y <= z.y + z.h:
            return z.name
    return "Open Yard"


class DroneSimulator:
    """Generates telemetry for a patrol mission.

    The drone flies between zone centres. A caller may force the next target
    (`dispatch(zone)`) – used when a scenario or an alert requires the drone
    to investigate a specific area.
    """

    PATROL_ROUTE: ClassVar[tuple[str, ...]] = (
        "Main Gate", "Parking Lot", "Office", "Warehouse", "Loading Dock", "Back Fence",
    )

    def __init__(
        self,
        start_time: Optional[datetime] = None,
        drone_id: str = "DRONE-01",
        cruise_alt_m: float = 40.0,
        seed: int = 7,
    ) -> None:
        self.drone_id = drone_id
        self.time = start_time or datetime.now().replace(microsecond=0)
        self.cruise_alt = cruise_alt_m
        self.x, self.y = config.DOCK_POSITION
        self.alt = 0.0
        self.battery = 100.0
        self.heading = 0.0
        self.speed = 0.0
        self.status = "DOCKED"
        self._route_idx = 0
        self._target: Optional[str] = None
        self._rng = random.Random(seed)

    # ------------------------------------------------------------------ control
    def dispatch(self, zone: str) -> None:
        if zone in config.ZONES:
            self._target = zone
            self.status = "INVESTIGATE"

    def _next_patrol_target(self) -> str:
        z = self.PATROL_ROUTE[self._route_idx % len(self.PATROL_ROUTE)]
        self._route_idx += 1
        return z

    # ------------------------------------------------------------------ stepping
    def step(self, dt_seconds: float = 60.0, target_zone: Optional[str] = None,
             investigate: bool = False) -> Telemetry:
        """Advance the simulation by `dt_seconds` and return the new telemetry.

        `target_zone` routes the next leg; `investigate=True` also descends for a closer look."""
        if target_zone:
            if investigate:
                self.dispatch(target_zone)
            elif target_zone in config.ZONES:
                self._target = target_zone
        target = self._target or self._next_patrol_target()
        self._target = None

        tx, ty = config.ZONES[target].center
        # small jitter so repeated visits don't land on the exact same spot
        tx += self._rng.uniform(-4, 4)
        ty += self._rng.uniform(-4, 4)
        dx, dy = tx - self.x, ty - self.y
        dist = math.hypot(dx, dy)

        if self.battery < 20:
            self.status = "RETURN"
            tx, ty = config.DOCK_POSITION
            dx, dy = tx - self.x, ty - self.y
            dist = math.hypot(dx, dy)
        elif self.status in ("DOCKED", "RETURN"):
            self.status = "PATROL"

        self.heading = (math.degrees(math.atan2(dx, dy)) + 360) % 360 if dist > 0.1 else self.heading
        self.speed = round(min(12.0, dist / max(dt_seconds, 1) * 4), 1) if dist > 0.1 else 0.0
        self.x, self.y = tx, ty
        self.alt = self.cruise_alt + self._rng.uniform(-2.5, 2.5)
        if self.status == "INVESTIGATE":
            self.alt -= 12  # descend for a closer look

        # battery: a sortie flies at most 15 min; longer gaps are spent on the dock charging (2 %/min)
        flight_s = min(dt_seconds, 15 * 60)
        charge_min = max(0.0, dt_seconds - flight_s) / 60.0
        self.battery = min(100.0, self.battery + charge_min * 2.0)
        self.battery = max(0.0, self.battery - (flight_s / 60.0) * 0.9 - dist * 0.004)
        self.time += timedelta(seconds=dt_seconds)
        lat, lon = local_to_latlon(self.x, self.y)
        zone = zone_at(self.x, self.y)
        status = self.status
        if status == "INVESTIGATE":
            self.status = "PATROL"
        return Telemetry(
            timestamp=self.time,
            lat=lat,
            lon=lon,
            altitude_m=round(self.alt, 1),
            battery_pct=round(self.battery, 1),
            heading_deg=round(self.heading, 1),
            speed_mps=self.speed,
            zone=zone,
            status=status,
            x=round(self.x, 1),
            y=round(self.y, 1),
        )

    def patrol(self, n_steps: int, dt_seconds: float = 60.0) -> Iterator[Telemetry]:
        for _ in range(n_steps):
            yield self.step(dt_seconds)
