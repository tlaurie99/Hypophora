"""Thin, reusable wrapper around JSBSim's FGFDMExec.

Keeps all raw property names in one place so scenario envs read like prose. A fresh FDM is built on
every `reset` (loading takes ~ms) so no state (flap/gear kinematics, contact filters) leaks between episodes.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import jsbsim

FPS_TO_KT = 0.592484
KT_TO_FPS = 1.0 / FPS_TO_KT
RAD = math.pi / 180.0
DEG = 180.0 / math.pi
G_FTPS2 = 32.174
STD_SL_PRESSURE_INHG = 29.92
STD_SL_PRESSURE_PSF = 2116.217


def std_pressure_altitude_ft(pressure_inhg: float) -> float:
    """ICAO standard-atmosphere pressure altitude (ft) of a static pressure given in inHg."""
    p_hpa = pressure_inhg * 33.8639
    return 145366.45 * (1.0 - (p_hpa / 1013.25) ** 0.190284)


def pressure_to_msl_offset_ft(altimeter_setting_inhg: float) -> float:
    """Feet to ADD to a standard (29.92) pressure altitude to get altitude on the given altimeter setting (QNH)."""
    return -std_pressure_altitude_ft(altimeter_setting_inhg)


class JsbsimSim:
    """One JSBSim aircraft instance with convenience getters/setters."""

    def __init__(self, aircraft: str = "A320", dt: float = 1.0 / 60.0, aircraft_dir: str | Path | None = None):
        self.aircraft = aircraft
        self.dt = dt
        self.fdm = jsbsim.FGFDMExec(None)
        self.fdm.set_debug_level(0)
        if aircraft_dir is not None:
            self.fdm.set_aircraft_path(str(aircraft_dir))
        if not self.fdm.load_model(aircraft):          # review R10: fail here, not later as "no axis type" in run_ic
            raise RuntimeError(f"JSBSim could not load aircraft {aircraft!r} (aircraft_dir={aircraft_dir})")
        self.fdm.set_dt(dt)
        self.contact_names = self._read_contact_names(aircraft_dir)

    # -- property access -------------------------------------------------------------------------------
    def get(self, prop: str) -> float:
        return self.fdm[prop]

    def set(self, prop: str, value: float) -> None:
        self.fdm[prop] = value

    def __getitem__(self, prop: str) -> float:
        return self.fdm[prop]

    def __setitem__(self, prop: str, value: float) -> None:
        self.fdm[prop] = value

    # -- lifecycle -------------------------------------------------------------------------------------
    def set_initial_conditions(self, ic: dict[str, float]) -> None:
        """Apply ic/* properties in insertion order, then run_ic.

        Order matters in JSBSim: set `ic/vc-kts` before `ic/alpha-deg` and `ic/gamma-deg`, otherwise the
        later speed assignment overwrites the attitude angles.
        """
        for k, v in ic.items():
            self.fdm[k] = v
        self.fdm.run_ic()

    def step(self, n: int = 1) -> bool:
        ok = True
        for _ in range(n):
            ok = self.fdm.run()
        return ok

    @property
    def time_s(self) -> float:
        return self.fdm["simulation/sim-time-sec"]

    # -- misc ------------------------------------------------------------------------------------------
    def _read_contact_names(self, aircraft_dir) -> list[str]:
        """Names of ground-contact points in JSBSim index order (gear/unit[i])."""
        root = Path(aircraft_dir) if aircraft_dir is not None else Path(jsbsim.__file__).parent / "aircraft"
        xml = root / self.aircraft / f"{self.aircraft}.xml"
        try:
            tree = ET.parse(xml)
            return [c.get("name") for c in tree.getroot().iter("contact")]
        except Exception:  # pragma: no cover - names are only used for diagnostics
            return []

    def contacts_in_wow(self) -> list[str]:
        out = []
        for i, name in enumerate(self.contact_names):
            key = "gear/unit/WOW" if i == 0 else f"gear/unit[{i}]/WOW"
            if self.fdm[key] > 0.5:
                out.append(name)
        return out
