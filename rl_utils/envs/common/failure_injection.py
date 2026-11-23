"""Reusable failure injection for JSBSim aircraft.

A failure is a small object with `inject(sim)` (called once after the initial conditions are set) and an optional
`update(sim, t_s)` (called every control step). Scenario envs build a list of them from the scenario yaml.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .jsbsim_core import JsbsimSim


class Failure(Protocol):
    def inject(self, sim: JsbsimSim) -> None: ...
    def update(self, sim: JsbsimSim, t_s: float) -> None: ...


@dataclass
class EngineOut:
    """Engines stop producing thrust (both engines of a twin by default). They stay failed for the episode.

    JSBSim's turbine model has no windmilling/relight logic; with the engine cut off thrust is exactly 0 and no
    windmill drag is added. The clean-wing drag polar of the derived aircraft file was calibrated against the FDR
    glide (both engines out), so the missing windmill drag is absorbed there (see env spec -> fidelity_gaps).
    """

    engines: tuple[int, ...] = (0, 1)

    def inject(self, sim: JsbsimSim) -> None:
        for i in self.engines:
            sim[f"propulsion/engine[{i}]/set-running"] = 0
            sim[f"fcs/throttle-cmd-norm[{i}]"] = 0.0
        sim["propulsion/cutoff_cmd"] = 1

    def update(self, sim: JsbsimSim, t_s: float) -> None:
        for i in self.engines:                  # keep throttles closed; the agent has no throttle anyway
            sim[f"fcs/throttle-cmd-norm[{i}]"] = 0.0


@dataclass
class Apu:
    """Auxiliary power unit as a pure state machine (JSBSim has no electrical model).

    0 = off, 1 = starting, 2 = online. The start is automated (the agent has no APU control). In the real event
    the airplane stayed in Normal law throughout, so the APU has *no* aerodynamic effect here; it is exposed in
    the observation because the scenario asks for it.
    """

    start_time_s: float = 10.0
    online_delay_s: float = 50.0
    state: int = 0

    def inject(self, sim: JsbsimSim) -> None:
        self.state = 0

    def update(self, sim: JsbsimSim, t_s: float) -> None:
        if t_s >= self.start_time_s + self.online_delay_s:
            self.state = 2
        elif t_s >= self.start_time_s:
            self.state = 1
        else:
            self.state = 0


def apply_failures(sim: JsbsimSim, failures: list[Failure]) -> None:
    for f in failures:
        f.inject(sim)


def update_failures(sim: JsbsimSim, failures: list[Failure], t_s: float) -> None:
    for f in failures:
        f.update(sim, t_s)
