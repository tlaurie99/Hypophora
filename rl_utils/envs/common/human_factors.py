"""Human-factors (fairness) components, composed by the scenario env.

* `HumanFactors.from_scenario(...)` turns the scenario `human_factors` block + a fairness label into settings.
  Labels: `nodelay` (nothing applies) and `delay<N>` (reaction delay + observation noise + N s decision delay,
  where the first N s are replayed from the real crew's recorded control inputs, then control is handed to the agent).
* `ActionDelay`   - FIFO that delays the agent's action by `reaction_delay_s` (control-input latency).
* `ObservationNoise` - Gaussian instrument noise on selected observation channels.
* `FdrReplay`     - sidestick/flap commands from the ground-truth FDR for the decision-delay window.
"""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class HumanFactors:
    label: str = "nodelay"
    reaction_delay_s: float = 0.0
    decision_delay_s: float = 0.0
    obs_noise: dict[str, float] = field(default_factory=dict)   # channel -> sigma

    @property
    def active(self) -> bool:
        return self.reaction_delay_s > 0 or self.decision_delay_s > 0 or bool(self.obs_noise)

    @classmethod
    def from_scenario(cls, hf_block: dict, fairness: str) -> "HumanFactors":
        if fairness == "nodelay":
            return cls(label="nodelay")
        m = re.fullmatch(r"delay(\d+(?:\.\d+)?)", fairness)
        if not m:
            raise ValueError(f"unknown fairness setting {fairness!r}; use 'nodelay' or 'delay<seconds>' e.g. 'delay35'")
        return cls(
            label=fairness,
            reaction_delay_s=float(hf_block.get("reaction_delay_s") or 0.0),
            decision_delay_s=float(m.group(1)),
            obs_noise={k: float(v) for k, v in (hf_block.get("obs_noise") or {}).items()},
        )


class ActionDelay:
    """Delays actions by an integer number of control steps (reaction_delay_s / dt, rounded)."""

    def __init__(self, delay_s: float, dt_s: float, neutral: np.ndarray):
        self.n = int(round(delay_s / dt_s))
        self.neutral = np.asarray(neutral, dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        self.buf: deque = deque([self.neutral.copy() for _ in range(self.n)], maxlen=max(self.n, 1))

    def push(self, action: np.ndarray) -> np.ndarray:
        if self.n == 0:
            return np.asarray(action, dtype=np.float32)
        out = self.buf.popleft()
        self.buf.append(np.asarray(action, dtype=np.float32).copy())
        return out


class ObservationNoise:
    """Adds N(0, sigma) instrument noise. One noise draw per instrument, shared by every channel it drives.

    sigmas:      instrument -> sigma, e.g. {"airspeed_kt": 2, "altitude_ft": 20}
    channel_map: instrument -> observation channels it feeds, e.g. {"altitude_ft": ["altitude_msl_ft", "altitude_agl_ft"]}
    """

    def __init__(self, sigmas: dict[str, float], channel_map: dict[str, list[str]]):
        self.sigmas = sigmas
        self.channel_map = channel_map

    def apply(self, values: dict[str, float], rng: np.random.Generator) -> dict[str, float]:
        out = dict(values)
        for instrument, sigma in self.sigmas.items():
            if sigma <= 0:
                continue
            noise = float(rng.normal(0.0, sigma))
            for ch in self.channel_map.get(instrument, []):
                if ch in out:
                    out[ch] = out[ch] + noise
        return out


class FdrReplay:
    """Control inputs of the real crew from ground_truth.parquet (1 Hz, linearly interpolated).

    Left (Captain) and right (First Officer) sidesticks are summed and clipped, as on the A320 (algebraic sum).
    Full deflection is taken as +/-16 deg pitch and +/-20 deg roll (A320 sidestick travel; assumption).
    """

    PITCH_FULL_DEG = 16.0
    ROLL_FULL_DEG = 20.0

    def __init__(self, parquet: str | Path):
        df = pd.read_parquet(parquet).sort_values("t_since_strike_s")
        self.t = df["t_since_strike_s"].to_numpy(dtype=float)
        pitch = df["stick_pitch_l_deg"].fillna(0).to_numpy() + df["stick_pitch_r_deg"].fillna(0).to_numpy()
        roll = df["stick_roll_l_deg"].fillna(0).to_numpy() + df["stick_roll_r_deg"].fillna(0).to_numpy()
        self.pitch = np.clip(pitch / self.PITCH_FULL_DEG, -1, 1)
        self.roll = np.clip(roll / self.ROLL_FULL_DEG, -1, 1)
        lever = df["flap_lever_pos"].astype(str).str.extract(r"(\d+)")[0].astype(float).fillna(0).to_numpy()
        self.flap_lever = lever
        self.theta = df["pitch_deg"].interpolate().bfill().ffill().to_numpy(dtype=float)
        self.phi = df["roll_deg"].interpolate().bfill().ffill().to_numpy(dtype=float)

    # -- closed-loop replay ------------------------------------------------------------------------------
    # Replaying the recorded stick deflections open-loop does not reproduce the real flight in a different
    # flight-control model (the stick->surface mapping differs), and errors compound over 35 s. Instead the replay
    # drives the simulated sidestick so that pitch and bank *track the recorded FDR attitude*. The handoff state is
    # then close to the real aircraft's state at t = decision delay.
    def tracking_sticks(self, t_s: float, theta_deg: float, phi_deg: float, q_dps: float,
                        kp_pitch: float = 0.12, kd_pitch: float = 0.06, kp_roll: float = 0.12) -> tuple[float, float]:
        """Sidestick (pitch, roll) in [-1, 1] that drives the aircraft attitude towards the recorded FDR attitude."""
        th_ref = float(np.interp(t_s, self.t, self.theta))
        ph_ref = float(np.interp(t_s, self.t, self.phi))
        sp = kp_pitch * (th_ref - theta_deg) - kd_pitch * q_dps
        sr = kp_roll * (ph_ref - phi_deg)
        return float(np.clip(sp, -1, 1)), float(np.clip(sr, -1, 1))

    def sticks(self, t_s: float) -> tuple[float, float]:
        return float(np.interp(t_s, self.t, self.pitch)), float(np.interp(t_s, self.t, self.roll))

    def flap_lever_at(self, t_s: float) -> int:
        i = int(np.clip(np.searchsorted(self.t, t_s, side="right") - 1, 0, len(self.t) - 1))
        return int(self.flap_lever[i])
