"""v2.3 progress_goal: the 3D FAP -> touchdown-point progress reward (human decision 2026-11-22).

Checks, on the real env (lga / runway 13, nodelay):
  * steering toward the aim earns positive progress; flying straight away earns negative progress;
  * the FAP gate latches goal_phase 0 -> 1 for a flight that steers to the FAP and then on toward the touchdown point;
  * on synthetic inputs: progress telescopes (circling nets zero), a segment change pays 0 that step, closed after contact.
"""
from __future__ import annotations

import math

import numpy as np

from rl_utils.envs.us1549_env import Env
from rl_utils.rewards import us1549_reward as R


def _pursuit(ri: dict) -> np.ndarray:
    """Hold ~205 kt (pitch) and bank toward the current 3D aim (roll), bank-limited by the FBW."""
    pitch = float(np.clip(0.008 * (ri["airspeed_kcas"] - 205.0), -1, 1))
    brg = ri["_aim_brg"]
    target_bank = float(np.clip(brg * 1.0, -30.0, 30.0))
    roll = float(np.clip(0.05 * (target_bank - ri["roll_deg"]), -1, 1))
    return np.array([pitch, roll, 0.0], dtype=np.float32)


def _fly(policy: str, max_steps: int = 3000):
    env = Env("lga", "nodelay", seed=0, control_mode="sidestick")
    obs, info = env.reset(seed=0, options={"eval_mode": True})
    rs = R.RewardSpec("lga", "navigation")
    rs.reset(info["reward_inputs"])
    total, phases = 0.0, set()
    for _ in range(max_steps):
        ri = info["reward_inputs"]
        if policy == "pursuit":
            ri = dict(ri, _aim_brg=env._aim["aim_bearing_rel_deg"])
            a = _pursuit(ri)
        else:   # straight ahead (the start heading points away from LGA 13), speed hold
            a = np.array([float(np.clip(0.008 * (ri["airspeed_kcas"] - 205.0), -1, 1)), 0.0, 0.0], dtype=np.float32)
        obs, _, term, trunc, info = env.step(a)
        _, parts = rs.step(info["reward_inputs"])
        total += parts.get("progress_goal", 0.0)
        phases.add(info["reward_inputs"]["goal_phase"])
        if term or trunc:
            break
    return total, phases, info["reward_inputs"]


def test_progress_sign_and_fap_latch():
    toward, phases, ri_t = _fly("pursuit")
    away, phases_away, _ = _fly("straight")
    assert toward > 0.3, toward
    assert away < 0.0, away
    assert 1 in phases, f"FAP gate never latched (final aim distance {ri_t['aim_d3_m']:.0f} m)"
    assert phases_away == {0}


def test_progress_synthetic_accounting():
    spec = R.load_spec()
    env = Env("lga", "nodelay", seed=0)
    _, info = env.reset(seed=0, options={"eval_mode": True})
    tpl = dict(info["reward_inputs"])
    rs = R.RewardSpec("lga", "navigation", spec=spec)
    w = rs.spec["stages"]["navigation"]["active_weights"]["progress_goal"]

    def ri(d, phase=0, **kw):
        x = dict(tpl, aim_d3_m=d, goal_phase=phase, touchdown=False, outcome=None)
        x.update(kw)
        return x

    P = rs.P
    C = lambda d: P.close_lin_frac * (1 - min(d / P.close_D0_m, 1)) + (1 - P.close_lin_frac) * math.exp(-d / P.close_sigma_m)
    rs.reset(ri(9000))
    # out and back (circling): nets zero
    got = sum(rs.step(ri(d))[1]["progress_goal"] for d in (8000, 6000, 8000, 9000))
    assert abs(got) < 1e-9
    # approach the FAP, latch, then the touchdown point: the latch step pays 0
    s1 = sum(rs.step(ri(d))[1]["progress_goal"] for d in (5000, 1000, 100))
    assert abs(s1 - w * (C(100) - C(9000))) < 1e-9
    assert rs.step(ri(3000, phase=1))[1]["progress_goal"] == 0.0
    s2 = sum(rs.step(ri(d, phase=1))[1]["progress_goal"] for d in (1500, 200))
    assert abs(s2 - w * (C(200) - C(3000))) < 1e-9
    # closed from the first contact: no settlement, no further pay
    assert rs.step(ri(50, phase=1, touchdown=True))[1]["progress_goal"] == 0.0
    assert rs.step(ri(0, phase=1, touchdown=True))[1]["progress_goal"] == 0.0
