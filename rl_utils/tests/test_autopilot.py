"""PID autopilot (branch pid-autopilot): B&M gains match the aircraft file, loops track their setpoints, hand-over is
bumpless and the action -> setpoint mapping is as documented.  Run: python -m pytest rl_utils/tests/test_autopilot.py"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

import yaml

from rl_utils.envs.common.autopilot import GAINS_FILE, AutopilotParams, PIControl, wrap_pi
from rl_utils.envs.us1549_env import AP_COURSE_RANGE_DEG, AP_PITCH_RANGE_DEG, AP_ROLL_FF_RANGE_DEG, Env

ROOT = Path(__file__).resolve().parents[2]
XML = ROOT / "simulator" / "plane_type" / "A320_us1549" / "A320_us1549.xml"


def _coef(name: str) -> float:
    txt = XML.read_text()
    m = re.search(rf'<function name="aero/coefficient/{name}">.*?<value>\s*([-0-9.]+)\s*</value>', txt, re.S)
    assert m, name
    return float(m.group(1))


def test_design_derivatives_match_aircraft_file():
    p = AutopilotParams()
    for name in ("Clp", "Clda", "Cmq", "Cmadot", "Cmalpha", "CmDe"):
        assert getattr(p, name) == pytest.approx(_coef(name)), name


def test_pi_anti_windup_bounds_the_integrator_and_recovers_fast():
    """mavsim back-calculation: windup is bounded (equilibrium ki*e = u - u_sat), not 0.1/step for ever."""
    pi = PIControl(-1.0, 1.0)
    for _ in range(500):                                  # 5 s saturated; without anti-windup the integrator would be 50
        u = pi.update(10.0, kp=0.1, ki=1.0, ts=0.01)
    assert u == 1.0 and pi.integrator < 10.5
    for k in range(1, 300):                               # error reverses: the output leaves the limit within ~1 s
        if pi.update(-10.0, kp=0.1, ki=1.0, ts=0.01) < 1.0:
            break
    assert k * 0.01 < 1.0, k


def _fly(env, theta_deg, course_rel_deg, seconds, roll_ff_deg=0.0):
    a = np.array([theta_deg / AP_PITCH_RANGE_DEG, course_rel_deg / AP_COURSE_RANGE_DEG, 0.0,
                  roll_ff_deg / AP_ROLL_FF_RANGE_DEG], dtype=np.float32)
    rows = []
    for _ in range(int(seconds / env.control_dt)):
        _, _, te, tr, info = env.step(a)
        rows.append(info["state"])
        assert not (te or tr), info["outcome_info"]
    return rows


def test_bm_design_gains_have_bm_signs():
    env = Env("hudson", "nodelay", seed=0, eval_mode=True)
    env.reset()
    g = env.ap.bm_design_gains()
    assert g["a_phi1"] > 0 and g["a_phi2"] > 0 and g["roll_kp"] > 0
    assert g["a_theta3"] < 0 and g["pitch_kp"] < 0 and g["pitch_kd"] < 0      # TE-down elevator = nose down
    assert g["course_kp"] > 0 and g["course_ki"] > 0
    assert 0.0 < g["K_theta_DC"] < 1.0


def test_tuned_schedule_is_validated_and_has_consistent_signs():
    d = yaml.safe_load(GAINS_FILE.read_text())
    assert d["all_passed"] is True                     # tools/tune_autopilot.py validation (stability/damping)
    sched = d["gains"]["schedule"]
    assert len(sched) >= 3
    for r in sched:
        assert r["roll_kp"] > 0 and r["roll_kd"] >= 0
        assert r["pitch_kp"] < 0 and r["pitch_kd"] <= 0 and r["pitch_ki"] <= 0      # TE-down elevator = nose down
        assert r["course_kp"] > 0 and r["course_kd"] >= 0
    env = Env("hudson", "nodelay", seed=0, eval_mode=True)
    env.reset()
    g = env.ap.design_gains()                          # interpolated in qbar between the tuned points
    qs = sorted(r["qbar_psf"] for r in sched)
    assert qs[0] <= g["sched_qbar_psf"] <= qs[-1]
    assert min(r["pitch_kp"] for r in sched) <= g["pitch_kp"] <= max(r["pitch_kp"] for r in sched)


def test_pitch_and_course_setpoints_are_tracked():
    env = Env("hudson", "nodelay", seed=0, eval_mode=True)
    env.reset()
    rows = _fly(env, 2.0, 0.0, 20.0)
    th = np.array([r["pitch_deg"] for r in rows[-50:]])
    assert np.all(np.abs(th - 2.0) < 1.0), th                 # pitch hold within 1 deg after 15 s
    assert max(abs(r["nz_g"] - 1.0) for r in rows) < 1.0     # slew limit keeps the transient gentle
    # course: a 20 deg step off the (straight) first route leg is captured within ~10 s, coordinated, bank-limited
    env.reset()
    rows = _fly(env, 0.0, 20.0, 12.0)
    assert abs(rows[0]["ap_course_err_deg"]) > 15.0
    assert abs(rows[-1]["ap_course_err_deg"]) < 6.0, rows[-1]["ap_course_err_deg"]
    assert max(abs(r["sideslip_deg"]) for r in rows) < 3.0
    assert max(abs(r["roll_deg"]) for r in rows) <= AutopilotParams().course_bank_limit_deg + 3.0


def test_roll_feedforward_and_alpha_limiter():
    env = Env("hudson", "nodelay", seed=0, eval_mode=True)
    env.reset()
    rows = _fly(env, 15.0, 0.0, 25.0)                         # full nose-up: the alpha limiter must cap the setpoint
    assert any(r["ap_alpha_limited"] for r in rows)
    assert max(r["aoa_deg"] - r["alpha_max_deg"] for r in rows) < 1.0
    env.reset()
    a = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)       # roll ff +30 deg on top of the course loop
    _, _, _, _, info = env.step(a)
    s = info["state"]
    assert s["ap_phi_ff_deg"] == pytest.approx(AP_ROLL_FF_RANGE_DEG)
    assert s["ap_course_cmd_deg"] == pytest.approx(env.route.leg_heading_deg(), abs=1e-6)


@pytest.mark.parametrize("variant", ["hudson", "lga"])
def test_handover_after_replay_is_bumpless(variant):
    env = Env(variant, "delay35", seed=0, eval_mode=True)
    _, info = env.reset()
    s0 = info["state"]
    th0 = np.clip(s0["pitch_deg"] / AP_PITCH_RANGE_DEG, -1, 1)
    a = np.array([th0, 0.0, 0.0, 0.0], dtype=np.float32)
    _, _, _, _, info = env.step(a)
    s1 = info["state"]
    assert abs(s1["elevator_deg"] - s0["elevator_deg"]) < 3.0
    assert abs(s1["roll_deg"] - s0["roll_deg"]) < 3.0
    assert abs(s1["pitch_deg"] - s0["pitch_deg"]) < 1.0


def test_sidestick_mode_keeps_the_legacy_interface():
    env = Env("hudson", "nodelay", seed=0, control_mode="sidestick")
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.zeros(3, dtype=np.float32))    # 3-wide stick action still accepted
    assert info["state"]["ap_active"] == 0.0
    with pytest.raises(ValueError):
        Env("hudson", "nodelay", control_mode="nope")


def test_wrap():
    assert wrap_pi(np.radians(190)) == pytest.approx(np.radians(-170))
