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
    assert s["ap_course_cmd_deg"] == pytest.approx(env.route.course_ref_deg(*env._xy()), abs=2.0)   # moved 0.1 s


@pytest.mark.parametrize("variant", ["hudson", "teb"])
def test_handover_after_replay_is_bumpless(variant):
    """Review B9: hold the take-over pitch for 3 s; the elevator must not jump (well under the 3 deg/step servo rate
    limit) and pitch must stay near the take-over value the whole time, not just after one step."""
    env = Env(variant, "delay35", seed=0, eval_mode=True)
    _, info = env.reset()
    s0 = info["state"]
    a = np.array([np.clip(s0["pitch_deg"] / AP_PITCH_RANGE_DEG, -1, 1), 0.0, 0.0, 0.0], dtype=np.float32)
    _, _, _, _, info = env.step(a)
    assert abs(info["state"]["elevator_deg"] - s0["elevator_deg"]) < 1.0
    for _ in range(29):
        _, _, _, _, info = env.step(a)
        assert abs(info["state"]["pitch_deg"] - s0["pitch_deg"]) < 1.5, info["state"]["t_s"]


@pytest.mark.parametrize("variant", ["hudson", "lga", "teb"])
def test_no_course_bias_after_handover(variant):
    """Review A1/B1: the take-over bank (-28.5 deg after the delay35 replay) must not stay in the course integrator as a
    permanent bank bias (it left a 2.8 deg steady course error on teb with course ki = 0). The integrator must stay 0
    the whole flight; on teb (route straight by 40 s) the course error must then settle near 0. (hudson/lga are still
    turning at 40 s: a P-only course loop lags a turning reference -- that is what the roll feed-forward is for.)"""
    env = Env(variant, "delay35", seed=0, eval_mode=True)
    _, info = env.reset()
    assert abs(info["state"]["roll_deg"]) > 10.0                        # the scenario really hands over in a bank
    assert env.ap.course_from_roll.integrator == 0.0
    a = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    errs = []
    for _ in range(400):                                                 # 40 s, follow the route
        _, _, te, tr, info = env.step(a)
        errs.append(info["state"]["ap_course_err_deg"])
        assert env.ap.course_from_roll.integrator == 0.0
        if te or tr:
            break
    assert len(errs) > 300
    if variant == "teb":
        assert abs(np.mean(errs[-50:])) < 1.0, np.mean(errs[-50:])


@pytest.mark.parametrize("variant,fairness", [("lga", "nodelay"), ("teb", "nodelay"), ("lga", "delay35"), ("teb", "delay35")])
def test_course_reference_is_continuous_and_starts_near_the_track(variant, fairness):
    """Review A2: the course reference (action 0) was the tangent AT the next waypoint: ~50 deg off the track at
    take-over and jumping up to 36 deg every waypoint. Now it is the route direction at the aircraft's position."""
    env = Env(variant, fairness, seed=0, eval_mode=True)
    o, info = env.reset()
    i = env.obs_names.index("ap_course_ref_err_deg")
    assert abs(o[i]) < 25.0, o[i]
    a = np.zeros(4, dtype=np.float32)
    prev, jumps, n_wp = None, [], 0
    for _ in range(600):
        _, _, te, tr, info = env.step(a)
        x, y = info["state"]["x_east_m"], info["state"]["y_north_m"]
        ref = env.route.course_ref_deg(x, y)
        if prev is not None:
            jumps.append(abs((ref - prev + 180.0) % 360.0 - 180.0))
        prev, n_wp = ref, info["reward_inputs"]["wp_passed_total"]
        if te or tr:
            break
    assert n_wp >= 3                                                      # crossed several waypoints
    assert max(jumps) < 3.0, max(jumps)                                   # per 0.1 s step


def test_reaction_delay_starts_with_hold_not_zero_pitch():
    """Review A4: the delay FIFO used to start with raw zeros = theta_c 0 deg for the first 0.3 s after take-over."""
    env = Env("hudson", "delay35", seed=0, eval_mode=True)
    _, info = env.reset()
    th0 = info["state"]["pitch_deg"]
    assert abs(th0) > 0.5                                                 # distinguishable from 0
    env.step(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))          # agent asks for +15 deg; arrives after 0.3 s
    assert env.ap_cmd[0] == pytest.approx(th0, abs=1e-3)


def test_large_setpoint_steps_stay_in_the_envelope():
    """Tuning/validation use small steps; the agent can command 90 deg course and +-15 deg pitch changes."""
    env = Env("hudson", "nodelay", seed=0, eval_mode=True)
    env.reset()
    rows = _fly(env, 10.0, 90.0, 25.0)
    assert max(r["nz_g"] for r in rows) < 2.0
    assert max(abs(r["sideslip_deg"]) for r in rows) < 5.0
    assert max(abs(r["roll_deg"]) for r in rows) <= AutopilotParams().bank_limit_deg + 3.0
    assert max(r["aoa_deg"] - r["alpha_max_deg"] for r in rows) < 1.0
    env.reset()
    rows = _fly(env, -15.0, 0.0, 15.0)
    assert max(abs(r["nz_g"] - 1.0) for r in rows) < 1.0


def test_tuner_validation_passes_and_rejects_broken_gains():
    """Review B2/B10: run the tuner's validation on the committed schedule (must pass, exit 0) and on broken schedules
    (zero gains, wrong-sign roll) which used to PASS because a flat/wrong-way response has no bounce or overshoot."""
    import importlib.util
    spec_ = importlib.util.spec_from_file_location("tune_autopilot", ROOT / "tools" / "tune_autopilot.py")
    tune = importlib.util.module_from_spec(spec_)
    import sys
    sys.modules["tune_autopilot"] = tune                                  # dataclasses need the module registered
    spec_.loader.exec_module(tune)
    sched = yaml.safe_load(GAINS_FILE.read_text())["gains"]["schedule"]
    bench = tune.Bench()
    conds = tune.TUNE_CONDITIONS[1:2]
    rows = tune.validate(bench, sched, tune.CASCADE, conds, lambda m: None)
    assert all(r["ok"] for r in rows), [(r["loop"], r["cond"]) for r in rows if not r["ok"]]
    zero = [dict(r, **{k: 0.0 for k in r if k.endswith(("_kp", "_ki", "_kd"))}) for r in sched]
    assert not any(r["ok"] for r in tune.validate(bench, zero, ["roll", "course"], conds, lambda m: None))
    wrong = [dict(r, roll_kp=-abs(r["roll_kp"]) * 0.1, roll_kd=0.0) for r in sched]
    assert not tune.validate(bench, wrong, ["roll"], conds, lambda m: None)[0]["ok"]


def test_sidestick_mode_keeps_the_legacy_interface():
    env = Env("hudson", "nodelay", seed=0, control_mode="sidestick")
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.zeros(3, dtype=np.float32))    # 3-wide stick action still accepted
    assert info["state"]["ap_active"] == 0.0
    with pytest.raises(ValueError):
        Env("hudson", "nodelay", control_mode="nope")


def test_wrap():
    assert wrap_pi(np.radians(190)) == pytest.approx(np.radians(-170))
