"""Smoke tests for the us1549 environment.  Run: python -m pytest rl_utils/tests/test_us1549_env.py"""
from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from rl_utils.envs.us1549_env import (CORE_OBS, HISTORY_CHANNELS, HISTORY_LEN, N_TARGET_SLOTS, OUTCOMES,
                                      VARIANT_OUTCOMES, Env, obs_field_list)

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "rl_utils" / "envs" / "us1549_env_spec.yaml"
GT = ROOT / "scenario" / "us1549" / "ground_truth.parquet"
VARIANTS = ("hudson", "lga", "teb")
FAIRNESS = ("nodelay", "delay35")
COMBOS = list(itertools.product(VARIANTS, FAIRNESS))
ZERO = np.zeros(4, dtype=np.float32)   # autopilot: theta_c 0, course = route leg, no flap, no roll ff; sidestick: neutral

G, KT = 32.174, 1.68781
GLIDE_WINDOW_S = (60.0, 150.0)
GLIDE_TOLERANCE = 0.25          # sim energy-sink within +-25% of the FDR (documented in the spec)


def run_zero_episode(env: Env, max_steps: int = 6000):
    obs, info = env.reset(seed=0, options={"eval_mode": True})
    rows, term, trunc, n = [], False, False, 0
    while not (term or trunc) and n < max_steps:
        obs, r, term, trunc, info = env.step(ZERO)
        s = info["state"]
        rows.append((s["t_s"], s["alt_msl_ft"], s["airspeed_kcas"]))
        n += 1
    return np.array(rows), info, term, trunc


@pytest.mark.parametrize("variant,fairness", COMBOS)
def test_reset_and_step(variant, fairness):
    env = Env(variant, fairness, seed=1)
    obs, info = env.reset(seed=1)
    assert obs.shape == env.observation_space.shape == (101,)
    assert env.observation_space.contains(obs) and np.all(np.isfinite(obs))
    assert env.action_space.shape == (4,)
    assert {"state", "reward_inputs", "outcome"} <= set(info)
    t0 = info["state"]["t_s"]
    assert t0 == pytest.approx(35.0 if fairness == "delay35" else 0.0, abs=0.2)
    assert bool(info["reward_inputs"]["agent_in_control"])
    if fairness == "delay35":
        assert len(info["replay_trajectory"]) > 100
    for _ in range(20):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert r == 0.0 and np.all(np.isfinite(obs)) and env.observation_space.contains(obs)
        assert isinstance(info["state"], dict) and all(np.isscalar(v) or v is None for v in info["state"].values())
        if term or trunc:
            break
    assert info["state"]["t_s"] > t0


@pytest.mark.parametrize("variant,fairness", COMBOS)
def test_zero_input_terminates_with_valid_outcome(variant, fairness):
    env = Env(variant, fairness, seed=0)
    rows, info, term, trunc = run_zero_episode(env)
    assert term or trunc, "episode did not terminate"
    assert info["outcome"] in OUTCOMES
    assert info["outcome"] in VARIANT_OUTCOMES[variant]
    assert info["outcome_info"]["reason"]
    ri = info["reward_inputs"]
    assert ri["outcome"] == info["outcome"]
    for key in ("exit_speed_kt", "overrun_distance_m", "td_sink_rate_fpm", "td_pitch_deg", "limits"):
        assert key in ri
    assert "exit_speed_kt" in info and "overrun_distance_m" in info
    # no pilot input, engines out: this can never be a successful landing
    assert info["outcome"] != "success"
    assert rows[-1, 0] <= env.max_time_s + 1.0


def test_zero_input_glide_matches_fdr():
    """Engine-out zero-input glide: energy sink rate vs the FDR (spec: ground_truth_check)."""
    if not GT.exists():
        pytest.skip("ground_truth.parquet not available")

    def energy(alt_ft, cas_kt):
        v = np.asarray(cas_kt) * KT
        return np.asarray(alt_ft) + v * v / (2 * G)

    a, b = GLIDE_WINDOW_S
    df = pd.read_parquet(GT)
    d = df[(df.t_since_strike_s >= a) & (df.t_since_strike_s <= b)].dropna(subset=["pressure_alt_ft", "airspeed_ind_kt"])
    # pressure altitude -> geometric on the cold day: x0.92 (ISA-21)
    gt_rate = np.polyfit(d.t_since_strike_s, energy(d.pressure_alt_ft * 0.92, d.airspeed_ind_kt), 1)[0] * 60.0

    rows, info, *_ = run_zero_episode(Env("hudson", "nodelay", seed=0, control_mode="sidestick"))
    m = (rows[:, 0] >= a) & (rows[:, 0] <= b)
    assert m.sum() > 100, "episode ended before the comparison window"
    sim_rate = np.polyfit(rows[m, 0], energy(rows[m, 1], rows[m, 2]), 1)[0] * 60.0
    print(f"energy sink fpm: FDR {gt_rate:.0f}  sim {sim_rate:.0f}")
    assert gt_rate < 0 and sim_rate < 0
    assert abs(sim_rate / gt_rate - 1.0) <= GLIDE_TOLERANCE
    # plain geometric descent over the same window must be a sane glide (neither a climb nor a dive)
    sink = -np.polyfit(rows[m, 0], rows[m, 1], 1)[0] * 60.0
    assert 500.0 < sink < 2500.0


def test_initial_conditions_match_scenario():
    env = Env("hudson", "nodelay", seed=0, control_mode="sidestick")
    obs, info = env.reset(seed=0, options={"eval_mode": True})
    s = info["state"]
    ic = env.ic
    assert s["airspeed_kcas"] == pytest.approx(ic["airspeed_kcas"], abs=3.0)
    assert s["heading_true_deg"] % 360 == pytest.approx(ic["heading_deg_true"], abs=6.0)
    assert s["lat_deg"] == pytest.approx(ic["position"]["lat_deg"], abs=1e-3)
    # review B2: true altitude at which the sim atmosphere (QNH 30.25, ISA-21) shows the FDR pressure altitude;
    # must agree with the AAR's 2,818 ft (not the old pressure+QNH 3,058 ft that ignored the cold day)
    assert abs(s["alt_msl_ft"] - float(ic["altitude_ft_msl_reported_by_AAR"])) < 40.0
    assert env.sim["atmosphere/pressure-altitude"] == pytest.approx(env._fdr_pressure_alt_t0(), abs=2.0)
    assert s["apu_state"] == 0
    # both engines out (the reset-time thrust reading is a stale initialisation value; checked after one step)
    _, _, _, _, info = env.step(ZERO)
    assert info["state"]["thrust_lbf"] == pytest.approx(0.0, abs=50.0)
    # APU start is automated shortly after the strike
    for _ in range(int(70 / env.control_dt)):
        _, _, term, trunc, info = env.step(ZERO)
        if term or trunc:
            break
    assert info["state"]["apu_state"] >= 1


def test_seed_reproducible_and_noise_only_with_delay():
    a = Env("hudson", "delay35", seed=7)
    b = Env("hudson", "delay35", seed=7)
    oa, _ = a.reset(seed=7)
    ob, _ = b.reset(seed=7)
    assert np.allclose(oa, ob)
    # noisy observation differs from the true state, nodelay does not
    n = Env("hudson", "nodelay", seed=7)
    on, inf = n.reset(seed=7)
    i = n.obs_names.index("airspeed_kcas")
    assert on[i] == pytest.approx(inf["state"]["airspeed_kcas"], abs=1e-2)
    _, info = a.reset(seed=7)
    assert abs(oa[i] - info["state"]["airspeed_kcas"]) > 1e-3     # noise applied


def test_spec_matches_code():
    spec = yaml.safe_load(SPEC.read_text())
    assert spec["episode"] == "us1549"
    assert spec["timing"]["control_hz"] == 10.0
    assert spec["aircraft"]["jsbsim_model"] == "A320_us1549"
    assert (ROOT / spec["aircraft"]["model_file"]).exists()
    core = spec["observation_space"]["core"]
    assert [c["name"] for c in core] == [c[0] for c in CORE_OBS]
    for c, (name, unit, lo, hi) in zip(core, CORE_OBS):
        assert (c["low"], c["high"]) == (lo, hi), name
    obs = spec["observation_space"]
    assert obs["targets"]["slots"] == N_TARGET_SLOTS
    assert obs["history"]["seconds"] == HISTORY_LEN and tuple(obs["history"]["channels"]) == HISTORY_CHANNELS
    assert obs["shape"][0] == len(obs_field_list()) == 101
    assert spec["action_space"]["shape"] == [4]
    assert set(spec["variants"]) == set(VARIANTS)
    env = Env("hudson", "nodelay")
    assert env.action_space.shape == tuple(spec["action_space"]["shape"])
    assert env.observation_space.shape == tuple(obs["shape"])


def test_flap_glide_ratios_and_vfe():
    """Review B1: flaps must LOWER the glide ratio (FDR CONF 2 ~13.3 at 145 kt), and surfaces respect VFE."""
    KT, G = 1.68781, 32.174
    env = Env("hudson", "nodelay", seed=0, control_mode="sidestick")

    def ld(lever, tgt):
        env.reset(seed=0, options={"eval_mode": True, "ic_override": dict(alt_ft=12000, flap_lever=lever, cas_kt=tgt,
                                                                          vs_fpm=-1000, pitch_deg=0.0, wind_kt=0.0)})
        rows, prev, ie = [], None, 0.0
        for _ in range(700):
            st = env._state_dict(); err = st["airspeed_kcas"] - tgt; ie += err * 0.1
            dv = 0.0 if prev is None else (st["airspeed_kcas"] - prev) / 0.1; prev = st["airspeed_kcas"]
            a = np.array([np.clip(0.04 * err + 0.002 * ie + 0.15 * dv, -1, 1), np.clip(-0.05 * st["roll_deg"], -1, 1), 0.0], dtype=np.float32)
            _, _, te, tr, info = env.step(a); s = info["state"]
            rows.append((s["t_s"], s["alt_msl_ft"], s["airspeed_kcas"], s["airspeed_ktas"]))
            if te or tr:
                break
        r = np.array(rows); m = r[:, 0] > 40
        rate = np.polyfit(r[m, 0], r[m, 1] + (r[m, 2] * KT) ** 2 / (2 * G), 1)[0] * 60
        return np.mean(r[m, 3]) * KT * 60 / -rate

    clean, conf2, full = ld(0, 205), ld(2, 145), ld(4, 135)
    assert conf2 == pytest.approx(13.3, abs=1.0), conf2
    assert full < conf2 < clean, (clean, conf2, full)
    # VFE: FULL selected at ~219 kt must not extend the surfaces past what the speed allows
    env.reset(seed=0, options={"eval_mode": True})
    for _ in range(5):
        _, _, _, _, info = env.step(np.array([0.0, 0.0, 1.0], dtype=np.float32))
    s = info["state"]
    assert s["flap_lever"] >= 1 and s["flap_surface_lever"] <= 1 and s["airspeed_kcas"] > 200.0


def _scripted_landing(env, idx, cas, lever, flare_ft, g_flare, g_app, alt=800.0, wind=None):
    """Steep engine-out approach + flare (review round 2 probe q6_land). wind=None keeps the scenario (FDR) wind."""
    from rl_utils.envs.common.geo import wrap180
    t = env.target_slots[idx]
    tx, ty = t.threshold_xy
    h = math.radians(t.heading_deg)
    d = alt * 0.3048 / math.tan(math.radians(-g_app))
    lat, lon = env.frame.to_latlon(tx - d * math.sin(h), ty - d * math.cos(h))
    ov = dict(lat_deg=lat, lon_deg=lon, heading_deg=t.heading_deg, alt_ft=alt + env.ground_elev_ft, cas_kt=cas,
              flap_lever=lever, vs_fpm=-700, pitch_deg=1.0, gear_down=True)
    if wind is not None:
        ov["wind_kt"] = wind
    env.reset(seed=0, options={"eval_mode": True, "ic_override": ov})
    while True:
        st = env._state_dict()
        g = g_app if st["alt_agl_ft"] > flare_ft else g_flare
        sp = 0.25 * (g - st["flight_path_deg"]) - 0.05 * st["pitch_rate_dps"]
        _, latm = t.to_runway_frame(*env._xy())
        trk = t.heading_deg - np.clip(0.03 * latm, -10, 10)
        hdg = st["heading_true_deg"] + wrap180(trk - st["track_deg"])
        roll = np.clip(2.0 * wrap180(hdg - st["heading_true_deg"]), -15, 15)
        sr = 0.1 * (roll - st["roll_deg"])
        _, _, te, tr, info = env.step(np.clip(np.array([sp, sr, 0.0]), -1, 1).astype(np.float32))
        if te or tr:
            return info["outcome_info"]


def test_runway_landing_succeeds_in_crosswind():
    """Review round 2 R1: with the yaw damper active on the ground every rollout left the runway sideways in >~4 kt of
    crosswind. In the scenario (FDR) wind, scripted landings at TEB must be able to stop on the runway, and no gated
    touchdown may end by leaving the runway side."""
    for variant in ("teb",):       # TEB 19 (tailwind + crosswind) was the failing case in review round 3
        env = Env(variant, "nodelay", seed=0, control_mode="sidestick")
        for wind in (None, 19.0):          # scenario (FDR) wind 324/14, and the strongest training wind
            outcomes = []
            for idx in range(len(env.target_slots)):
                for lever in (3, 4):
                    oi = _scripted_landing(env, idx, 150, lever, 60, -1.5, {3: -5.0, 4: -6.0}[lever], wind=wind)
                    outcomes.append((oi["outcome"], oi.get("overrun_kind")))
            assert any(o == "success" for o, _ in outcomes), (variant, wind, outcomes)
            assert not any(k == "side" for _, k in outcomes), (variant, wind, outcomes)


def test_flare_law_engage_height_and_direction():
    """Branch pid-autoflare: engage ~lead_s before the surface (bounded 150-250 ft); sinking faster than the
    exponential profile commands more nose-up, never more than 3 deg nose-down from the entry attitude."""
    from rl_utils.envs.common.autopilot import FlareLaw, FlareParams
    f = FlareLaw(FlareParams())
    assert f.engage_height_ft(-5.0) == 150.0 and f.engage_height_ft(-60.0) == 250.0
    assert abs(f.engage_height_ft(-25.0) - 200.0) < 1e-9
    assert not f.should_engage(220.0, -25.0) and f.should_engage(195.0, -25.0)
    f.engage(195.0, -25.0, 2.0, 0.0)
    assert f.active and not f.should_engage(10.0, -25.0)
    assert abs((-195.0 / f.tau - f.p.td_sink_fps) - (-25.0)) < 1e-6   # continuous start: hdot_c(entry) = entry sink
    th_fast = f.theta_cmd_deg(60.0, -30.0, 0.0)
    f.ie = 0.0
    th_slow = f.theta_cmd_deg(60.0, -2.0, 0.0)
    assert th_fast > 2.0 > th_slow >= 2.0 - 3.0


def test_auto_flare_softens_touchdown_and_is_autopilot_only():
    import numpy as np
    from rl_utils.envs.us1549_env import Env

    def approach(s):
        vref = 205.0 if s["alt_agl_ft"] > 800.0 else 140.0
        th = s["pitch_deg"] + 0.15 * (s["airspeed_kcas"] - vref)
        fl = 1.0 if (s["alt_agl_ft"] < 800.0 and s["flap_lever"] < 2) else 0.0
        return np.array([np.clip(th / 15.0, -1, 1), 0.0, fl, 0.0], dtype=np.float32)

    sink = {}
    for auto in (False, True):
        e = Env("hudson", "delay35", seed=0, eval_mode=True, control_mode="autopilot", auto_flare=auto)
        e.reset(seed=1000, options={"eval_mode": True})
        while e.outcome is None:
            e.step(approach(e._state_dict()))
        sink[auto] = e.td["sink_rate_fpm"]
        assert e.flare.active == auto
        if auto:
            assert abs(e.td["roll_deg"]) <= 5.0 and e._state_dict()["flare_active"] == 1.0
        e.close()
    assert sink[True] < 800.0 < sink[False], sink
    assert Env("hudson", "nodelay", seed=0, eval_mode=True, control_mode="sidestick").auto_flare is False
