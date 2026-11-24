"""Trainer checks: curriculum rules, wrapper reward bookkeeping, and a tiny end-to-end run (~1 min)."""
import json
import shutil

import numpy as np

from orchestrator.paths import run_dir
from orchestrator.watchdog import Watchdog
from rl_utils import train as T


def test_check_criteria_uses_stats_and_ops():
    eps = [{"loc_free_rate": 1.0, "max_nz_g": g} for g in np.linspace(1.0, 3.0, 100)]
    ok, d = T.check_criteria([{"metric": "loc_free_rate", "op": ">=", "value": 0.95},
                              {"metric": "max_nz_g", "op": "<=", "value": 2.5, "stat": "p95"}], eps)
    assert not ok and d[0]["ok"] and not d[1]["ok"]          # p95 of 1..3 g is ~2.9
    assert T.check_criteria([], eps)[0] is False             # no rules never counts as "met"
    assert T.check_criteria([{"metric": "x", "op": ">=", "value": 0}], [{"x": None}])[0] is False


def test_wrapper_reward_matches_reference_spec_and_summarises():
    env = T.make_env("us1549", "hudson", "nodelay", "energy", seed=0, action_repeat=2)
    obs, _ = env.reset(seed=3)
    assert obs.shape == env.observation_space.shape and np.all(np.abs(obs) <= 1.0)
    total, done, info = 0.0, False, {}
    while not done:
        obs, r, te, tr, info = env.step(np.zeros(3, dtype=np.float32))
        total += r
        done = te or tr
    s = info["episode_summary"]
    assert te and not tr and s["outcome"] is not None
    assert abs(sum(s["terms"].values()) - total) < 1e-6      # per-term totals add up to the reward PPO saw
    assert abs(s["return"] - total) < 1e-6
    for k in ("loc_free_rate", "frac_time_aoa_below_prot", "frac_time_bank_le_45", "max_nz_g",
              "mean_energy_sink_fpm_t60_150", "target_area_contact_rate", "mean_score"):
        assert s[k] is not None, k
    env.close()


def test_watchdog_restarts_plateau_tracking_per_stage():
    w = Watchdog()
    for i in range(25):
        ev = w.check({"timesteps": i, "stage": "control", "ep_reward_mean": 5.0})
    assert any(e["kind"] == "plateau" for e in ev) or "plateau" in w.flagged
    ev = w.check({"timesteps": 26, "stage": "energy", "ep_reward_mean": -1.0})
    assert "plateau" not in w.flagged and w.best == -1.0
    assert w.check({"timesteps": 27, "stage": "energy"}) == []   # no finished episodes yet: nothing to judge


def test_end_to_end_tiny_run(monkeypatch):   # ~1 min
    rid = "_pytest-train"
    shutil.rmtree(run_dir(rid), ignore_errors=True)
    monkeypatch.setattr("sys.argv", ["train", "--episode", "us1549", "--variant", "teb", "--fairness", "delay35",
                                     "--run-id", rid, "--n-envs", "1", "--stage-max-steps", "1024"])
    T.main()
    d = run_dir(rid)
    assert json.loads((d / "status.json").read_text())["status"] == "done"
    s = json.loads((d / "eval_summary.json").read_text())
    assert s["episodes"] == 5 and sum(s["outcomes"].values()) == 5
    # reward v3 (train config: shared.stages [], cell_stages [waypoints]): one stage, no shared checkpoint
    assert [h["stage"] for h in s["stage_history"]] == ["waypoints"]
    assert s["shared_dir"] is None and not any(h["shared"] for h in s["stage_history"])
    assert len(list((d / "trajectories").glob("ep_*.parquet"))) == 5
    lines = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines()]
    assert {m["stage"] for m in lines} == {"waypoints"}
    for m in lines:   # v3: only the four reward kinds, plus the waypoint metrics in the window
        assert set(m["reward_terms"]) == {"uncontrolled_ending_penalty", "bank_limit", "overspeed", "load_factor",
                                          "waypoint_capture", "route_progress", "route_tracking", "terminal_score", "terminal_quality_bonus"}
        assert "wp_captured_frac" in m["window"] and "wp_passed_frac" in m["window"]
    # MLP PPO + obs-only VecNormalize + ent_coef/target_kl (train config 2026-11-23): per-update diagnostics and
    # feature probes logged, obs stats saved beside every checkpoint
    assert s["algo"] == "ppo"
    for m in lines:
        dg = m["ppo_diag"]
        assert dg["n_updates"] >= 1
        for k in ("approx_kl", "clip_fraction", "explained_variance", "entropy_loss", "approx_kl_max",
                  "pi_feature_rank", "vf_feature_rank", "pi_dormant_frac", "vf_dormant_frac"):
            assert k in dg, k
    for z in (d / "checkpoints").glob("*.zip"):
        assert z.with_suffix(".vecnormalize.pkl").exists(), z.name
    # best eval flight per stage (dashboard): parquet with per-tick reward terms + json meta
    for st in ("waypoints",):
        meta = json.loads((d / "trajectories" / "best" / f"{st}.json").read_text())
        assert meta["stage"] == st and meta["return"] is not None
        assert len(meta["route"]) >= 8 and len(meta["route"][0]) == 3     # v3 waypoint route for the dashboard map
        import pandas as pd
        df = pd.read_parquet(d / "trajectories" / "best" / f"{st}.parquet")
        assert "r_route_progress" in df.columns and "r_waypoint_capture" in df.columns and "t_s" in df.columns
    shutil.rmtree(d, ignore_errors=True)


def test_resolve_cell_stages():
    S = ("control", "energy", "navigation", "touchdown")
    assert T.resolve_cell_stages({"shared": {"stages": []}, "cell_stages": ["navigation", "touchdown"]}, S) == ["navigation", "touchdown"]
    assert T.resolve_cell_stages({"shared": {"stages": ["control", "energy"]}}, S) == ["navigation", "touchdown"]
    assert T.resolve_cell_stages({"shared": {"stages": []}}, S) == list(S)
    for bad in ({"shared": {"stages": ["control"]}, "cell_stages": ["control", "navigation"]},   # shared stage
                {"shared": {"stages": []}, "cell_stages": ["touchdown", "navigation"]},         # out of order
                {"shared": {"stages": []}, "cell_stages": ["landing"]},                         # unknown
                {"shared": {"stages": list(S)}}):                                               # nothing left
        try:
            T.resolve_cell_stages(bad, S)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_end_to_end_tiny_run_four_stage(monkeypatch):   # ~1 min: the four-stage (shared control + energy) path still works
    orig = T.Trainer.__init__

    def init(self, args):
        orig(self, args)
        self.cfg["shared"]["stages"] = ["control", "energy"]
        self.cfg["cell_stages"] = ["navigation", "touchdown"]

    monkeypatch.setattr(T.Trainer, "__init__", init)
    rid = "_pytest-train-4stage"
    shutil.rmtree(run_dir(rid), ignore_errors=True)
    monkeypatch.setattr("sys.argv", ["train", "--episode", "us1549", "--variant", "lga", "--fairness", "nodelay",
                                     "--run-id", rid, "--n-envs", "1", "--stage-max-steps", "1024"])
    T.main()
    d = run_dir(rid)
    assert json.loads((d / "status.json").read_text())["status"] == "done"
    s = json.loads((d / "eval_summary.json").read_text())
    assert [h["stage"] for h in s["stage_history"]] == ["control", "energy", "navigation", "touchdown"]
    assert [h["shared"] for h in s["stage_history"]] == [True, True, False, False]
    assert s["shared_dir"] is not None and s["cell_stages"] == ["navigation", "touchdown"]
    shutil.rmtree(d, ignore_errors=True)


def test_watchdog_navigation_stall_alerts_are_info_once():
    wd = Watchdog()
    base = {"stage": "navigation", "ep_reward_mean": 1.0, "reward_terms": {"survival": 1.0, "progress_goal": -0.1}}
    m = dict(base, timesteps=4_000_000, stage_steps=3_500_000,
             window={"controlled_contact_rate": 0.86, "controlled_arrival_rate": 0.0, "flight_time_s": 100.0})
    ev = wd.check(m)
    kinds = {e["kind"]: e["type"] for e in ev}
    assert kinds.get("nav_not_navigating") == "info" and kinds.get("nav_early_landing") == "info"
    assert not any(e["type"] == "anomaly" for e in ev)
    assert not [e for e in wd.check(dict(m, timesteps=4_100_000)) if e["kind"].startswith("nav_")]   # once per run
    early = Watchdog().check(dict(base, timesteps=600_000, stage_steps=500_000,
                                  window={"controlled_contact_rate": 0.9, "controlled_arrival_rate": 0.0, "flight_time_s": 90.0}))
    assert not [e for e in early if e["kind"].startswith("nav_")]                                   # too early to judge


def test_end_to_end_tiny_run_recurrent_ppo(monkeypatch):   # ~1 min: algo "recurrent_ppo" without obs normalisation
    orig = T.Trainer.__init__

    def init(self, args):
        orig(self, args)
        self.cfg["ppo"]["algo"] = "recurrent_ppo"
        self.cfg["ppo"]["normalize_obs"] = False

    monkeypatch.setattr(T.Trainer, "__init__", init)
    rid = "_pytest-train-rppo"
    shutil.rmtree(run_dir(rid), ignore_errors=True)
    monkeypatch.setattr("sys.argv", ["train", "--episode", "us1549", "--variant", "hudson", "--fairness", "nodelay",
                                     "--run-id", rid, "--n-envs", "1", "--stage-max-steps", "1024"])
    T.main()
    d = run_dir(rid)
    s = json.loads((d / "eval_summary.json").read_text())
    assert s["algo"] == "recurrent_ppo"
    lines = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines()]
    assert all("pi_feature_rank" in m["ppo_diag"] and "approx_kl" in m["ppo_diag"] for m in lines)
    assert not list((d / "checkpoints").glob("*.vecnormalize.pkl"))
    shutil.rmtree(d, ignore_errors=True)


def test_policy_health_probes():
    import numpy as np
    from rl_utils.policy_health import dormant_fraction, effective_rank
    rng = np.random.default_rng(0)
    assert effective_rank(rng.normal(size=(500, 8)) @ rng.normal(size=(8, 64))) <= 8      # rank-8 features
    assert effective_rank(rng.normal(size=(500, 64))) > 40
    h = rng.normal(size=(200, 10)); h[:, :3] = 0.0
    assert abs(dormant_fraction([h]) - 0.3) < 1e-9


def test_new_model_uses_anti_collapse_settings():
    import types
    t = T.Trainer.__new__(T.Trainer)
    import yaml
    from orchestrator.paths import ROOT
    t.cfg = yaml.safe_load((ROOT / "rl_utils" / "configs" / "us1549_train.yaml").read_text(encoding="utf-8"))
    t.args = types.SimpleNamespace(seed=0, n_envs=1)
    t.repeat = int(t.cfg["control"]["action_repeat"])
    t.ep = "us1549"
    venv = t.vec_env("hudson", "nodelay", "navigation")
    try:
        m = t._new_model(venv)
        p = t.cfg["ppo"]
        assert m.ent_coef == p["ent_coef"] and m.target_kl == p["target_kl"] and m.n_epochs == p["n_epochs"]
        from stable_baselines3.common.vec_env import VecNormalize
        assert isinstance(venv, VecNormalize) and venv.norm_obs and not venv.norm_reward
    finally:
        venv.close()


def test_waypoint_route_advances_on_pass_and_progress_is_path_independent():
    from rl_utils.envs.common.route import Route, dubins_path, dubins_route
    pts = [(0.0, 1000.0, 2000.0), (0.0, 2000.0, 1500.0), (0.0, 3000.0, 1000.0), (0.0, 4000.0, 0.0)]
    r = Route(pts, capture_lateral_m=400, capture_alt_ft=300, pass_max_m=1500, start_xy=(0.0, 0.0))
    r.reset_progress(0.0, 0.0, 2500.0)
    assert r.idx == 0 and r.capturable == 3 and abs(r.remaining_m(0.0, 0.0, 2000.0) - 4000.0) < 1e-6
    assert r.update(100.0, 1001.0, 2100.0) == (1, 1)          # crossed inside tolerance: captured
    assert r.update(1000.0, 2001.0, 1500.0) == (1, 0)         # crossed 1 km to the side: NOT captured, still moves on
    assert r.idx == 2 and r.passed == 2 and r.captured == 1
    assert r.update(1000.0, 2500.0, 1000.0) == (0, 0)         # a missed waypoint is never revisited
    # abeam 3 km away (review B M2 / A #1): the route re-syncs past waypoint 2 without a capture, but the touchdown
    # point is never completed and the 3 km offset stays in the remaining distance (no free progress)
    assert r.update(3000.0, 3001.0, 1000.0) == (1, 0) and r.idx == 3
    assert r.remaining_m(3000.0, 3001.0, 1000.0) > 3000.0
    assert r.update(0.0, 4100.0, 0.0) == (0, 0) and r.idx == 3   # the touchdown point is never passed by crossing
    # shortcut: crossing a later waypoint's line re-syncs the route (skipped ones count as passed, not captured)
    r.reset_progress(-500.0, 0.0, 2500.0)
    assert r.update(-100.0, 2050.0, 1500.0) == (2, 1) and r.idx == 2
    # a start beyond the first waypoint skips it (delay35 takeover)
    r.reset_progress(0.0, 1500.0, 1800.0)
    assert r.idx == 1 and r.skipped == 1 and r.capturable == 2
    p = dubins_path(0.0, 0.0, 0.0, -5000.0, -3000.0, 135.0, 1600.0)
    assert abs(p[-1][0] + 5000.0) < 1.0 and abs(p[-1][1] + 3000.0) < 1.0
    # review A #2: the height profile is linear to 0 ft AT the touchdown point, never 0 ft before it
    far = dubins_route(0.0, 0.0, 0.0, 1000.0, (0.0, 15000.0), (0.0, 18000.0), 0.0, 1600.0, 1000.0, 16.0)
    assert far[-1][2] == 0.0 and all(h > 0.0 for _, _, h in far[:-1])
    # review A #1: 2 km off the route, flying on: remaining distance falls (no pull back to the missed waypoint) and
    # the route re-syncs to the leg abeam
    r = Route(pts, capture_lateral_m=400, capture_alt_ft=300, pass_max_m=1500, start_xy=(0.0, 0.0))
    r.reset_progress(2000.0, 0.0, 2000.0)
    rem = [r.remaining_m(2000.0, y, 2000.0) for y in (0.0, 1500.0, 2500.0)]
    assert rem[0] > rem[1] > rem[2]
    r.update(2000.0, 2500.0, 1500.0)
    assert r.idx == 2 and r.captured == 0


def test_env_builds_waypoint_route_for_every_cell():
    from rl_utils.envs.us1549_env import Env
    for v in ("hudson", "lga", "teb"):
        e = Env(v, "nodelay", seed=0, eval_mode=True)
        o, info = e.reset()
        ri = info["reward_inputs"]
        assert o.shape == e.observation_space.shape
        assert ri["wp_count"] >= 8 and ri["wp_index"] == 0 and ri["route_remaining_m"] > 5000.0
        assert abs(e.route.pts[-1][2]) < 1e-6                 # the route ends on the surface
        e.close()


def test_route_progress_only_inside_the_leg_cylinder():
    """v3.2 (human, 2026-11-24): progress pays only inside the 400 m x 300 ft cylinder around the current leg, graded by
    1 - miss, for NEW forward distance (high-water mark), capped at the distance flown (no pay for skipped route)."""
    from rl_utils.envs.common.route import Route
    pts = [(0.0, 1000.0, 2000.0), (0.0, 2000.0, 2000.0), (0.0, 3000.0, 2000.0), (0.0, 4000.0, 0.0)]

    def fly(path):
        r = Route(pts, capture_lateral_m=400, capture_alt_ft=300, pass_max_m=1500, start_xy=path[0][:2])
        r.reset_progress(*path[0])
        r.update_track(*path[0])
        for p in path[1:]:
            r.update(*p)
            r.update_track(*p)
        return r

    ys = np.linspace(0.0, 3000.0, 61)
    on = fly([(0.0, y, 2000.0) for y in ys])                       # dead on the track and its height
    assert abs(on.track_credit_m - 3000.0) < 1.0 and on.last_miss < 1e-9
    half = fly([(0.0, 0.0, 2000.0)] + [(200.0, y, 2000.0) for y in ys[1:]])   # 200 m to the side: miss 0.5 -> half
    assert abs(half.track_credit_m - 1500.0) < 30.0 and abs(abs(half.last_xtk_m) - 200.0) < 1e-6
    off = fly([(0.0, 0.0, 2000.0)] + [(600.0, y, 2000.0) for y in ys[1:]])   # outside the cylinder: nothing
    assert off.track_credit_m < 10.0
    low = fly([(0.0, 0.0, 2000.0)] + [(0.0, y, 1600.0) for y in ys[1:]])   # 400 ft below the leg: outside vertically
    assert low.track_credit_m < 1e-6 and low.last_dh_ft < -399.0
    # back and forth on the track pays each metre once
    shuttle = [(0.0, y, 2000.0) for y in np.linspace(0, 900, 19)] + [(0.0, y, 2000.0) for y in np.linspace(900, 100, 17)] \
        + [(0.0, y, 2000.0) for y in np.linspace(100, 900, 17)]
    assert abs(fly(shuttle).track_credit_m - 900.0) < 1.0
    # distance flown outside the cylinder is forfeited even after coming back
    detour = [(0.0, y, 2000.0) for y in np.linspace(0, 500, 11)] + [(800.0, y, 2000.0) for y in np.linspace(550, 1500, 20)] \
        + [(0.0, y, 2000.0) for y in np.linspace(1550, 3000, 30)]
    d = fly(detour)
    assert abs(d.track_credit_m - 2000.0) < 1.0           # 500 + 50 (the step back in) + 1450; the 950 m off track pays 0
    # one step that crosses a far waypoint's line (re-sync past skipped waypoints) pays at most the distance flown
    jump = fly([(0.0, 0.0, 2000.0), (0.0, 900.0, 2000.0), (0.0, 2100.0, 2000.0)])
    assert jump.idx == 2 and jump.track_credit_m <= 2100.0 + 1e-6


def test_observation_shows_three_waypoints_ahead():
    from rl_utils.envs.us1549_env import Env
    e = Env("lga", "nodelay", seed=0, eval_mode=True)
    o, info = e.reset()
    names = e.obs_names
    for k in ("wp", "wp_next", "wp_next2"):
        assert f"{k}_distance_km" in names and f"{k}_bearing_rel_deg" in names and f"{k}_height_err_ft" in names
    v = dict(zip(names, o))
    assert 0.0 < v["wp_distance_km"] < v["wp_next_distance_km"] < v["wp_next2_distance_km"]
    ri = info["reward_inputs"]
    assert ri["route_credit_m"] == 0.0 and ri["route_track_len_m"] > 5000.0 and ri["wp_miss_norm"] < 1.0
    for _ in range(50):
        o, r, term, trunc, info = e.step(np.zeros(3, dtype=np.float32))
    assert info["reward_inputs"]["route_credit_m"] >= 0.0
    e.close()


def test_flyable_waypoint_heights():
    """v3.2 (human, 2026-11-24): waypoint heights are capped at what the sim's best glide can reach; a flyable nominal
    path is unchanged; where even the best glide ends below 300 ft the waypoint keeps its (unreachable) nominal height,
    so it never pays for a low pass short of the target."""
    from rl_utils.envs.common.route import FLYABLE_FLOOR_FT, flyable_heights
    short = [(0.0, 1000.0 * i, 0.0) for i in range(1, 9)]                       # 8 km straight, from 2,500 ft at 205 kt
    pts, info = flyable_heights((0.0, 0.0), 2500.0, 205.0, short, runway=True)
    assert info["unreachable"] == 0 and pts[-1][2] == 0.0
    assert all(abs(h - n) < 1e-6 for (_, _, h), n in zip(pts, info["nominal_ft"]))   # flyable: nominal kept
    far = [(0.0, 1000.0 * i, 0.0) for i in range(1, 31)]                        # 30 km: best glide reaches ~0 ft at 14 km
    pts, info = flyable_heights((0.0, 0.0), 2500.0, 205.0, far, runway=True)
    h, av, nom = [p[2] for p in pts], info["avail_ft"], info["nominal_ft"]
    assert info["unreachable"] > 0
    for k in range(len(pts) - 1):
        assert h[k] <= nom[k] + 1e-6
        if av[k] >= FLYABLE_FLOOR_FT:
            assert abs(h[k] - min(av[k], nom[k])) < 1e-6                         # capped at the best glide
        else:
            assert abs(h[k] - nom[k]) < 1e-6                                     # out of reach: never lowered toward 0
    # a 35 deg turn glides worse than straight flight (measured table)
    from rl_utils.envs.common.route import leg_glide_ratios
    arc = np.array([(1600.0 * (1 - np.cos(a)), 1600.0 * np.sin(a)) for a in np.linspace(0, np.pi, 11)])
    assert leg_glide_ratios(arc)[3] < 14.5 < leg_glide_ratios(np.array([(0.0, 0.0), (0.0, 1000.0), (0.0, 2000.0)]))[0]
