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
    # two-phase curriculum (train config: shared.stages [], cell_stages [navigation, touchdown]): no shared checkpoint
    assert [h["stage"] for h in s["stage_history"]] == ["navigation", "touchdown"]
    assert s["shared_dir"] is None and not any(h["shared"] for h in s["stage_history"])
    assert len(list((d / "trajectories").glob("ep_*.parquet"))) == 5
    lines = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines()]
    assert {m["stage"] for m in lines} == {"navigation", "touchdown"}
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
    for st in ("navigation", "touchdown"):
        meta = json.loads((d / "trajectories" / "best" / f"{st}.json").read_text())
        assert meta["stage"] == st and meta["return"] is not None
        import pandas as pd
        df = pd.read_parquet(d / "trajectories" / "best" / f"{st}.parquet")
        assert "r_progress_goal" in df.columns and "t_s" in df.columns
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
        self.cfg.pop("cell_stages", None)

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
