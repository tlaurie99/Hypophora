"""SB3 PPO / RecurrentPPO (sb3-contrib, LSTM) curriculum trainer, launched by the orchestrator as a subprocess (one process per run / cell).

    python -m rl_utils.train --episode us1549 --variant lga --fairness delay35 --seed 0 --run-id <id> [--n-envs 4]
    python -m rl_utils.train ... --stage-max-steps 50000      # timing / smoke run: every stage capped, nothing shared

What it does
  1. Shared stages (reward spec `stage_sharing`, e.g. control + energy) are trained ONCE per (episode, seed, code+spec hash)
     in the shared env (train config `shared`), saved under runs/_shared/<episode>-s<seed>-<hash>/. The first run to need
     them takes a lock file and trains them; other runs wait for model_final.zip and reuse it.
  2. The per-cell stages (navigation, touchdown) fine-tune that checkpoint in this run's variant x fairness cell.
     With `shared.stages: []` (two-phase curriculum, train config `cell_stages`) there is no shared checkpoint:
     each cell trains its stages from a freshly initialised policy.
  Algorithm: train config `ppo.algo` = "ppo" (MlpPolicy) or "recurrent_ppo" (sb3-contrib MlpLstmPolicy, settings under
  `ppo.recurrent`). The recurrent policy's LSTM state is carried through evaluation episodes and reset at each start.
  Observation normalisation: `ppo.normalize_obs: true` wraps the training envs in VecNormalize(norm_obs=True,
  norm_reward=False) -- rewards are NOT normalised (the reward spec's invariants are on raw returns). Running stats are
  frozen-applied to eval episodes and saved next to every checkpoint as <name>.vecnormalize.pkl.
  PPO update diagnostics (approx_kl, clip_fraction, explained_variance, entropy_loss, value_loss, std) from every
  gradient update are aggregated per eval chunk into metrics.jsonl `ppo_diag` (dashboard Training tab checklist),
  with the representation probes of rl_utils/policy_health.py (actor/critic feature rank, dormant and saturated
  unit fractions) measured on the last rollout of the chunk.
  Each stage advances on the reward spec's `advance_when` rules over the last N training episodes (plus the eval-seed
  confirmation for the shared stages), on a plateau (stages 3-4), or when its step limit is reached. Every stage change
  and its reason is recorded in stage_history.json.

Contract (orchestrator/nodes/training.py, orchestrator/watchdog.py, orchestrator/nodes/story.py), in runs/<run_id>/:
  status.json         {"status": "running"|"done"|"failed", "error": str}
  metrics.jsonl       one line per eval: {"timesteps", "stage", "ep_reward_mean", "success_rate", "entropy",
                      "reward_terms": {term: mean per-episode total}, "outcomes": {...}, "window": {...}, "eval": {...}}
                      `entropy` is NORMALISED to 0..1 (policy log-std between 0.02 and its initial value), so the
                      Watchdog's 0.05 floor means "action noise has collapsed to ~0.02". Raw nats: `entropy_nats`.
  trajectories/       ep_<seed>.parquet: final-policy eval episodes (info["state"] per 10 Hz step, replay steps
                      included with phase="replay"); trajectories/<stage>/ep_<seed>.parquet at the end of each stage
  checkpoints/        model_<timesteps>.zip, stage_<stage>.zip (+ .vecnormalize.pkl obs stats when normalize_obs)
  stage_history.json  per stage: steps, end reason, final window metrics, eval results
  eval_summary.json   {"episodes", "outcomes", "best_score", "mean_score", "per_seed", "train_window", "stage_history", ...}
"""
from __future__ import annotations

import os as _os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")      # review B11: before numpy loads; SubprocVecEnv workers inherit it

import argparse
import collections
import ctypes
import functools
import hashlib
import importlib
import json
import math
import operator
import os
import time
import traceback
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml

from orchestrator.paths import ROOT, run_dir

MIN_DEFINED_FRAC = 0.95   # same as the reward spec reference check_rules
OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt}
LOG_STD_FLOOR = math.log(0.02)


# ----------------------------------------------------------------------------------------------------------------------
# environment wrapper: reward spec, curriculum stage, action repeat, observation scaling, episode metrics
# ----------------------------------------------------------------------------------------------------------------------
class EpisodeStats:
    """Per-episode summary. Stage-rule metrics come from the reward spec's reference implementation
    (rl_utils/rewards/<episode>_reward.py::EpisodeMetrics) so the trainer and the spec can never disagree; the
    trainer adds return, per-term totals, outcome, results-matrix score and touchdown sink rate."""

    def __init__(self, reward_mod, rs, ri0: dict):
        self.rs = rs
        self.m = reward_mod.EpisodeMetrics(rs)
        self.m.reset(ri0)
        self.ret = 0.0
        self.terms: dict[str, float] = collections.defaultdict(float)

    def update(self, ri: dict, parts: dict, r: float, metrics: bool = True) -> None:   # AFTER rs.step(ri)
        self.ret += r
        for k, v in parts.items():
            self.terms[k] += v
        if metrics:       # review R9: a NaN state must not poison the window means / p95 for 100 episodes
            self.m.update(ri)

    def finish(self, ri: dict, score: float) -> dict:
        out = self.m.finish(ri)
        out.update({
            "return": self.ret,
            "terms": dict(self.terms),
            "outcome": ri.get("outcome"),
            "reason": ri.get("outcome_reason"),
            "landing_runway": ri.get("td_runway"),
            "mean_score": float(score),
            "mean_td_sink_rate_fpm": ri.get("td_sink_rate_fpm"),
        })
        return out


FINE_CHANNELS = (                      # (raw obs name, low, high) mapped to [-1, 1] and clipped (review B6)
    ("altitude_agl_ft", 0.0, 300.0),
    ("vertical_speed_fpm", -2000.0, 500.0),
    ("goal_distance_km", 0.0, 5.0),        # 2026-11-22: close-in copies of the cell's GOAL (same goal as the reward)
    ("goal_cross_track_m", -300.0, 300.0),
    ("wp_distance_km", 0.0, 3.0),          # v3 waypoint route: close-in copies (current waypoint)
    ("wp_height_err_ft", -500.0, 500.0),
    ("wp_cross_track_m", -400.0, 400.0),
)


def _flat(d: dict) -> dict:
    return {k: (json.dumps(v) if isinstance(v, (list, tuple, dict)) else v) for k, v in d.items()}


class CurriculumEnv(gym.Wrapper):
    """Applies the reward spec for the current stage, holds each action for `action_repeat` env steps, scales the
    observation to [-1, 1] from the env's declared bounds, and returns a slim info: only `episode_summary`, on the
    final step. With set_record(True) it keeps the full per-step state in `self.trace` (eval trajectories)."""

    def __init__(self, env, reward_mod, spec: dict, variant: str, stage: str, action_repeat: int):
        super().__init__(env)
        self.reward_mod, self.reward_spec, self.variant = reward_mod, spec, variant
        self.action_repeat = int(action_repeat)
        lo = env.observation_space.low.astype(np.float64)
        hi = env.observation_space.high.astype(np.float64)
        self._mid, self._half = (hi + lo) / 2, np.maximum((hi - lo) / 2, 1e-6)
        # review B6: the declared bounds are wide (cross-track +-20 km, AGL -500..6000 ft), so the values that matter
        # in the flare and line-up map to ~0.001-0.015 units. Append clipped close-in copies (same raw channels).
        names = list(getattr(env.unwrapped, "obs_names", []))
        self._fine = [(names.index(n), lo_, hi_) for n, lo_, hi_ in FINE_CHANNELS if n in names]
        n_obs = lo.shape[0] + len(self._fine)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(n_obs,), dtype=np.float32)
        self.record = False
        self.trace: list[dict] = []
        self.set_stage(stage)

    def set_stage(self, stage: str) -> bool:
        self.stage = stage
        self.rs = self.reward_mod.RewardSpec(self.variant, stage, spec=self.reward_spec)
        return True

    def set_record(self, flag: bool) -> bool:
        self.record = bool(flag)
        return True

    def _obs(self, o):
        o = np.nan_to_num(np.asarray(o, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)   # review B12
        base = np.clip((o - self._mid) / self._half, -1.0, 1.0)
        fine = [np.clip(2.0 * (o[i] - lo_) / (hi_ - lo_) - 1.0, -1.0, 1.0) for i, lo_, hi_ in self._fine]
        return np.concatenate([base, np.asarray(fine, dtype=np.float64)]).astype(np.float32)

    def _trace(self, info: dict, phase: str, action=None, r=None, parts=None) -> None:
        row = _flat(info["state"])
        row["phase"] = phase
        if action is not None:
            row.update(action_pitch=float(action[0]), action_roll=float(action[1]), action_flap=float(action[2]))
            if len(action) > 3:     # pid-autopilot: [pitch, course, flap, roll ff]; action_roll = the course setpoint
                row.update(action_course=float(action[1]), action_roll_ff=float(action[3]))
        if r is not None:
            row["reward"] = r
            row.update({f"r_{k}": v for k, v in parts.items()})
        self.trace.append(row)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.rs.reset(info["reward_inputs"])
        self.acc = EpisodeStats(self.reward_mod, self.rs, info["reward_inputs"])
        self.trace = []
        if self.record:
            for s in info.get("replay_trajectory") or []:
                self.trace.append({**_flat(s), "phase": "replay"})
            self._trace(info, "start")
        # Slim infos: the full state dicts (and the 350-step replay record) would be pickled across the SubprocVecEnv
        # pipe on every step/reset; that alone cut delay35 throughput ~3.6x. Recording reads them above, in-process.
        return self._obs(obs), {}

    def step(self, action):
        total, term, trunc = 0.0, False, False
        for _ in range(self.action_repeat):
            obs, _, term, trunc, info = self.env.step(action)
            ri = info["reward_inputs"]
            r, parts = self.rs.step(ri)
            finite_state = all(math.isfinite(v) for v in ri.values() if isinstance(v, float))
            if not math.isfinite(r):          # review B12/N1: drop only the non-finite terms (keep e.g. the crash penalty)
                parts = {k: (v if math.isfinite(v) else 0.0) for k, v in parts.items()}
                r = float(sum(parts.values()))
            total += r
            self.acc.update(ri, parts, r, metrics=finite_state)
            if self.record:
                self._trace(info, "agent", action, r, parts)
            if term or trunc:
                break
        out = {}
        if ri["outcome"] is not None:
            # The env's time-limit ending is a real outcome (crash/timeout) with a terminal reward: not a truncation.
            term, trunc = True, False
            out["episode_summary"] = self.acc.finish(ri, self.rs.reported_score(ri))
        return self._obs(obs), total, term, trunc, out


def make_env(episode: str, variant: str, fairness: str, stage: str, seed: int | None, action_repeat: int,
             eval_mode: bool = False, **env_kwargs):
    from stable_baselines3.common.monitor import Monitor
    env_mod = importlib.import_module(f"rl_utils.envs.{episode}_env")
    reward_mod = importlib.import_module(f"rl_utils.rewards.{episode}_reward")
    env = env_mod.Env(variant, fairness, seed=seed, eval_mode=eval_mode, **env_kwargs)
    return Monitor(CurriculumEnv(env, reward_mod, reward_mod.load_spec(), variant, stage, action_repeat))


# ----------------------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------------------
def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))   # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return bool(ok) and code.value == 259                                # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _code_hash(episode: str) -> str:
    """Shared checkpoints are only reused when the reward spec, env code and trainer config are unchanged."""
    # review A4/B5: everything that changes the shared stages' behaviour: reward spec AND its reference code, env code
    # and spec, trainer + config, scenario/variants (initial state, limits, human factors), FDR (start altitude,
    # replay) and the aircraft model.
    files = [ROOT / "rl_utils" / "rewards" / f"{episode}_reward.yaml", ROOT / "rl_utils" / "rewards" / f"{episode}_reward.py",
             ROOT / "rl_utils" / "envs" / f"{episode}_env.py", ROOT / "rl_utils" / "envs" / f"{episode}_env_spec.yaml",
             ROOT / "rl_utils" / "configs" / f"{episode}_train.yaml", Path(__file__),
             ROOT / "scenario" / episode / "scenario.yaml", ROOT / "scenario" / episode / "ground_truth.parquet"]
    files += sorted((ROOT / "scenario" / episode / "variants").glob("*.yaml"))
    files += sorted((ROOT / "rl_utils" / "envs" / "common").glob("*.py"))
    files += sorted((ROOT / "rl_utils" / "envs" / "common").glob("*.yaml"))   # review B3: autopilot_gains.yaml = the plant
    files += sorted((ROOT / "simulator" / "plane_type").rglob("*.xml")) + sorted((ROOT / "simulator" / "plane_type").glob("*.py"))
    files = [f for f in files if f.exists()]
    h = hashlib.sha256()
    for f in files:
        h.update(f.read_bytes())
    return h.hexdigest()[:10]


def _stat(vals: list, stat: str | None):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return float(np.percentile(vals, 95)) if stat == "p95" else float(np.mean(vals))


NON_METRIC_KEYS = {"return", "terms", "outcome", "reason", "landing_runway"}
P95_METRICS = {"max_nz_g", "max_cas_kt"}


def window_metrics(eps: list[dict]) -> dict:
    """Window stat of every per-episode metric: mean, or p95 for the max_* metrics (keys `<name>_p95`)."""
    keys = sorted({k for e in eps for k in e} - NON_METRIC_KEYS)
    out = {}
    for k in keys:
        if k in P95_METRICS:
            out[f"{k}_p95"] = _stat([e.get(k) for e in eps], "p95")
        else:
            out[k] = _stat([e.get(k) for e in eps], None)
    out["ep_reward_mean"] = _stat([e["return"] for e in eps], None)
    out["episodes"] = len(eps)
    return out


def check_criteria(rules: list[dict], eps: list[dict]) -> tuple[bool, list[dict]]:
    detail = []
    for r in rules:
        raw = [e.get(r["metric"]) for e in eps]
        defined = sum(x is not None for x in raw) / len(raw) if raw else 0.0
        v = _stat(raw, r.get("stat"))
        # review A6: undefined values must not silently drop out of the window (e.g. 70 % flapped episodes with no
        # clean-glide time passing the band rule on the 30 % that have one)
        ok = v is not None and defined >= MIN_DEFINED_FRAC and OPS[r["op"]](v, r["value"])
        detail.append({"metric": r["metric"], "stat": r.get("stat", "mean"), "value": v, "op": r["op"],
                       "target": r["value"], "defined_frac": defined, "ok": ok})
    return bool(rules) and all(d["ok"] for d in detail), detail


def policy_entropy(model, log_std_init: float) -> tuple[float, float, float]:
    ls = model.policy.log_std.detach().cpu().numpy().astype(np.float64)
    nats = float(np.sum(0.5 * np.log(2 * np.pi * np.e) + ls))
    norm = float(np.mean(np.clip((ls - LOG_STD_FLOOR) / (log_std_init - LOG_STD_FLOOR), 0.0, None)))
    return norm, nats, float(np.mean(np.exp(ls)))


def confirm_eval(stage_spec: dict, ev: list[dict]) -> tuple[bool, list]:
    """Every eval seed must satisfy every rule in advance_when.confirm_eval.all_seeds (no rules = confirmed)."""
    ce = (stage_spec.get("advance_when") or {}).get("confirm_eval")
    rules = ce.get("all_seeds") if isinstance(ce, dict) else None
    if not rules:
        return True, []
    detail = [{"seed": e.get("seed"), "rules": check_criteria(rules, [e])[1]} for e in ev]
    return all(all(r["ok"] for r in d["rules"]) for d in detail), detail


PLATEAU_STAGES = ("navigation", "touchdown", "waypoints")   # review A8/B7: dense metric (window return), after a minimum share of the cap


class StageCallback:
    """Collects finished training episodes (episode_summary) into the rolling window."""

    def __new__(cls, window):
        from stable_baselines3.common.callbacks import BaseCallback

        class _CB(BaseCallback):
            def __init__(self):
                super().__init__()
                self.window = window
                self.n_episodes = 0

            def _on_step(self) -> bool:
                for info in self.locals["infos"]:
                    s = info.get("episode_summary")
                    if s is not None:
                        self.window.append(s)
                        self.n_episodes += 1
                return True

        return _CB()


DIAG_KEYS = ("approx_kl", "clip_fraction", "explained_variance", "entropy_loss", "value_loss", "policy_gradient_loss",
             "loss", "std", "clip_range", "learning_rate")


def attach_diag_logger(model) -> list:
    """Route SB3's logger into a list of per-update dicts {key: value} (train/* keys only). The list lives on the
    logger object (SB3 never saves the logger into checkpoints), so calling it again for the same model reuses it."""
    from stable_baselines3.common.logger import KVWriter, Logger
    if getattr(model, "_custom_logger", False) and hasattr(model.logger, "_diag_rows"):
        return model.logger._diag_rows
    rows: list[dict] = []

    class _Capture(KVWriter):
        def write(self, key_values, key_excluded, step=0):
            row = {k.split("/", 1)[1]: float(v) for k, v in key_values.items()
                   if k.startswith("train/") and k.split("/", 1)[1] in DIAG_KEYS
                   and isinstance(v, (int, float, np.floating)) and math.isfinite(float(v))}
            if row:
                row["timesteps"] = int(step)
                rows.append(row)

        def close(self):
            pass

    lg = Logger(folder=None, output_formats=[_Capture()])
    lg._diag_rows = rows
    model.set_logger(lg)
    return rows


def ProbeCallback(probe):
    """Capture actor/critic hidden activations during rollout collection only (the checkpoint's own weights, the
    on-policy states), not inside the PPO minibatch updates."""
    from stable_baselines3.common.callbacks import BaseCallback

    class _CB(BaseCallback):
        def _on_rollout_start(self) -> None:
            probe.capturing = True

        def _on_rollout_end(self) -> None:
            probe.capturing = False

        def _on_step(self) -> bool:
            return True

    return _CB()


def summarise_diag(rows: list[dict]) -> dict:
    """One eval chunk's gradient updates: mean of every key, plus the max approx_kl / clip_fraction and the min
    explained_variance (a spike or dip inside the chunk must not average away)."""
    if not rows:
        return {}
    out = {"n_updates": len(rows)}
    for k in DIAG_KEYS:
        v = [r[k] for r in rows if k in r]
        if v:
            out[k] = float(np.mean(v))
    for k, fn in (("approx_kl", max), ("clip_fraction", max), ("explained_variance", min)):
        v = [r[k] for r in rows if k in r]
        if v:
            out[f"{k}_{fn.__name__}"] = float(fn(v))
    return out


def route_record(env) -> dict | None:
    """v3 waypoint route of the env's last episode for the dashboard: [[lat, lon, height ft AGL], ...] + captured idx."""
    r = getattr(env, "route", None)
    if r is None:
        return None
    pts = [[*env.frame.to_latlon(float(x), float(y)), float(h)] for x, y, h in r.pts]
    return {"route": pts, "route_captured": sorted(int(i) for i in getattr(r, "captured_idx", [])),
            "route_skipped": int(r.skipped), "wp_passed": int(r.passed), "wp_captured": int(r.captured)}


def save_model(model, venv, path: Path) -> None:
    """Checkpoint + (if the training envs normalise observations) the VecNormalize stats beside it."""
    from stable_baselines3.common.vec_env import VecNormalize
    model.save(path)
    if isinstance(venv, VecNormalize):
        venv.save(str(Path(path).with_suffix(".vecnormalize.pkl")))


ALGOS = ("ppo", "recurrent_ppo")


def algo_name(cfg: dict) -> str:
    name = str((cfg.get("ppo") or {}).get("algo", "ppo"))
    if name not in ALGOS:
        raise ValueError(f"ppo.algo {name!r}: must be one of {ALGOS}")
    return name


def algo_class(cfg: dict):
    if algo_name(cfg) == "recurrent_ppo":
        from sb3_contrib import RecurrentPPO
        return RecurrentPPO
    from stable_baselines3 import PPO
    return PPO


def resolve_cell_stages(cfg: dict, stages: tuple) -> list[str]:
    """Stages each cell trains itself: train config `cell_stages`, else every stage not in `shared.stages`.
    Must be non-empty, known, not shared, and in curriculum order."""
    shared = list((cfg.get("shared") or {}).get("stages") or [])
    cell = list(cfg.get("cell_stages") or [s for s in stages if s not in shared])
    bad = [s for s in cell if s not in stages or s in shared]
    if bad or not cell or cell != sorted(cell, key=stages.index):
        raise ValueError(f"cell_stages {cell}: must be non-empty, in curriculum order, with no unknown or "
                         f"shared stages (offending: {bad})")
    return cell


# ----------------------------------------------------------------------------------------------------------------------
# trainer
# ----------------------------------------------------------------------------------------------------------------------
class Trainer:
    def __init__(self, args):
        self.args = args
        self.ep = args.episode
        self.cfg = yaml.safe_load((ROOT / "rl_utils" / "configs" / f"{self.ep}_train.yaml").read_text(encoding="utf-8"))
        self.reward_mod = importlib.import_module(f"rl_utils.rewards.{self.ep}_reward")
        self.spec = self.reward_mod.load_spec()
        scen = yaml.safe_load((ROOT / "scenario" / self.ep / "scenario.yaml").read_text(encoding="utf-8"))
        seeds = (scen.get("training_matrix") or {}).get("seeds") or {}
        self.eval_seeds = [int(s) for s in (seeds.get("eval") if isinstance(seeds, dict) else None) or [1000]]
        self.repeat = int(self.cfg["control"]["action_repeat"])
        P = {k: v.get("value") for k, v in (self.spec.get("parameters") or {}).items() if isinstance(v, dict)}
        for key, mine in (("gamma_decision", float(self.cfg["ppo"]["gamma"])), ("action_repeat", self.repeat)):
            if key in P and abs(float(P[key]) - mine) > 1e-9:
                raise ValueError(f"reward spec parameter {key}={P[key]} differs from the trainer config ({mine}); the "
                                 "spec's time-neutral terminals and potential discount are only correct when they match")
        self.run_dir = run_dir(args.run_id)
        self.history: list[dict] = []
        self._eval_envs: dict = {}
        self.t_start = time.time()
        self.best_eval: dict | None = None
        self._probes: dict = {}                       # id(model) -> FeatureProbe (rl_utils/policy_health.py)
        self._best_traj_ret: dict[str, float] = {}   # stage -> best eval return so far (dashboard best-flight chart)

        import torch
        torch.set_num_threads(int(self.cfg["ppo"].get("torch_threads", 2)))

    # -- envs -----------------------------------------------------------------------------------------------------
    def vec_env(self, variant: str, fairness: str, stage: str):
        from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
        n = int(self.args.n_envs)
        fns = [functools.partial(make_env, self.ep, variant, fairness, stage, self.args.seed * 1000 + i, self.repeat)
               for i in range(n)]
        venv = SubprocVecEnv(fns, start_method="spawn") if n > 1 else DummyVecEnv(fns)
        if self.cfg["ppo"].get("normalize_obs"):
            from stable_baselines3.common.vec_env import VecNormalize
            # observations only: the reward spec's invariants (I3/I8/I11, uncontrolled penalty) are on raw returns
            venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=float(self.cfg["ppo"].get("clip_obs", 10.0)),
                                gamma=float(self.cfg["ppo"]["gamma"]))
        return venv

    def _norm_obs(self, obs):
        """Eval: apply the training envs' running obs stats (frozen; never updated by eval episodes)."""
        vn = getattr(self, "_obs_norm", None)
        return vn.normalize_obs(obs) if vn is not None else obs

    def eval_env(self, variant: str, fairness: str, stage: str):
        key = (variant, fairness)
        if key not in self._eval_envs:
            self._eval_envs[key] = make_env(self.ep, variant, fairness, stage, None, self.repeat, eval_mode=True)
        env = self._eval_envs[key]
        env.get_wrapper_attr("set_stage")(stage)
        return env

    def evaluate(self, model, variant: str, fairness: str, stage: str, record_dir: Path | None = None,
                 keep_traces: bool = False) -> list[dict]:
        """keep_traces: each result also carries `_trace` (the per-tick rows incl. r_<term>); the caller pops it."""
        import pandas as pd
        env = self.eval_env(variant, fairness, stage)
        env.get_wrapper_attr("set_record")(record_dir is not None or keep_traces)
        out = []
        hf = getattr(env.unwrapped, "hf", None)
        seeds = self.eval_seeds if (hf is not None and hf.obs_noise) else self.eval_seeds[:1]
        for s in seeds:
            obs, info = env.reset(seed=s, options={"eval_mode": True})
            done, state, start = False, None, np.ones((1,), dtype=bool)
            while not done:
                # recurrent policies need their hidden state and the episode-start flag; MLP PPO ignores both
                a, state = model.predict(self._norm_obs(obs), state=state, episode_start=start, deterministic=True)
                start = np.zeros((1,), dtype=bool)
                obs, _, te, tr, info = env.step(a)
                done = te or tr
            summ = info["episode_summary"]
            out.append({"seed": s, **{k: v for k, v in summ.items() if k != "terms"}})
            if keep_traces:
                out[-1]["_trace"] = list(env.get_wrapper_attr("trace"))
                out[-1]["_route"] = route_record(env.unwrapped)
            if record_dir is not None:
                record_dir.mkdir(parents=True, exist_ok=True)
                rr = route_record(env.unwrapped)
                if rr:
                    (record_dir / f"ep_{s}.route.json").write_text(json.dumps(rr), encoding="utf-8")
                pd.DataFrame(env.get_wrapper_attr("trace")).to_parquet(record_dir / f"ep_{s}.parquet", index=False)
        env.get_wrapper_attr("set_record")(False)
        return out

    def _save_best_trajectory(self, ev: list[dict], traces: list, stage: str, timesteps: int, stage_steps: int,
                              out_dirs: list[Path], routes: list | None = None) -> None:
        """Dashboard (2026-11-22): keep the highest-return eval flight of each stage, with its per-tick reward terms
        (r_<term> columns), in trajectories/best/<stage>.parquet + <stage>.json. Rewritten only when the return improves."""
        import pandas as pd
        cand = [(e.get("return"), i) for i, e in enumerate(ev) if traces[i] and e.get("return") is not None
                and math.isfinite(float(e["return"]))]
        if not cand:
            return
        ret, i = max(cand)
        best_ret = self._best_traj_ret.get(stage, -math.inf)
        if ret <= best_ret:
            return
        self._best_traj_ret[stage] = ret
        e = ev[i]
        meta = {"stage": stage, "timesteps": timesteps, "stage_steps": stage_steps, "return": float(ret), "seed": e.get("seed"),
                "outcome": e.get("outcome"), "reason": e.get("reason"), "length_s": e.get("length_s"),
                "previous_best_return": None if not math.isfinite(best_ret) else float(best_ret), "updated": time.time()}
        if routes and routes[i]:
            meta.update(routes[i])              # v3: waypoint route of this flight (dashboard map)
        # review v2.3 B3: atomic (temp + os.replace) and never fatal -- a locked file must not end a 10 h run
        for d in out_dirs:
            try:
                bd = d / "trajectories" / "best"
                bd.mkdir(parents=True, exist_ok=True)
                tmp = bd / f".{stage}.parquet.tmp"
                pd.DataFrame(traces[i]).to_parquet(tmp, index=False)
                os.replace(tmp, bd / f"{stage}.parquet")
                tmp = bd / f".{stage}.json.tmp"
                tmp.write_text(json.dumps(meta, indent=1), encoding="utf-8")
                os.replace(tmp, bd / f"{stage}.json")
            except Exception as exc:   # noqa: BLE001
                print(f"[best-trajectory] could not write {stage} to {d}: {exc!r}", flush=True)

    # -- one curriculum stage -------------------------------------------------------------------------------------
    def train_stage(self, model, venv, stage: str, variant: str, fairness: str, out_dirs: list[Path],
                    max_steps: float) -> dict:
        cfg_s = self.cfg["stages"][stage]
        st_spec = self.spec["stages"][stage]
        final = bool(st_spec.get("advance_when", {}).get("final_stage"))
        rules = st_spec.get("advance_when", {}).get("all", [])
        if self.args.stage_max_steps:
            max_steps = min(max_steps, self.args.stage_max_steps)
        min_steps = min(cfg_s.get("min_steps", 0), max_steps)

        from stable_baselines3.common.vec_env import VecNormalize
        self._obs_norm = venv if isinstance(venv, VecNormalize) else None
        diag_rows = attach_diag_logger(model)
        from rl_utils.policy_health import FeatureProbe
        from stable_baselines3.common.callbacks import CallbackList
        probe = self._probes.get(id(model))
        if probe is None:
            probe = self._probes[id(model)] = FeatureProbe(model)
        venv.env_method("set_stage", stage)
        model._last_obs = venv.reset()
        model._last_episode_starts = np.ones((venv.num_envs,), dtype=bool)   # recurrent: zeroes the LSTM state on the next step
        window = collections.deque(maxlen=int(self.cfg["eval"]["window_episodes"]))
        cb = StageCallback(window)
        cbs = CallbackList([cb, ProbeCallback(probe)])
        start, t0 = model.num_timesteps, time.time()
        best, since, reason, crit = -math.inf, 0, None, []
        log_std_init = float(self.cfg["ppo"]["log_std_init"])
        every = int(self.cfg["eval"]["every_steps"])
        next_ckpt = model.num_timesteps + int(self.cfg["checkpoint_every_steps"])

        while reason is None:
            chunk = int(min(every, max(max_steps - (model.num_timesteps - start), 1)))
            t_chunk = time.time()
            n_diag = len(diag_rows)
            model.learn(total_timesteps=chunk, reset_num_timesteps=False, callback=cbs, progress_bar=False)
            model.logger.dump(model.num_timesteps)      # flush the last update's train/* values into diag_rows
            diag = summarise_diag(diag_rows[n_diag:])
            diag.update(probe.summary())                 # feature rank, dormant / saturated units (last rollout)
            probe.clear()
            del diag_rows[:-1]                             # keep memory flat over a 25M-step run
            fps = (model.num_timesteps - start) / max(time.time() - t0, 1e-6)
            chunk_fps = chunk / max(time.time() - t_chunk, 1e-6)
            steps = model.num_timesteps - start
            eps = list(window)
            ev = self.evaluate(model, variant, fairness, stage, keep_traces=True)
            traces = [e.pop("_trace", None) for e in ev]
            routes = [e.pop("_route", None) for e in ev]
            self._save_best_trajectory(ev, traces, stage, int(model.num_timesteps), int(steps), out_dirs, routes)
            ok, crit = check_criteria(rules, eps)
            conf_ok, conf = confirm_eval(st_spec, ev)
            win = window_metrics(eps)
            ent, nats, std = policy_entropy(model, log_std_init)
            outcomes = collections.Counter(e["outcome"] for e in eps)
            terms = collections.defaultdict(float)
            for e in eps:
                for k, v in e["terms"].items():
                    terms[k] += v / max(len(eps), 1)
            ev_scores = [e["mean_score"] for e in ev]
            line = {
                "timesteps": int(model.num_timesteps), "stage": stage, "variant": variant, "fairness": fairness,
                "stage_steps": int(steps), "ep_reward_mean": win["ep_reward_mean"] if eps else None,
                "success_rate": win.get("success_rate") or 0.0, "entropy": ent, "entropy_nats": nats, "action_std": std,
                "reward_terms": dict(terms), "outcomes": dict(outcomes), "window": win, "criteria": crit,
                "confirm_eval": {"ok": conf_ok, "per_seed": conf}, "ppo_diag": diag,
                "eval": {"outcomes": dict(collections.Counter(e["outcome"] for e in ev)),
                         "mean_score": float(np.mean(ev_scores)), "per_seed": ev},
                "fps": fps, "chunk_fps": chunk_fps, "episodes_total": cb.n_episodes, "wall_s": time.time() - self.t_start,
                # v3.2: potential shaping is policy-invariant (cannot be farmed); the Watchdog's dominance rule skips it
                "dominance_exempt": ["survival", *getattr(self.reward_mod, "potential_terms", lambda s, st: [])(self.spec, stage)],
            }
            if line["ep_reward_mean"] is None:
                line.pop("ep_reward_mean")     # no finished episode yet: don't feed the Watchdog a fake value
            for d in out_dirs:
                with open(d / "metrics.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(line) + "\n")
            print(f"[{stage}] t={model.num_timesteps} stage_steps={steps} fps={fps:.0f} eps={len(eps)} "
                  f"R={win['ep_reward_mean']} succ={win.get('success_rate')} eval={[e['outcome'] for e in ev]} "
                  f"crit={[(c['metric'], c['value'], c['ok']) for c in crit]}", flush=True)

            if final and (self.best_eval is None or line["eval"]["mean_score"] > self.best_eval["mean_score"]):
                self.best_eval = {"timesteps": int(model.num_timesteps), "mean_score": line["eval"]["mean_score"],
                                  "outcomes": line["eval"]["outcomes"]}
                for d in out_dirs:
                    save_model(model, venv, d / "checkpoints" / "best_model.zip")
            if model.num_timesteps >= next_ckpt:
                for d in out_dirs:
                    save_model(model, venv, d / "checkpoints" / f"model_{model.num_timesteps}.zip")
                next_ckpt += int(self.cfg["checkpoint_every_steps"])

            enough = len(eps) >= window.maxlen
            if not final and steps >= min_steps and enough and ok and conf_ok:
                reason = "criteria_met"
            elif final and steps >= min_steps and enough and (win.get("success_rate") or 0.0) >= self.cfg["stages"][stage].get(
                    "stop_success_rate", 0.80):
                reason = "success_target"
            if (reason is None and stage in PLATEAU_STAGES and self.cfg["plateau"].get("stop_enabled", True) and enough
                    and win.get("ep_reward_mean") is not None):
                v = win["ep_reward_mean"]
                delta = max(float(self.cfg["plateau"]["min_delta"]), 0.02 * abs(best)) if math.isfinite(best) else 0.0
                if not math.isfinite(best) or v > best + delta:
                    best, since = v, 0
                else:
                    since += 1
                    min_share = float(self.cfg["plateau"].get("min_frac_of_stage_cap", 0.5))
                    if (since >= int(self.cfg["plateau"]["evals"]) and steps >= min_steps
                            and (not math.isfinite(max_steps) or steps >= min_share * max_steps)):
                        reason = "plateau"
            if reason is None and steps >= max_steps:
                reason = "step_limit"

        rec = {"stage": stage, "variant": variant, "fairness": fairness, "steps": int(model.num_timesteps - start),
               "end_timesteps": int(model.num_timesteps), "wall_s": time.time() - t0, "fps": fps, "reason": reason,
               "criteria_met": bool(ok and conf_ok), "criteria": crit, "confirm_eval_ok": bool(conf_ok), "window": window_metrics(list(window)),
               "eval_end": None}
        for d in out_dirs:
            save_model(model, venv, d / "checkpoints" / f"stage_{stage}.zip")
        rec["eval_end"] = self.evaluate(model, variant, fairness, stage, record_dir=out_dirs[0] / "trajectories" / stage)
        for d in out_dirs[1:]:   # same deterministic episodes: copy the parquet files
            dst = d / "trajectories" / stage
            dst.mkdir(parents=True, exist_ok=True)
            for p in (out_dirs[0] / "trajectories" / stage).glob("*.parquet"):
                dst.joinpath(p.name).write_bytes(p.read_bytes())
        print(f"[{stage}] END reason={reason} steps={rec['steps']} wall={rec['wall_s']:.0f}s", flush=True)
        return rec

    # -- shared stages --------------------------------------------------------------------------------------------
    def shared_model_path(self) -> tuple[Path, Path]:
        """Return (model_final.zip, shared dir), training the shared stages here if no other run has / is."""
        sh = self.cfg["shared"]
        if self.args.stage_max_steps:      # timing/smoke run: never publish a partially trained shared model
            d = self.run_dir / "_shared_partial"
        else:
            d = ROOT / "runs" / "_shared" / f"{self.ep}-s{self.args.seed}-{_code_hash(self.ep)}"
        final = d / "model_final.zip"
        (d / "checkpoints").mkdir(parents=True, exist_ok=True)
        lock = d / "lock"
        announced = False
        failed = d / "FAILED.json"
        while not final.exists():
            if failed.exists():   # review A5: one failure is enough; don't retrain the same shared stages in every run
                raise RuntimeError(f"shared stages already failed for this code hash: {failed} "
                                   f"({failed.read_text(encoding='utf-8')[:300]}). Fix the cause, or delete the file to retry.")
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:
                    owner = json.loads(lock.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    # review B9: a trainer killed between creating and writing the lock leaves it empty forever
                    try:
                        if time.time() - lock.stat().st_mtime > 60:
                            print("unreadable shared-stage lock older than 60 s; taking over", flush=True)
                            lock.unlink(missing_ok=True)
                    except OSError:
                        pass
                    time.sleep(2)
                    continue
                if not _pid_alive(owner.get("pid", 0)):
                    print(f"stale shared-stage lock from {owner}; taking over", flush=True)
                    lock.unlink(missing_ok=True)
                    continue
                if not announced:
                    print(f"waiting for run {owner.get('run_id')} to finish the shared stages ({d})", flush=True)
                    announced = True
                time.sleep(30)
                waited = getattr(self, "_waited_s", 0) + 30
                self._waited_s = waited
                if waited % 300 == 0:   # review R11: heartbeat, so dashboard/watcher don't read the wait as a dead run
                    print(f"still waiting for the shared stages ({waited // 60} min)", flush=True)
                continue
            with os.fdopen(fd, "w") as f:
                f.write(json.dumps({"pid": os.getpid(), "run_id": self.args.run_id}))
            try:
                if not final.exists():
                    self._train_shared(d, sh)
            finally:
                lock.unlink(missing_ok=True)
        return final, d

    def algo_class(self):
        return algo_class(self.cfg)

    def _new_model(self, venv):
        """A freshly initialised PPO / RecurrentPPO policy (action std = exp(log_std_init))."""
        p = self.cfg["ppo"]
        cls = self.algo_class()
        pk = dict(net_arch=list(p["net_arch"]), log_std_init=p["log_std_init"])
        policy = "MlpPolicy"
        if algo_name(self.cfg) == "recurrent_ppo":
            r = p.get("recurrent") or {}
            policy = "MlpLstmPolicy"
            pk.update(lstm_hidden_size=int(r.get("lstm_hidden_size", 128)), n_lstm_layers=int(r.get("n_lstm_layers", 1)),
                      shared_lstm=bool(r.get("shared_lstm", False)),
                      enable_critic_lstm=bool(r.get("enable_critic_lstm", True)))
        return cls(policy, venv, gamma=p["gamma"], gae_lambda=p["gae_lambda"], learning_rate=p["learning_rate"],
                   n_steps=p["n_steps"], batch_size=p["batch_size"], n_epochs=p["n_epochs"], clip_range=p["clip_range"],
                   ent_coef=p["ent_coef"], max_grad_norm=p["max_grad_norm"], seed=self.args.seed, device="cpu",
                   target_kl=p.get("target_kl"), policy_kwargs=pk, verbose=0)

    def _train_shared(self, d: Path, sh: dict) -> None:
        stages = list(sh["stages"])
        venv = self.vec_env(sh["variant"], sh["fairness"], stages[0])
        model = self._new_model(venv)
        recs = []
        for st in stages:
            rec = self.train_stage(model, venv, st, sh["variant"], sh["fairness"], [d, self.run_dir],
                                   self.cfg["stages"][st]["max_steps"])
            recs.append(rec)
            if not rec["criteria_met"] and not self.args.stage_max_steps:
                (d / "stage_history.json").write_text(json.dumps(recs, indent=2), encoding="utf-8")
                (d / "FAILED.json").write_text(json.dumps({"stage": st, "reason": rec["reason"], "run_id": self.args.run_id,
                                                           "criteria": rec["criteria"]}, indent=2), encoding="utf-8")
                raise RuntimeError(
                    f"shared stage '{st}' ended by {rec['reason']} without meeting its advance criteria; the shared "
                    "checkpoint is NOT published (a degenerate policy would be fine-tuned in all 6 cells). "
                    "See stage_history.json and the criteria in metrics.jsonl.")
            self.history.append({**rec, "shared": True})
        (d / "stage_history.json").write_text(json.dumps(recs, indent=2), encoding="utf-8")
        tmp = d / "model_final.tmp.zip"
        save_model(model, venv, tmp)
        venv.close()
        if tmp.with_suffix(".vecnormalize.pkl").exists():
            os.replace(tmp.with_suffix(".vecnormalize.pkl"), d / "model_final.vecnormalize.pkl")
        os.replace(tmp, d / "model_final.zip")

    # -- full run -------------------------------------------------------------------------------------------------
    def run(self) -> None:
        a = self.args
        budget = self.cfg.get("cell_budget_steps")
        if budget is None and not a.stage_max_steps:
            raise ValueError(f"cell_budget_steps is not set in rl_utils/configs/{self.ep}_train.yaml "
                             "(human decision after the timing run); use --stage-max-steps for a timing run")
        budget = float(budget) if budget is not None else math.inf
        (self.run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        cell_stages = resolve_cell_stages(self.cfg, self.reward_mod.STAGES)
        shared_dir = None
        if self.cfg["shared"]["stages"]:
            model_path, shared_dir = self.shared_model_path()
            if not self.history:   # reused: record where the shared stages came from
                sh_hist = shared_dir / "stage_history.json"
                self.history += [{**h, "shared": True, "reused_from": str(shared_dir.relative_to(ROOT))}
                                 for h in (json.loads(sh_hist.read_text(encoding="utf-8")) if sh_hist.exists() else [])]
        venv = self.vec_env(a.variant, a.fairness, cell_stages[0])
        if shared_dir is None:
            # two-phase curriculum (2026-11-23): no shared control/energy stages; each cell starts from a fresh policy
            # at full action noise, so exploration is not already collapsed (std ~0.2) when navigation begins.
            model = self._new_model(venv)
        else:
            from stable_baselines3.common.vec_env import VecNormalize
            stats = model_path.with_suffix(".vecnormalize.pkl")
            if isinstance(venv, VecNormalize):
                if not stats.exists():
                    raise RuntimeError(f"normalize_obs is on but the shared checkpoint has no {stats.name}")
                venv = VecNormalize.load(str(stats), venv.venv)
                venv.training, venv.norm_reward = True, False
            model = self.algo_class().load(model_path, env=venv, device="cpu")
        used = 0
        for i, st in enumerate(cell_stages):
            last = i == len(cell_stages) - 1
            cap = budget - used if last else budget * self.cfg["stages"][st].get("max_frac_of_cell_budget", 1.0)
            rec = self.train_stage(model, venv, st, a.variant, a.fairness, [self.run_dir], cap)
            used += rec["steps"]
            self.history.append({**rec, "shared": False})
            (self.run_dir / "stage_history.json").write_text(json.dumps(self.history, indent=2), encoding="utf-8")
        save_model(model, venv, self.run_dir / "checkpoints" / "model_final.zip")
        venv.close()

        final_eval = self.evaluate(model, a.variant, a.fairness, cell_stages[-1], record_dir=self.run_dir / "trajectories")
        last = self.history[-1]
        summary = {
            "episodes": len(final_eval),
            "outcomes": dict(collections.Counter(e["outcome"] for e in final_eval)),
            "best_score": max(e["mean_score"] for e in final_eval),
            "mean_score": float(np.mean([e["mean_score"] for e in final_eval])),
            "per_seed": final_eval,
            "eval_note": "final policy, deterministic, exact NTSB initial state (eval_mode); seeds differ only by "
                         "observation noise where the fairness setting has it",
            "train_window": last["window"],
            "best_eval_during_training": self.best_eval,
            "cell_steps": used, "cell_budget_steps": None if math.isinf(budget) else budget,
            "stage_history": [{k: h.get(k) for k in ("stage", "variant", "fairness", "steps", "reason", "criteria_met",
                                                     "wall_s", "fps", "shared", "reused_from")} for h in self.history],
            "shared_dir": str(shared_dir.relative_to(ROOT)) if shared_dir else None,
            "cell_stages": cell_stages,
            "algo": algo_name(self.cfg),
            "code_hash": _code_hash(self.ep),
            "wall_s": time.time() - self.t_start,
        }
        (self.run_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        for env in self._eval_envs.values():
            env.close()


def train(args) -> None:
    Trainer(args).run()


def main():
    ap = argparse.ArgumentParser()
    for a in ("--episode", "--variant", "--fairness", "--run-id"):
        ap.add_argument(a, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--stage-max-steps", type=int, default=0,
                    help="timing/smoke run: cap every stage at this many steps; shared stages are not published")
    args = ap.parse_args()

    d = run_dir(args.run_id)
    d.mkdir(parents=True, exist_ok=True)
    status = d / "status.json"
    status.write_text(json.dumps({"status": "running"}))
    try:
        train(args)
        status.write_text(json.dumps({"status": "done"}))
    except Exception as e:
        traceback.print_exc()
        status.write_text(json.dumps({"status": "failed", "error": f"{type(e).__name__}: {e}"}))
        raise


if __name__ == "__main__":
    main()
