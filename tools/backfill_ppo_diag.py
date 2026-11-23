"""Reconstruct PPO update diagnostics for a run that never logged them, from its saved checkpoints.

    python -m tools.backfill_ppo_diag us1549-lga-nodelay-s0 [more run ids]   [--workers 8] [--updates 2]
    python -m tools.backfill_ppo_diag --all                                   # every run dir under runs/

For every checkpoints/model_<timesteps>.zip (policy + Adam state) it rebuilds the training setup of that moment
(same cell, the curriculum stage active at those timesteps, n_envs x n_steps rollout, the saved PPO settings),
collects fresh on-policy rollouts and runs `--updates` REAL PPO updates with SB3's own train(). It records SB3's
train/* values (approx_kl, clip_fraction, explained_variance, entropy_loss, value_loss, std, ...) plus the
representation probes of rl_utils/policy_health.py (actor/critic feature rank, dormant and saturated unit fractions)
measured on the states of those rollouts BEFORE the replayed updates change the weights, and throws the updated
model away: the checkpoint files are only read.

Output: runs/<run>/ppo_diag_backfill.jsonl, one line per checkpoint, same keys as the trainer's metrics.jsonl
`ppo_diag` (rl_utils/train.py summarise_diag) plus "timesteps", "stage", "source": "checkpoint_replay".
Caveat: each line is "what an update looked like starting from this checkpoint", ~266k steps apart, not the logged
value of the update that actually happened then; rollouts start from fresh resets (episodes are ~1 rollout long).
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import functools
import json
import math
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from orchestrator.paths import ROOT

KEYS = ("approx_kl", "clip_fraction", "explained_variance", "entropy_loss", "value_loss", "policy_gradient_loss",
        "loss", "std", "clip_range", "learning_rate")
OUT = "ppo_diag_backfill.jsonl"


def summarise(rows: list[dict]) -> dict:
    out = {"n_updates": len(rows)}
    for k in KEYS:
        v = [r[k] for r in rows if k in r]
        if v:
            out[k] = float(np.mean(v))
    for k, fn in (("approx_kl", max), ("clip_fraction", max), ("explained_variance", min)):
        v = [r[k] for r in rows if k in r]
        if v:
            out[f"{k}_{fn.__name__}"] = float(fn(v))
    return out


def replay_one(run: str, ckpt: str, timesteps: int, stage: str, variant: str, fairness: str, n_envs: int,
               updates: int, seed: int) -> dict:
    import torch
    torch.set_num_threads(1)
    import yaml
    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import KVWriter, Logger
    from stable_baselines3.common.vec_env import DummyVecEnv
    from rl_utils import train as T
    from rl_utils.policy_health import FeatureProbe

    cfg = yaml.safe_load((ROOT / "rl_utils" / "configs" / "us1549_train.yaml").read_text(encoding="utf-8"))
    repeat = int(cfg["control"]["action_repeat"])
    fns = [functools.partial(T.make_env, "us1549", variant, fairness, stage, seed + i, repeat) for i in range(n_envs)]
    venv = DummyVecEnv(fns)
    model = PPO.load(ckpt, env=venv, device="cpu")
    rows: list[dict] = []

    class Cap(KVWriter):
        def write(self, kv, excl, step=0):
            r = {k.split("/", 1)[1]: float(v) for k, v in kv.items() if k.startswith("train/")
                 and k.split("/", 1)[1] in KEYS and isinstance(v, (int, float, np.floating)) and math.isfinite(float(v))}
            if r:
                rows.append(r)

        def close(self):
            pass

    model.set_logger(Logger(folder=None, output_formats=[Cap()]))
    t0 = time.time()
    # probe the checkpoint's own features: capture during rollout collection only (the train() minibatches run
    # after the weights start changing), so the rank / dormant numbers describe this checkpoint
    probe = FeatureProbe(model)
    orig_train = model.train

    def train_wrapped():
        probe.capturing = False
        orig_train()

    model.train = train_wrapped
    probe.capturing = True
    model.learn(total_timesteps=updates * model.n_steps * n_envs, reset_num_timesteps=True, progress_bar=False)
    model.logger.dump(0)
    feats = probe.summary()
    probe.remove()
    venv.close()
    ls = model.policy.log_std.detach().numpy()
    return {"timesteps": timesteps, "stage": stage, "source": "checkpoint_replay", "checkpoint": Path(ckpt).name,
            **summarise(rows), **feats, "action_std_ckpt": float(np.mean(np.exp(ls))), "wall_s": time.time() - t0}


def jobs_for(run_dir: Path, updates: int, n_envs: int) -> list[tuple]:
    lines = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    if not lines:
        return []
    variant, fairness = lines[0]["variant"], lines[0]["fairness"]
    done = set()
    out = run_dir / OUT
    if out.exists():
        done = {json.loads(x)["timesteps"] for x in out.read_text(encoding="utf-8").splitlines() if x.strip()}
    jobs = []
    for p in sorted(run_dir.glob("checkpoints/model_*.zip"), key=lambda p: int(re.findall(r"\d+", p.stem)[0])):
        t = int(re.findall(r"\d+", p.stem)[0])
        if t in done:
            continue
        # the stage being trained when this checkpoint was written: the first metrics line at or after t
        st = next((l["stage"] for l in lines if l["timesteps"] >= t), lines[-1]["stage"])
        jobs.append((run_dir.name, str(p), t, st, variant, fairness, n_envs, updates, 900_000 + t % 100_000))
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--updates", type=int, default=2, help="PPO updates replayed per checkpoint")
    ap.add_argument("--n-envs", type=int, default=4, help="the training run's --n-envs (rollout = n_envs x n_steps)")
    a = ap.parse_args()
    runs_root = ROOT / "runs"
    dirs = sorted(d for d in runs_root.glob("us1549-*") if d.is_dir()) if a.all else [runs_root / r for r in a.runs]
    jobs = [j for d in dirs for j in jobs_for(d, a.updates, a.n_envs)]
    print(f"{len(jobs)} checkpoints to replay over {len(dirs)} runs with {a.workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(replay_one, *j): j for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            j = futs[f]
            try:
                r = f.result()
            except Exception as e:   # noqa: BLE001
                print(f"[{i}/{len(jobs)}] {j[0]} {j[2]}: FAILED {e!r}", flush=True)
                continue
            with open(runs_root / j[0] / OUT, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(r) + "\n")
            print(f"[{i}/{len(jobs)}] {j[0]} t={j[2]} {j[3]} kl={r.get('approx_kl', float('nan')):.4f} "
                  f"clip={r.get('clip_fraction', float('nan')):.3f} ev={r.get('explained_variance', float('nan')):.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    for d in dirs:   # sort each file by timesteps
        p = d / OUT
        if p.exists():
            rows = sorted((json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()),
                          key=lambda r: r["timesteps"])
            p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
