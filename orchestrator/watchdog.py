"""Rule-based training monitor - no LLM. One process per run.
Tails runs/<id>/metrics.jsonl and appends milestones/anomalies to runs/<id>/events.jsonl.

Expected metrics line (written by rl_utils/train.py):
  {"timesteps": int, "ep_reward_mean": float, "success_rate": float, "entropy": float,
   "reward_terms": {"term": mean_contribution, ...}, "outcomes": {"crash": n, ...}, "stage": str (optional)}
"""
import argparse
import json
import math
import os
import subprocess
import time

from .paths import run_dir

PLATEAU_WINDOW = 20          # evals with no improvement
PLATEAU_MIN_DELTA = 0.01     # relative improvement that counts
ENTROPY_FLOOR = 0.05
TERM_DOMINANCE = 0.8         # one reward term > 80% of |total| suggests reward hacking
SUCCESS_MILESTONES = [0.01, 0.10, 0.25, 0.50, 0.90]
# v2.4 review A (R2-2): navigation stall alerts. INFO, not anomalies: an anomaly routes to the paid diagnosis.
NAV_STALL_STEPS = 3_000_000      # navigation steps before "stable but not navigating" is worth flagging
NAV_STALL_CONTROLLED = 0.8       # ... with controlled contacts at least this often
NAV_EARLY_STEPS = 1_000_000      # navigation steps before a short mean flight counts as real early landing
NAV_EARLY_FLIGHT_S = 110.0       # band-speed glide from the lga/teb start lasts ~140 s (scripted 205 kt hold)


class Watchdog:
    def __init__(self):
        self.best = -math.inf
        self.since_best = 0
        self.hit = set()
        self.flagged = set()
        self.stage = None

    def check(self, m: dict) -> list[dict]:
        ev = []
        t = m.get("timesteps")
        if m.get("stage") != self.stage:          # curriculum stage changed: reward scale changes, so restart
            self.stage = m.get("stage")           # plateau tracking (reported at most once per stage)
            self.best, self.since_best = -math.inf, 0
            self.flagged.discard("plateau")

        def anomaly(kind, msg):
            if kind not in self.flagged:          # report each kind once per run
                self.flagged.add(kind)
                ev.append({"type": "anomaly", "kind": kind, "timesteps": t, "msg": msg})

        if "ep_reward_mean" not in m:            # trainer had no finished episode yet in this stage
            return ev
        r = m.get("ep_reward_mean")
        if r is None or (isinstance(r, float) and not math.isfinite(r)):
            anomaly("nan_reward", f"ep_reward_mean={r}")
            return ev

        if self.best == -math.inf or r > self.best + abs(self.best) * PLATEAU_MIN_DELTA:
            self.best, self.since_best = r, 0
        else:
            self.since_best += 1
            if self.since_best >= PLATEAU_WINDOW and "plateau" not in self.flagged:
                # informational, not an anomaly: the trainer stops/advances stalled stages itself and records why
                # (stage_history.json). As an anomaly it routed to a paid diagnosis and stalled the cell chain overnight.
                self.flagged.add("plateau")
                ev.append({"type": "info", "kind": "plateau", "timesteps": t,
                           "msg": f"no improvement over {PLATEAU_WINDOW} evals (best={self.best:.3f})"})

        if m.get("entropy") is not None and m["entropy"] < ENTROPY_FLOOR:
            anomaly("entropy_collapse", f"entropy={m['entropy']:.4f}")

        terms = m.get("reward_terms") or {}
        total = sum(abs(v) for v in terms.values())
        if total > 0:
            # Only a POSITIVE term can be farmed (attempt 1: a +3 contact terminal at 91 %). A dominant penalty means the
            # agent is failing, not hacking; "survival" is the baseline flow and is exempt (dominance_exempt in the line).
            exempt = set(m.get("dominance_exempt") or ["survival"])
            pos = {k: v for k, v in terms.items() if v > 0 and k not in exempt}
            name, val = max(pos.items(), key=lambda kv: kv[1]) if pos else ("", 0.0)
            if val / total > TERM_DOMINANCE:
                anomaly("term_dominance", f"'{name}' is {abs(val) / total:.0%} of reward magnitude")

        if m.get("stage") == "navigation":
            w, ss = m.get("window") or {}, m.get("stage_steps") or 0
            cc, arr, ft = w.get("controlled_contact_rate"), w.get("controlled_arrival_rate"), w.get("flight_time_s")
            prog = terms.get("progress_goal")

            def info(kind, msg):
                if kind not in self.flagged:
                    self.flagged.add(kind)
                    ev.append({"type": "info", "kind": kind, "timesteps": t, "msg": msg})

            if (ss >= NAV_STALL_STEPS and cc is not None and cc >= NAV_STALL_CONTROLLED and not arr
                    and prog is not None and prog <= 0):
                info("nav_not_navigating", f"{ss / 1e6:.1f}M navigation steps: controlled contacts {cc:.0%} but arrival 0 "
                     f"and progress_goal {prog:+.3f} <= 0 (stable, not turning for the goal; consider close_lin_frac)")
            if ss >= NAV_EARLY_STEPS and cc is not None and cc >= 0.5 and ft is not None and ft < NAV_EARLY_FLIGHT_S:
                info("nav_early_landing", f"{ss / 1e6:.1f}M navigation steps: mean flight {ft:.0f} s < "
                     f"{NAV_EARLY_FLIGHT_S:.0f} s with controlled contacts {cc:.0%} (landing early, not explained by the reward)")

        sr = m.get("success_rate", 0) or 0
        for th in SUCCESS_MILESTONES:
            if sr >= th and th not in self.hit:
                self.hit.add(th)
                ev.append({"type": "milestone", "kind": f"success_rate>={th:.0%}", "timesteps": t,
                           "msg": f"success rate reached {sr:.1%}"})
        return ev


def _alive(pid: int | None) -> bool:
    if not pid:
        return True   # no pid given: rely on status.json only
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True).stdout
        return f'"{pid}"' in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--poll-s", type=float, default=30)
    ap.add_argument("--trainer-pid", type=int, default=None, help="exit when this process is gone")
    args = ap.parse_args()

    d = run_dir(args.run_id)
    metrics, events, status = d / "metrics.jsonl", d / "events.jsonl", d / "status.json"
    wd, offset = Watchdog(), 0
    while True:
        if metrics.exists():
            with metrics.open("rb") as f:          # binary: byte offsets stay exact on Windows
                f.seek(offset)
                for line in f:
                    if not line.endswith(b"\n"):   # partial write; re-read next poll
                        break
                    offset += len(line)
                    if not line.strip():
                        continue
                    try:
                        m = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    with events.open("a", encoding="utf-8") as out:
                        for e in wd.check(m):
                            out.write(json.dumps(e) + "\n")
        try:
            if json.loads(status.read_text(encoding="utf-8")).get("status") in ("done", "failed"):
                break
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        if not _alive(args.trainer_pid):
            break   # trainer died without writing a final status
        time.sleep(args.poll_s)


if __name__ == "__main__":
    main()
