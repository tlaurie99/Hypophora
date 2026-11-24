"""Prepare the two-phase relaunch once the attempt-4 (four-stage) runs have finished.

    python tools/launch_two_phase.py            # dry run: checks only, changes nothing
    python tools/launch_two_phase.py --go       # archive, fast-forward main, open the reward gate
    python tools/launch_two_phase.py --branch recurrent-ppo --label two-phase-mlp-v2.4 --go   # later rounds

Steps (review B launch procedure, 2026-11-23):
  1. Refuse unless every live run is done/failed, no trainer process is alive and the watcher is stopped.
  2. Archive runs/us1549-* and runs/_shared/<hash> into runs/_archive/<date>_attempt4_four-stage-25M/
     (shared dir as _shared_<hash>, which the dashboard finds).
  3. In the main checkout: git merge --ff-only two-phase (refuses if main has uncommitted tracked changes).
  4. Fork the orchestrator graph as if the reward designer had just run (no paid LLM call), so the next node is
     gate_reward, and run it up to its interrupt. The human then approves with ONE `resume`, which runs plan_runs and
     launches six fresh two-phase runs (memory: langgraph-rewind-gate).
Nothing here spends API money or starts training.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
from pathlib import Path

MAIN = Path(__file__).resolve().parents[2] / "Can AI"
EP = "us1549"
LABEL = "attempt4_four-stage-25M"

FORK = r'''
import sqlite3, sys
from langgraph.checkpoint.sqlite import SqliteSaver
from orchestrator.graph import build_graph
from orchestrator.cli import CHECKPOINT_DB
g = build_graph(SqliteSaver(sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)))
cfg = {"configurable": {"thread_id": "%s"}, "recursion_limit": 200}
print("before:", g.get_state(cfg).next)
g.update_state(cfg, {"last_error": ""}, as_node="reward_designer")
nxt = g.get_state(cfg).next
if nxt != ("gate_reward",):
    sys.exit(f"fork did not land on gate_reward: next={nxt}")
g.invoke(None, cfg)            # runs gate_reward up to its interrupt, so ONE resume approves it
st = g.get_state(cfg)
if st.next != ("gate_reward",) or not any(t.interrupts for t in st.tasks):
    sys.exit(f"gate_reward interrupt not pending: next={st.next}")
print("after: next =", st.next, "(interrupt pending)")
''' % EP


def _pid_alive(pid: int) -> bool:
    if not pid:
        return False
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def checks() -> list[str]:
    errs = []
    runs = MAIN / "runs"
    cells = sorted(runs.glob(f"{EP}-*"))
    if not cells:   # 2026-11-23: the previous round may already have been archived by hand (OOM clean-up)
        print("note: no live run dirs under runs/ (already archived) -- nothing to archive")
    for d in cells:
        st = json.loads((d / "status.json").read_text(encoding="utf-8")) if (d / "status.json").exists() else {}
        if st.get("status") not in ("done", "failed"):
            errs.append(f"{d.name}: status {st.get('status')!r}, not finished")
        launched = json.loads((d / "launched.json").read_text(encoding="utf-8")) if (d / "launched.json").exists() else {}
        for k, pid in (launched.get("pids") or launched).items() if isinstance(launched, dict) else []:
            if isinstance(pid, int) and _pid_alive(pid):
                errs.append(f"{d.name}: process {k} (pid {pid}) still alive")
    wp = MAIN / "orchestrator" / "watch.pid"
    if wp.exists():
        try:
            pid = int(wp.read_text().strip() or 0)
        except ValueError:
            pid = 0
        if _pid_alive(pid):
            errs.append(f"watcher still running (pid {pid}); stop it first")
    dirty = subprocess.run(["git", "-C", str(MAIN), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        errs.append(f"main checkout has uncommitted tracked changes:\n{dirty}")
    return errs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true", help="do it (default: dry run)")
    ap.add_argument("--branch", default="two-phase", help="branch to merge into main (ff-only or merge commit)")
    ap.add_argument("--label", default=LABEL, help="archive folder label for the runs being replaced")
    a = ap.parse_args()
    errs = checks()
    for e in errs:
        print("BLOCKED:", e)
    if errs:
        sys.exit(1)
    dest = MAIN / "runs" / "_archive" / f"{dt.date.today().isoformat()}_{a.label}"
    shared = [d for d in (MAIN / "runs" / "_shared").glob(f"{EP}-s*") if d.is_dir()]
    print("checks OK")
    print(f"would archive {len(list((MAIN / 'runs').glob(f'{EP}-*')))} run dirs + {len(shared)} shared dir(s) -> {dest}")
    print(f"would run: git merge {a.branch} (in the main checkout), then fork the graph to gate_reward")
    if not a.go:
        print("dry run; rerun with --go")
        return
    to_move = sorted((MAIN / "runs").glob(f"{EP}-*"))
    if to_move or shared:
        dest.mkdir(parents=True, exist_ok=False)
    for d in to_move:
        shutil.move(str(d), str(dest / d.name))
    for d in shared:
        shutil.move(str(d), str(dest / f"_shared_{d.name}"))
    subprocess.run(["git", "-C", str(MAIN), "merge", "--no-edit", a.branch], check=True)
    py = MAIN / ".venv" / "Scripts" / "python.exe"
    subprocess.run([str(py), "-c", FORK], cwd=str(MAIN), check=True)
    print(f"\nReady. Approve the reward on branch {a.branch} and launch six runs (from the main checkout):")
    print("  .venv/Scripts/python -m orchestrator.cli resume --episode us1549 --answer "
          + "'" + json.dumps({"approved": True, "feedback": a.branch}) + "'")
    print("  .venv/Scripts/python -m orchestrator.cli watch --episode us1549 --detach")


if __name__ == "__main__":
    main()
