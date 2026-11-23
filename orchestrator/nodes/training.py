"""Training is run OUTSIDE the graph as subprocesses (trainer + watchdog per run).
These nodes launch runs, poll their status files, and route anomalies to diagnosis.

Side effects (launching/killing processes) live in nodes WITHOUT interrupt(): LangGraph re-runs
a node from the top when resuming an interrupt, so anything before interrupt() would run twice.
Waiting is a separate interrupt-only node (training_wait).

Trainer contract (rl_utils/train.py) - writes into runs/<run_id>/:
  status.json        {"status": "running"|"done"|"failed", "error": str}
  metrics.jsonl      one JSON line per eval/iteration
  trajectories/      ep_<n>.parquet for fixed-seed eval episodes
  eval_summary.json  {"episodes": int, "outcomes": {"success": n, "overrun": n, ...}, "best_score": float}
Watchdog (orchestrator/watchdog.py) appends to runs/<run_id>/events.jsonl.
"""
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys

import yaml
from langgraph.types import interrupt

from ..agents import run_agent
from ..llm import load_config
from ..paths import ROOT, rel, run_dir, scenario_dir
from ..state import EpisodeState
from ..tools import diagnose_tools, scrubbed_env

# CREATE_NO_WINDOW, not DETACHED_PROCESS: a detached trainer has no console, so every SubprocVecEnv worker it spawns
# opens its OWN console window, and closing those windows kills the workers (EOFError in the trainer). With a hidden
# console the workers inherit it: no windows appear.
DETACHED = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if os.name == "nt" else 0
# Windows: a shell (e.g. a `!` command in Claude Code, some terminals) may run the CLI inside a job object that kills
# every child when the command ends, detached or not. Breaking away from the job keeps training alive; if the job
# forbids breakaway, Popen raises and we fall back to a plain detached launch.
BREAKAWAY = 0x01000000 if os.name == "nt" else 0   # CREATE_BREAKAWAY_FROM_JOB


def _popen(args, **kw):
    try:
        return subprocess.Popen(args, **{**kw, "creationflags": kw.get("creationflags", 0) | BREAKAWAY})
    except OSError:
        return subprocess.Popen(args, **kw)
CHILD_ENV = scrubbed_env()   # no API keys in training processes


def _read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _read_events(run_id: str) -> list[dict]:
    """Complete, parseable lines only - the watchdog may be mid-write on the last one."""
    p = run_dir(run_id) / "events.jsonl"
    if not p.exists():
        return []
    events = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return events


def _owned(pid: int | None, run_id: str) -> bool | None:
    """Is `pid` alive AND this run's process (command line has `--run-id <run_id>` exactly)?
    A bare "is it python?" check isn't enough: Windows reuses PIDs and this project starts many
    python processes. Returns True / False, or None when it can't tell (lookup failed) - callers
    must not treat None as "dead"."""
    if not pid:
        return False
    if os.name == "nt":
        listed = subprocess.run(["tasklist", "/FI", f"PID eq {int(pid)}", "/FO", "CSV", "/NH"],
                                capture_output=True, text=True).stdout
        if f'"{int(pid)}"' not in listed:
            return False                       # confirmed: no such process
        try:
            cmd = f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CommandLine"
            r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd],
                               capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if r.returncode != 0 or not r.stdout.strip():
            return None
        out = r.stdout
    else:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                out = f.read().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            return False
    return re.search(rf'--run-id\s+"?{re.escape(run_id)}"?(\s|$)', out) is not None


def _kill(pid: int | None, run_id: str) -> None:
    if _owned(pid, run_id) is True:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


def _reward_hash(ep: str) -> str:
    """Short hash of this episode's reward spec, recorded per run so mixed versions are visible."""
    p = ROOT / "rl_utils" / "rewards" / f"{ep}_reward.yaml"
    return hashlib.sha256(p.read_bytes()).hexdigest()[:10] if p.exists() else "none"


def _start(run: dict, episode: str) -> dict:
    # Everything that can fail happens BEFORE the first Popen: a crash after launching would make
    # the re-run node launch duplicates.
    d = run_dir(run["run_id"])
    d.mkdir(parents=True, exist_ok=True)
    # Idempotent (review round 3, T2): if this node is re-run after a partial failure, a run whose trainer was already
    # launched and is still alive (or can't be checked) is adopted instead of launched a second time into the same folder.
    prev = _read_json(d / "launched.json")
    if prev and _owned((prev.get("pids") or {}).get("trainer"), run["run_id"]) is not False:
        pids = dict(prev["pids"])
        if not pids.get("watchdog"):      # review U2: the failure was the watchdog launch -> start it now
            with open(d / "watchdog.log", "a", encoding="utf-8") as log:
                wd = _popen([sys.executable, "-m", "orchestrator.watchdog", "--run-id", run["run_id"],
                             "--trainer-pid", str(pids["trainer"])], stdout=log, stderr=subprocess.STDOUT,
                            cwd=ROOT, creationflags=DETACHED, stdin=subprocess.DEVNULL, env=CHILD_ENV)
            pids["watchdog"] = wd.pid
            (d / "launched.json").write_text(json.dumps({**prev, "pids": pids}), encoding="utf-8")
        return {**run, "status": "running", "reward_hash": prev.get("reward_hash") or _reward_hash(episode), "pids": pids}
    reward_hash = _reward_hash(episode)
    n_envs = str(load_config()["training"]["n_envs"])
    common = dict(cwd=ROOT, creationflags=DETACHED, stdin=subprocess.DEVNULL, env=CHILD_ENV)
    with open(d / "trainer.log", "a", encoding="utf-8") as log:   # child keeps its own handle
        trainer = _popen(
            [sys.executable, "-m", "rl_utils.train", "--episode", episode, "--variant", run["variant"],
             "--fairness", run["fairness"], "--seed", str(run["seed"]), "--run-id", run["run_id"],
             "--n-envs", n_envs],
            stdout=log, stderr=subprocess.STDOUT, **common)
    (d / "launched.json").write_text(json.dumps({"pids": {"trainer": trainer.pid}, "reward_hash": reward_hash}),
                                     encoding="utf-8")
    with open(d / "watchdog.log", "a", encoding="utf-8") as log:
        watchdog = _popen(
            [sys.executable, "-m", "orchestrator.watchdog", "--run-id", run["run_id"],
             "--trainer-pid", str(trainer.pid)],
            stdout=log, stderr=subprocess.STDOUT, **common)
    pids = {"trainer": trainer.pid, "watchdog": watchdog.pid}
    (d / "launched.json").write_text(json.dumps({"pids": pids, "reward_hash": reward_hash}), encoding="utf-8")
    return {**run, "status": "running", "reward_hash": reward_hash, "pids": pids}


def plan_runs(state: EpisodeState) -> dict:
    """Build the variant x fairness x seed run matrix from scenario.yaml."""
    ep = state["episode"]
    scen = yaml.safe_load((ROOT / state["artifacts"]["scenario"]).read_text(encoding="utf-8")) or {}
    matrix = scen.get("training_matrix") or {}
    variants = matrix.get("variants") or sorted(p.stem for p in (scenario_dir(ep) / "variants").glob("*.yaml"))
    fairness = matrix.get("fairness") or ["nodelay"]
    seeds = matrix.get("seeds") or [0]
    if isinstance(seeds, dict):            # {"train": [...], "eval": [...]}: runs are per TRAINING seed
        seeds = seeds.get("train") or [0]
    seeds = [int(s) for s in (seeds if isinstance(seeds, list) else [seeds])]
    runs = [{"run_id": f"{ep}-{v}-{f}-s{s}", "variant": v, "fairness": f, "seed": s,
             "status": "pending", "events_seen": 0, "pids": {}}
            for v in variants for f in fairness for s in seeds]
    return {"runs": runs, "last_error": "" if runs else "plan_runs found no variants to train"}


def poll_training(state: EpisodeState) -> dict:
    """Refresh run status, launch queued runs into free slots, collect new anomalies. No interrupt."""
    ep = state["episode"]
    runs = []
    for r in state["runs"]:
        r = dict(r)
        if r["status"] == "running":
            st = _read_json(run_dir(r["run_id"]) / "status.json", {})
            if st.get("status") in ("done", "failed"):
                r["status"] = st["status"]
            elif _owned(r["pids"].get("trainer"), r["run_id"]) is False:   # None = unknown: keep waiting
                r["status"] = "failed"          # died hard (killed / OOM) without writing status
            # The watchdog exits on its own once the trainer is done or gone (after flushing the
            # last metrics), so it is never killed here.
        runs.append(r)

    slots = load_config()["training"]["max_concurrent_runs"] - sum(r["status"] == "running" for r in runs)
    for i, r in enumerate(runs):
        if slots > 0 and r["status"] == "pending":
            runs[i] = _start(r, ep)
            slots -= 1

    anomalies = []
    for r in runs:
        events = _read_events(r["run_id"])
        anomalies += [{**e, "run_id": r["run_id"]} for e in events[r.get("events_seen", 0):]
                      if e.get("type") == "anomaly"]
        r["events_seen"] = len(events)

    if anomalies:
        return {"runs": runs, "anomalies": anomalies, "training_status": "anomaly"}
    if any(r["status"] in ("pending", "running") for r in runs):
        return {"runs": runs, "training_status": "running"}
    failed = [r["run_id"] for r in runs if r["status"] != "done"]
    if not runs or failed:
        return {"runs": runs, "training_status": "failed",
                "last_error": f"{len(failed)}/{len(runs)} runs failed: {', '.join(failed) or 'no runs planned'}"}
    return {"runs": runs, "training_status": "done"}


def training_wait(state: EpisodeState) -> dict:
    """Interrupt-only: pause until the human re-checks. No side effects here."""
    interrupt({"type": "training_wait",
               "runs": [{k: r.get(k) for k in ("run_id", "status")} for r in state["runs"]]})
    return {}


def route_training(state: EpisodeState) -> str:
    return {"anomaly": "diagnose", "done": "storyteller", "failed": "gate_training"}.get(
        state["training_status"], "training_wait")


def _fresh(r: dict) -> dict:
    """Requeue a run under a new id (-r2, -r3, ...) so it gets a clean folder: no stale metrics,
    events or status from the previous attempt."""
    base, n = re.fullmatch(r"(.*?)(?:-r(\d+))?", r["run_id"]).groups()
    return {**r, "run_id": f"{base}-r{int(n or 1) + 1}", "status": "pending", "events_seen": 0, "pids": {}}


def requeue_failed(state: EpisodeState) -> dict:
    return {"runs": [_fresh(r) if r["status"] == "failed" else r for r in state["runs"]], "last_error": ""}


def diagnose(state: EpisodeState) -> dict:
    ep = state["episode"]
    reward = state["artifacts"]["reward"]
    proposed = reward.replace(".yaml", ".proposed.yaml")
    affected = sorted({a["run_id"] for a in state["anomalies"]})
    task = (
        f"Episode id: {ep}\nAnomalies from the watchdog:\n{json.dumps(state['anomalies'], indent=2)}\n\n"
        f"Run folders: {[rel(run_dir(r)) for r in affected]}\n"
        f"Current reward spec: {reward}\n"
        f"Write your diagnosis to runs/<run_id>/diagnosis.md for each affected run. If a reward change "
        f"is warranted, write the FULL revised spec to {proposed} (do not edit {reward})."
    )
    for r in affected:   # drop stale diagnoses from earlier cycles so they can't be mistaken for new ones
        (run_dir(r) / "diagnosis.md").unlink(missing_ok=True)
    run_agent("diagnose", "diagnose", task, diagnose_tools(ep))

    # One combined file so the gate can point at a single artifact.
    combined = run_dir(f"_{ep}_diagnosis")
    combined.mkdir(parents=True, exist_ok=True)
    parts = []
    for r in affected:
        p = run_dir(r) / "diagnosis.md"
        parts.append(f"# {r}\n\n" + (p.read_text(encoding="utf-8") if p.exists() else "(no diagnosis written)\n"))
    if (ROOT / proposed).exists():
        parts.append(f"# Proposed reward change\n\nSee `{proposed}`. Approving restarts ALL runs on the new spec.\n")
    (combined / "diagnosis.md").write_text("\n\n".join(parts), encoding="utf-8")
    return {"artifacts": {"diagnosis": rel(combined / "diagnosis.md")}, "last_error": ""}


def apply_fix(state: EpisodeState) -> dict:
    """Human approved the diagnosis. With a reward change, restart EVERY run so results stay
    comparable; otherwise restart only the affected runs."""
    reward = ROOT / state["artifacts"]["reward"]
    proposed = reward.with_name(reward.stem + ".proposed.yaml")
    reward_changed = proposed.exists()
    if reward_changed:
        shutil.copy(reward, reward.with_name(reward.stem + ".prev.yaml"))
        shutil.move(proposed, reward)

    affected = {a["run_id"] for a in state["anomalies"]}
    runs = []
    for r in state["runs"]:
        if reward_changed or r["run_id"] in affected:
            if r["status"] == "running":
                _kill(r["pids"].get("trainer"), r["run_id"])    # its watchdog then exits by itself
            r = _fresh(r)
        runs.append(r)
    return {"runs": runs, "anomalies": []}


def dismiss_anomalies(state: EpisodeState) -> dict:
    return {"anomalies": []}
