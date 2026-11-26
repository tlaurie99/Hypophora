"""
python -m orchestrator.cli start  --episode us1549 --brief-file scenario/us1549/brief.md
python -m orchestrator.cli resume --episode us1549     # answer questions / gates, re-check training
python -m orchestrator.cli status --episode us1549
python -m orchestrator.cli resume --episode us1549 --answer '{"approved": true, "feedback": ""}'
python -m orchestrator.cli watch  --episode us1549 [--detach] [--poll-s 120] [--auto-diagnose]
                                                       # unattended: keeps re-checking training so cells chain,
                                                       # keeps the PC awake, stops at human gates (and, unless
                                                       # --auto-diagnose, BEFORE any paid LLM diagnosis)
python -m orchestrator.cli costs                       # token + USD spend per node
python -m orchestrator.cli graph                       # print Mermaid diagram

Without a TTY (or with --answer), pending questions/gates are printed as JSON and the
command exits; answer them with `resume --answer <json>`.
"""
import argparse
import ctypes
import json
import os
import sqlite3
import subprocess
import sys
import time

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .budget import default_cap
from .costs import BudgetExceeded, spend_line, summarize
from .graph import build_graph
from .llm import load_config
from .notify import notify
from .paths import CHECKPOINT_DB, ROOT


def _graph():
    conn = sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)
    return build_graph(SqliteSaver(conn))


def _cfg(episode: str) -> dict:
    steps = int(load_config().get("limits", {}).get("graph_steps", 200))
    return {"configurable": {"thread_id": episode}, "recursion_limit": steps}


def _spend(graph, cfg) -> str:
    v = graph.get_state(cfg).values
    return spend_line(cfg["configurable"]["thread_id"], float(v.get("budget_usd") or default_cap()))


def _alert_pending(graph, cfg, payload: dict) -> None:
    """Phone alert: the graph is waiting on a human."""
    kind = payload.get("type")
    if kind == "gate":
        gate = payload.get("gate", "gate")
        title = "Budget cap reached" if gate == "gate_budget" else f"Waiting: {gate}"
        msg = payload.get("question", "")[:160]
    elif kind == "questions":
        qs = payload.get("questions") or []
        title, msg = "Agent has questions", f"{len(qs)} question(s). First: {(qs or [''])[0][:140]}"
    else:
        return
    notify(f"{msg}\n{_spend(graph, cfg)}", title=title, priority="high", tags="raising_hand")


def _prompt_human(payload: dict):
    kind = payload.get("type")
    if kind == "questions":
        print("\n== The Research agent has questions ==")
        return [input(f"\n{i + 1}. {q}\n> ") for i, q in enumerate(payload["questions"])]

    if kind == "gate":
        print(f"\n== {payload['gate']} ==\n{payload['question']}")
        if payload.get("context"):
            print(f"\n[!] {payload['context']}")
        for k, v in payload["artifacts"].items():
            print(f"  - {k}: {ROOT / v if v else '(missing)'}")
        ok = input("\nApprove? [y/N] ").strip().lower() == "y"
        fb = input("Feedback (optional): ").strip()
        return {"approved": ok, "feedback": fb}

    if kind == "training_wait":
        print("\n== Training in progress ==")
        for r in payload["runs"]:
            print(f"  {r['status']:>8}  {r['run_id']}")
        print("\nRun `resume` again later to re-check.")
        return None

    raise ValueError(f"Unknown interrupt payload: {payload}")


def _validate(payload: dict, answer):
    """Reject malformed answers BEFORE they reach the graph (a bad value stored by a gate breaks routing)."""
    kind = payload.get("type")
    if kind == "gate":
        if not (isinstance(answer, dict) and isinstance(answer.get("approved"), bool)):
            raise SystemExit('Gate answers must look like {"approved": true|false, "feedback": "..."}')
        if not isinstance(answer.get("feedback", ""), str):
            raise SystemExit("Gate feedback must be a string")
    elif kind == "questions":
        n = len(payload["questions"])
        if not (isinstance(answer, list) and len(answer) == n and all(isinstance(a, str) for a in answer)):
            raise SystemExit(f"Question answers must be a JSON list of {n} strings, one per question")
    return answer


def _print_pending(payload: dict):
    print("\n== PENDING ==\n" + json.dumps(payload, indent=2))


def _ask(payload: dict):
    """Prompt in the terminal; if stdin turns out to be unusable, print the payload instead."""
    try:
        return _prompt_human(payload)
    except EOFError:
        _print_pending(payload)
        return None


def _drive(graph, cfg, first_input, interactive: bool):
    """Run until the graph ends or needs something the human can't give right now."""
    inp = first_input
    last_input = time.time()
    try:
        while True:
            try:
                graph.invoke(inp, cfg)
            except BudgetExceeded as e:
                # The agent was abandoned mid-run; re-running its node lands at gate_budget straight away.
                print(f"\n[budget] {e}")
                inp = None
                continue
            snap = graph.get_state(cfg)
            if not snap.interrupts:
                print("\nEpisode pipeline finished." if not snap.next else f"\nStopped before {snap.next}")
                return
            payload = snap.interrupts[0].value
            # alert unless the human answered moments ago and is evidently still at the terminal
            if payload["type"] != "training_wait" and (not interactive or time.time() - last_input > 60):
                _alert_pending(graph, cfg, payload)
            if not interactive and payload["type"] != "training_wait":
                _print_pending(payload)
                return
            answer = _ask(payload)
            if answer is None:
                return
            last_input = time.time()
            inp = Command(resume=answer)
    finally:
        print("\n" + summarize())


# ---------------------------------------------------------------------------------------------------------------- watch
WATCH_PID = ROOT / "orchestrator" / "watch.pid"
WATCH_LOG = ROOT / "orchestrator" / "watch.log"


def _keep_awake(on: bool) -> None:
    """Windows: tell the OS the system is in use (like `caffeinate`), or release that request."""
    if os.name != "nt":
        return
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return bool(ok) and code.value == 259
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _trainers_running(episode: str) -> list[str]:
    """Runs whose status.json says running and whose log moved in the last 15 min (a killed trainer never updates it)."""
    out = []
    for d in (ROOT / "runs").glob(f"{episode}-*"):
        try:
            st = json.loads((d / "status.json").read_text(encoding="utf-8")).get("status")
            fresh = time.time() - (d / "trainer.log").stat().st_mtime < 900
        except (OSError, json.JSONDecodeError):
            continue
        if st == "running" and fresh:
            out.append(d.name)
    return out


def _log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def watch(episode: str, poll_s: float, auto_diagnose: bool) -> None:
    if WATCH_PID.exists():
        try:
            other = int(WATCH_PID.read_text().strip())
            if other != os.getpid() and _pid_alive(other):
                sys.exit(f"another watcher is running (pid {other}); stop it first")
        except ValueError:
            pass
    WATCH_PID.write_text(str(os.getpid()))
    graph, cfg = _graph(), _cfg(episode)
    # review R6: never start a paid LLM node unattended (diagnosis, and the storyteller after training)
    stop_before = ["storyteller"] + ([] if auto_diagnose else ["diagnose"])
    failures = 0
    _keep_awake(True)
    _log(f"watching {episode}: poll every {poll_s:.0f} s, keep-awake on, "
         f"{'auto-diagnose ON (may spend API money)' if auto_diagnose else 'stops before any paid diagnosis'}")
    try:
        while True:
            snap = graph.get_state(cfg)
            payload = snap.interrupts[0].value if snap.interrupts else None
            if payload and payload.get("type") == "training_wait":
                try:
                    graph.invoke(Command(resume="recheck"), cfg, interrupt_before=stop_before)
                    failures = 0
                except BudgetExceeded as e:   # an LLM node hit the cap; next pass re-runs it into gate_budget
                    _log(f"budget: {e}")
                    continue
                except Exception as e:     # review R5: one bad poll (tasklist, sqlite lock, Popen) must not end the night
                    failures += 1
                    _log(f"poll failed ({failures}/10): {type(e).__name__}: {e}")
                    if failures >= 10:
                        notify(f"{episode}: watcher crashed after 10 failed polls: {type(e).__name__}: {e}"[:300],
                               title="Watcher crashed", priority="urgent", tags="rotating_light")
                        raise
                    time.sleep(min(poll_s * failures, 900))
                    continue
                snap = graph.get_state(cfg)
                runs = (snap.values.get("runs") or [])
                _log("runs: " + ", ".join(f"{r['run_id'].split(episode + '-')[-1]}={r['status']}" for r in runs))
                if snap.interrupts and snap.interrupts[0].value.get("type") == "training_wait":
                    time.sleep(poll_s)
                    continue
            elif not payload and snap.next and snap.next not in (("diagnose",), ("storyteller",)):
                try:     # resumable mid-pipeline step (e.g. poll_training after a failed poll); same backoff (review T2)
                    graph.invoke(None, cfg, interrupt_before=stop_before)
                    failures = 0
                except BudgetExceeded as e:
                    _log(f"budget: {e}")
                    continue
                except Exception as e:
                    failures += 1
                    _log(f"step failed ({failures}/10): {type(e).__name__}: {e}")
                    if failures >= 10:
                        notify(f"{episode}: watcher crashed after 10 failed steps: {type(e).__name__}: {e}"[:300],
                               title="Watcher crashed", priority="urgent", tags="rotating_light")
                        raise
                    time.sleep(min(poll_s * failures, 900))
                continue
            # a human gate / question, a held diagnosis, or the end of the pipeline: stop driving the graph
            snap = graph.get_state(cfg)
            if snap.interrupts:
                _log("needs a human: " + json.dumps(snap.interrupts[0].value)[:600])
                _alert_pending(graph, cfg, snap.interrupts[0].value)
            elif snap.next == ("diagnose",):
                _log("anomaly detected: holding BEFORE the paid diagnosis. Run `resume` to diagnose it.")
                notify(f"Training anomaly; holding before the paid diagnosis. Run `resume` to diagnose.\n"
                       f"{_spend(graph, cfg)}", title="Training anomaly", priority="high", tags="warning")
            elif snap.next == ("storyteller",):
                _log("training finished: holding BEFORE the paid storyteller. Run `resume` to continue.")
                notify(f"Training finished; holding before the storyteller. Run `resume` to continue.\n"
                       f"{_spend(graph, cfg)}", title="Training finished", priority="high", tags="white_check_mark")
            else:
                _log("pipeline finished" if not snap.next else f"stopped before {snap.next}")
                notify(("Pipeline finished." if not snap.next else f"Watcher stopped before {snap.next}.")
                       + f"\n{_spend(graph, cfg)}", title="Watcher stopped", tags="stop_sign")
            while _trainers_running(episode):      # still keep the PC awake for runs already training
                time.sleep(poll_s)
            _log("no trainer running; watcher exits")
            return
    finally:
        _keep_awake(False)
        try:
            if WATCH_PID.read_text().strip() == str(os.getpid()):
                WATCH_PID.unlink()
        except OSError:
            pass
        print("\n" + summarize(), flush=True)


def watch_detached(episode: str, poll_s: float, auto_diagnose: bool) -> None:
    """Start `watch` as its own process (survives the terminal / a `!` command), logging to orchestrator/watch.log."""
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW | 0x01000000   # + breakaway from job
    args = [sys.executable, "-m", "orchestrator.cli", "watch", "--episode", episode, "--poll-s", str(poll_s)]
    if auto_diagnose:
        args.append("--auto-diagnose")
    log = open(WATCH_LOG, "a", encoding="utf-8")
    try:
        p = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
    except OSError:
        p = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             creationflags=flags & ~0x01000000)
    print(f"watcher started (pid {p.pid}); log: {WATCH_LOG}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("--episode", required=True)
    s.add_argument("--brief-file", required=True)
    r = sub.add_parser("resume")
    r.add_argument("--episode", required=True)
    r.add_argument("--answer", help="JSON answer for the pending interrupt (non-interactive)")
    st = sub.add_parser("status")
    st.add_argument("--episode", required=True)
    w = sub.add_parser("watch")
    w.add_argument("--episode", required=True)
    w.add_argument("--poll-s", type=float, default=120.0)
    w.add_argument("--auto-diagnose", action="store_true", help="allow the paid LLM diagnosis without a human")
    w.add_argument("--detach", action="store_true", help="run in the background (survives closing the terminal)")
    sub.add_parser("graph")
    sub.add_parser("costs")
    nt = sub.add_parser("notify-test", help="send a test alert to your phone (needs NTFY_TOPIC in .env)")
    nt.add_argument("--episode", default="us1549")
    args = ap.parse_args()

    if args.cmd == "notify-test":
        ok = notify(f"Test alert from the Can AI orchestrator.\n{spend_line(args.episode, default_cap())}",
                    title="Can AI test", tags="bell")
        print("sent" if ok else "NOT sent: set NTFY_TOPIC in .env (see orchestrator/notify.py)")
        return
    if args.cmd == "graph":
        print(build_graph().get_graph().draw_mermaid())
        return
    if args.cmd == "costs":
        print(summarize())
        return
    if args.cmd == "watch":
        if args.detach:
            watch_detached(args.episode, args.poll_s, args.auto_diagnose)
        else:
            watch(args.episode, args.poll_s, args.auto_diagnose)
        return

    interactive = sys.stdin.isatty() and not getattr(args, "answer", None)

    graph, cfg = _graph(), _cfg(args.episode)
    snap = graph.get_state(cfg)

    if args.cmd == "start":
        if snap.values:
            sys.exit(f"Episode {args.episode!r} already exists. Use `resume`.")
        brief = (ROOT / args.brief_file).read_text(encoding="utf-8")
        _drive(graph, cfg, {"episode": args.episode, "brief": brief, "artifacts": {}, "gates": {}, "attempts": {}},
               interactive)

    elif args.cmd == "resume":
        if WATCH_PID.exists():   # review R5: two drivers on one graph thread could launch the same run twice
            try:
                other = int(WATCH_PID.read_text().strip())
                if _pid_alive(other):
                    sys.exit(f"a watcher (pid {other}) is driving this episode; stop it before `resume`")
            except ValueError:
                pass
        if not snap.values:
            sys.exit(f"No episode {args.episode!r}. Use `start`.")
        if snap.interrupts:
            payload = snap.interrupts[0].value
            if payload["type"] == "training_wait":
                answer = "recheck"
            elif args.answer:
                try:
                    answer = _validate(payload, json.loads(args.answer))
                except json.JSONDecodeError as e:
                    raise SystemExit(f"--answer is not valid JSON: {e}")
            elif interactive:
                answer = _ask(payload)
                if answer is None:
                    return
            else:
                _print_pending(payload)
                return
            _drive(graph, cfg, Command(resume=answer), interactive)
        elif snap.next:
            _drive(graph, cfg, None, interactive)   # crashed mid-node: continue from last checkpoint
        else:
            print("Episode pipeline already finished.")

    elif args.cmd == "status":
        v = snap.values
        print(f"next: {snap.next}")
        print(json.dumps({k: v.get(k) for k in ("artifacts", "gates", "runs", "training_status")},
                         indent=2, default=str))


if __name__ == "__main__":
    main()
