import sys

from ..agents import run_agent
from ..gates import consumed, feedback
from ..paths import ROOT, rel
from ..state import EpisodeState
from ..tools import env_tools, run_process

MAX_ENV_ATTEMPTS = 3


def _env_paths(ep: str):
    return (ROOT / "rl_utils" / "envs" / f"{ep}_env.py",
            ROOT / "rl_utils" / "envs" / f"{ep}_env_spec.yaml",
            ROOT / "rl_utils" / "tests" / f"test_{ep}_env.py")


def env_builder(state: EpisodeState) -> dict:
    ep = state["episode"]
    env_py, spec, test = _env_paths(ep)
    existing = sorted(f"{rel(p)} ({p.stat().st_size} bytes)" for base in ("rl_utils/envs", "rl_utils/tests", "simulator")
                      for p in (ROOT / base).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    task = (
        f"Episode id: {ep}\n"
        + ("Files from earlier attempts (your previous conversation was lost; CONTINUE from these, don't rewrite "
           "them from scratch). Priority: get the spec yaml and the smoke tests written and passing FIRST, "
           "then improve fidelity:\n" + "\n".join(f"  {f}" for f in existing) + "\n\n" if existing else "")
        + f"Scenario: {state['artifacts']['scenario']} (variants in scenario/{ep}/variants/)\n"
        f"Ground truth: {state['artifacts'].get('ground_truth', 'not available')}\n"
        f"Write: {rel(env_py)}, {rel(spec)}, and smoke tests at {rel(test)}.\n"
        + (f"\nThe previous smoke test FAILED:\n{state['last_error']}\n" if state.get("last_error") else "")
        + feedback(state, "gate_env_help", any_decision=True)
    )
    _, note = run_agent("env_builder", "env_builder", task, env_tools(ep), recursion_limit=150)
    attempts = state.get("attempts", {}).get("env_builder", 0) + 1
    return {"attempts": {"env_builder": attempts}, "agent_note": note, **consumed("gate_env_help")}


def env_smoke_test(state: EpisodeState) -> dict:
    """Deterministic check - no LLM."""
    ep = state["episode"]
    env_py, spec, test = _env_paths(ep)
    missing = [rel(p) for p in (env_py, spec, test) if not p.exists()]
    if missing:
        return {"last_error": f"Missing files: {missing}. Agent's last note: {state.get('agent_note', '')[:500]}"}
    status, output = run_process([sys.executable, "-m", "pytest", "-x", "-q", str(test)], 1800)
    if status != "exit=0":
        return {"last_error": f"{status}\n{output[-6000:]}"}
    return {"last_error": "", "attempts": {"env_builder": 0},
            "artifacts": {"env": rel(env_py), "env_spec": rel(spec)}}


def route_after_smoke(state: EpisodeState) -> str:
    if not state.get("last_error"):
        return "reward_designer"
    if state.get("attempts", {}).get("env_builder", 0) >= MAX_ENV_ATTEMPTS:
        return "gate_env_help"
    return "env_builder"
