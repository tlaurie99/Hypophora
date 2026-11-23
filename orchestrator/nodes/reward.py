import yaml

from ..agents import run_agent
from ..gates import consumed, feedback
from ..paths import ROOT, rel
from ..state import EpisodeState
from ..tools import reward_tools


def reward_designer(state: EpisodeState) -> dict:
    ep = state["episode"]
    out = ROOT / "rl_utils" / "rewards" / f"{ep}_reward.yaml"
    summary = ROOT / "rl_utils" / "rewards" / f"{ep}_reward_summary.md"
    a = state["artifacts"]
    task = (
        f"Episode id: {ep}\n"
        f"Scenario: {a['scenario']} (variants in scenario/{ep}/variants/)\n"
        f"Env: {a['env']}  Spec: {a['env_spec']}\n"
        f"Ground truth: {a.get('ground_truth', 'not available')}\n"
        f"Write the reward spec to {rel(out)} and a human-readable summary to {rel(summary)}.\n"
        + feedback(state, "gate_reward", any_decision=True)
    )
    _, note = run_agent("reward_designer", "reward_designer", task, reward_tools(ep))
    error, arts = check_outputs(state)
    if error:
        error += f". Agent's last note: {note[:500]}"
    return {"artifacts": arts, "last_error": error, **consumed("gate_reward")}


def check_outputs(state: EpisodeState) -> tuple[str, dict]:
    """Read-only check of the reward files as they stand (after the agent AND on gate approval)."""
    ep = state["episode"]
    out = ROOT / "rl_utils" / "rewards" / f"{ep}_reward.yaml"
    summary = ROOT / "rl_utils" / "rewards" / f"{ep}_reward_summary.md"
    missing = [rel(p) for p in (out, summary) if not p.exists()]
    if missing:
        return f"missing {missing}", {}
    try:
        if not isinstance(yaml.safe_load(out.read_text(encoding="utf-8")), dict):
            return f"{rel(out)} is not a YAML mapping", {}
    except yaml.YAMLError as e:
        return f"{rel(out)} is not valid YAML: {e}", {}
    except (UnicodeDecodeError, OSError) as e:
        return f"{rel(out)} could not be read (save it as UTF-8): {e}", {}
    return "", {"reward": rel(out), "reward_summary": rel(summary)}
