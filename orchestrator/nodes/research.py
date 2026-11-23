import json

import yaml

from ..agents import LLMOutputError, extract_json, one_shot, run_agent
from ..gates import consumed, feedback
from ..paths import rel, scenario_dir
from ..state import EpisodeState
from ..tools import research_tools

MAX_INTERVIEW_ROUNDS = 3
REQUIRED_KEYS = ["initial_conditions", "human_factors", "success_criteria", "training_matrix", "sources"]


def research_questions(state: EpisodeState) -> dict:
    """Decide whether more info is needed from the human; if so, queue questions."""
    rounds = state.get("attempts", {}).get("interview_rounds", 0)
    if rounds >= MAX_INTERVIEW_ROUNDS:
        return {"pending_questions": []}

    task = (
        f"Episode id: {state['episode']}\n"
        f"Human's brief:\n{state.get('brief', '')}\n\n"
        f"Interview so far:\n{json.dumps(state.get('interview', []), indent=2)}\n\n"
        f"Existing scenario files: {sorted(p.name for p in scenario_dir(state['episode']).rglob('*.yaml'))}"
    )
    raw = one_shot("research_questions", "research_questions", task, with_design_doc=True)
    out = extract_json(raw, dict)
    if "ready" not in out and "questions" not in out:
        raise LLMOutputError(f"research_questions returned JSON without 'ready'/'questions': {raw[:300]}")
    questions = [] if out.get("ready") else [str(q) for q in out.get("questions", [])][:5]
    return {"pending_questions": questions,
            "attempts": {"interview_rounds": rounds + (1 if questions else 0)}}


def _check_scenario(path) -> str:
    """'' if scenario.yaml parses and has the required top-level keys, else the problem."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        return f"scenario.yaml is not valid YAML: {e}"
    except (UnicodeDecodeError, OSError) as e:
        return f"scenario.yaml could not be read (save it as UTF-8): {e}"
    if not isinstance(data, dict):
        return "scenario.yaml is not a mapping"
    missing = [k for k in REQUIRED_KEYS if k not in data]
    return f"scenario.yaml is missing keys: {missing}" if missing else ""


def research_compile(state: EpisodeState) -> dict:
    ep = state["episode"]
    d = scenario_dir(ep)
    existing = sorted(rel(f) for f in d.rglob("*") if f.is_file())
    task = (
        f"Episode id: {ep}. Scenario folder: {rel(d)}\n"
        "Files already in the folder (from earlier attempts - reuse them, don't re-download):\n"
        + "\n".join(f"  {f}" for f in existing) + "\n\n"
        f"Brief:\n{state.get('brief', '')}\n\n"
        f"Interview:\n{json.dumps(state.get('interview', []), indent=2)}\n"
        + feedback(state, "gate_scenario", any_decision=True)
    )
    _, note = run_agent("research_compile", "research_compile", task, research_tools(ep), recursion_limit=120)
    error, arts = check_outputs(state)
    if error:
        error += f". Agent's last note: {note[:500]}"
    return {"artifacts": arts, "last_error": error, **consumed("gate_scenario")}


def check_outputs(state: EpisodeState) -> tuple[str, dict]:
    """Read-only check of the scenario files as they stand (after the agent AND on gate approval)."""
    d = scenario_dir(state["episode"])
    problems = []
    if not (d / "scenario.yaml").exists():
        problems.append("scenario.yaml was not written")
    elif err := _check_scenario(d / "scenario.yaml"):
        problems.append(err)
    if not (d / "sources.md").exists():
        problems.append("sources.md was not written")
    arts = {name.split(".")[0]: rel(d / name) for name in ("scenario.yaml", "sources.md", "ground_truth.parquet")
            if (d / name).exists()}
    return "; ".join(problems), arts
