"""Storyteller: a single call. The node pre-digests run data so the model never needs tools or raw parquet."""
import json
from collections import Counter

from ..agents import one_shot, split_sections
from ..gates import consumed, feedback
from ..paths import ROOT, rel, run_dir, story_dir
from ..state import EpisodeState

OUTCOMES = ["success", "overrun", "ditched_instead", "hard_landing", "crash"]


def _jsonl(path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _summaries(runs: list[dict]) -> list[dict]:
    out = []
    for r in runs:
        d = run_dir(r["run_id"])
        p = d / "eval_summary.json"
        summary = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        out.append({"run_id": r["run_id"], "variant": r["variant"], "fairness": r["fairness"],
                    "seed": r.get("seed"), "status": r["status"], "reward_hash": r.get("reward_hash"),
                    "summary": summary,
                    "milestones": [e for e in _jsonl(d / "events.jsonl") if e.get("type") == "milestone"]})
    return out


def results_matrix(summaries: list[dict]) -> str:
    """Markdown table: variant rows x fairness columns. Each cell pools eval outcomes across seeds."""
    variants = sorted({s["variant"] for s in summaries})
    fairness = sorted({s["fairness"] for s in summaries})
    lines = ["| variant | " + " | ".join(fairness) + " |", "|---|" + "---|" * len(fairness)]
    for v in variants:
        cells = []
        for f in fairness:
            group = [s for s in summaries if s["variant"] == v and s["fairness"] == f]
            oc = Counter()
            for s in group:
                oc.update(s.get("summary", {}).get("outcomes", {}))
            if not oc:
                cells.append("no data")
                continue
            n = sum(oc.values())
            top = max(oc, key=oc.get)
            cells.append(f"{oc['success'] / n:.0%} success (mostly {top}; {len(group)} seed(s), {n} evals)")
        lines.append(f"| {v} | " + " | ".join(cells) + " |")
    hashes = {s.get("reward_hash") for s in summaries if s.get("reward_hash")}
    if len(hashes) > 1:
        lines.append(f"\n> Warning: runs used {len(hashes)} different reward specs ({', '.join(sorted(hashes))}).")
    return "\n".join(lines) + "\n"


def storyteller(state: EpisodeState) -> dict:
    ep = state["episode"]
    d = story_dir(ep)
    d.mkdir(parents=True, exist_ok=True)
    summaries = _summaries(state["runs"])
    matrix = results_matrix(summaries)
    (d / "results_matrix.md").write_text(matrix, encoding="utf-8")

    scenario = (ROOT / state["artifacts"]["scenario"]).read_text(encoding="utf-8")
    rs = state["artifacts"].get("reward_summary")
    reward_summary = (ROOT / rs).read_text(encoding="utf-8") if rs and (ROOT / rs).is_file() else ""
    task = (
        f"# Scenario\n{scenario}\n\n# Reward / curriculum summary\n{reward_summary}\n\n"
        f"# Results matrix\n{matrix}\n\n# Run summaries and milestones\n{json.dumps(summaries, indent=2)}\n"
        + feedback(state, "gate_story")
    )
    sections = split_sections(one_shot("storyteller", "storyteller", task), ["BEATS", "SCRIPT"])
    (d / "beats.md").write_text(sections["BEATS"], encoding="utf-8")
    (d / "script.md").write_text(sections["SCRIPT"], encoding="utf-8")
    return {"artifacts": {"beats": rel(d / "beats.md"), "script": rel(d / "script.md"),
                          "results_matrix": rel(d / "results_matrix.md")},
            "last_error": "", **consumed("gate_story")}
