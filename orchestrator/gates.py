"""Human-in-the-loop nodes. These contain ONLY interrupt() so resuming never re-runs LLM calls
or side effects. Decisions are validated by the CLI and coerced again here."""
from langgraph.types import interrupt

from .state import EpisodeState


def make_gate(name: str, artifact_keys: list[str], question: str, extra: dict | None = None,
              validate=None):
    """`validate(state) -> (error, artifacts)` is a cheap READ-ONLY check of the files as they stand,
    run on approval. It lets a human fix a file by hand and approve without re-running the agent."""
    def gate(state: EpisodeState) -> dict:
        decision = interrupt({
            "type": "gate",
            "gate": name,
            "question": question,
            "artifacts": {k: state.get("artifacts", {}).get(k) for k in artifact_keys},
            "context": state.get("last_error", ""),
        })
        d = decision if isinstance(decision, dict) else {}
        ok = d.get("approved") is True
        update = {"gates": {name: {"approved": ok, "feedback": str(d.get("feedback") or "").strip()}}}
        if ok and validate:
            error, arts = validate(state)
            update.update(last_error=error, artifacts=arts)
        return {**update, **(extra or {})}
    gate.__name__ = name
    return gate


def _gate(state: EpisodeState, name: str) -> dict:
    return (state.get("gates") or {}).get(name) or {}


def approved(name: str):
    """Edge condition factory: True if the gate's latest decision was an approval."""
    def check(state: EpisodeState) -> bool:
        return _gate(state, name).get("approved") is True
    return check


def feedback(state: EpisodeState, name: str, any_decision: bool = False) -> str:
    """The human's latest notes from gate `name` for a producer to act on. By default only
    rejection notes; any_decision=True also passes notes given with an approval."""
    g = _gate(state, name)
    if g.get("feedback") and (any_decision or not g.get("approved")):
        verdict = "gave this guidance" if g.get("approved") else "REJECTED the previous version with this feedback"
        return f"\n\nThe human {verdict}:\n{g['feedback']}\n"
    return ""


def consumed(*names: str) -> dict:
    """State update a producer returns once it has used a gate's feedback, so the same notes
    are not re-sent on later passes."""
    return {"gates": {n: {} for n in names}}


def ask_human(state: EpisodeState) -> dict:
    questions = state["pending_questions"]
    answers = interrupt({"type": "questions", "questions": questions})
    if not isinstance(answers, list):
        answers = [str(answers)]
    answers = [str(a) for a in answers] + [""] * (len(questions) - len(answers))
    return {
        "interview": [{"q": q, "a": a} for q, a in zip(questions, answers)],
        "pending_questions": [],
    }
