"""Per-episode LLM budget. Every LLM node is wrapped by `budgeted`:

- BEFORE the node does anything: if the episode's spend (cost_log.jsonl) is at or over the cap, it stops at
  gate_budget. Approve = raise the cap (to the number in the feedback, e.g. "40", or by limits.budget_raise_usd)
  and run the node; reject = stay paused (asked again on the next resume).
- DURING the node: CostLogger raises BudgetExceeded as soon as a call pushes spend to the cap, which abandons
  the agent. The node is re-run on the next step and lands at gate_budget.

The interrupt happens before any LLM call or side effect, and the check is read-only, so the usual rule
(nodes with side effects never interrupt) still holds: replaying the node on resume repeats nothing."""
import re

from langgraph.types import interrupt

from .costs import ACTIVE, spent_usd
from .llm import load_config


def _limits() -> dict:
    return load_config().get("limits", {})


def default_cap() -> float:
    return float(_limits().get("episode_budget_usd", 25))


def _new_cap(feedback: str, spent: float) -> float:
    m = re.search(r"\d+(?:\.\d+)?", feedback.replace(",", ""))
    if m and float(m.group()) > spent:
        return float(m.group())
    return round(spent + float(_limits().get("budget_raise_usd", 10)), 2)


def budgeted(name: str, fn):
    def node(state):
        ep = state["episode"]
        cap = float(state.get("budget_usd") or default_cap())
        spent = spent_usd(ep)
        while spent >= cap:
            d = interrupt({
                "type": "gate",
                "gate": "gate_budget",
                "question": f"Episode LLM spend is ${spent:.2f}, at its ${cap:.2f} cap. Next node: {name}. "
                            f"Approve = raise the cap and continue (type a new cap like 40 as feedback, or leave "
                            f"it empty for +${float(_limits().get('budget_raise_usd', 10)):.0f}); "
                            f"reject = stay paused.",
                "artifacts": {},
                "context": f"cap ${cap:.2f}, spent ${spent:.2f}, next {name}",
            })
            d = d if isinstance(d, dict) else {}
            if d.get("approved") is True:
                cap = _new_cap(str(d.get("feedback") or ""), spent)
        ACTIVE.update(episode=ep, cap=cap, node=name)
        try:
            out = fn(state)
        finally:
            ACTIVE.clear()
        return {**(out or {}), "budget_usd": cap}
    node.__name__ = name
    return node
