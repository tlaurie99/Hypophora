"""Graph state. Holds pointers to artifacts (project-relative paths), never their contents."""
import operator
from typing import Annotated, TypedDict


def merge_dicts(a: dict, b: dict) -> dict:
    return {**(a or {}), **(b or {})}


class Run(TypedDict, total=False):
    run_id: str          # e.g. us1549-lga-delay35-s0
    variant: str         # hudson | lga | teb
    fairness: str        # nodelay | delay35
    seed: int
    status: str          # pending | running | done | failed
    pids: dict           # {"trainer": int, "watchdog": int}
    events_seen: int     # events.jsonl lines already routed
    reward_hash: str     # reward spec version the run trained on


class EpisodeState(TypedDict, total=False):
    episode: str                                         # e.g. "us1549"
    brief: str                                           # human's initial description
    interview: Annotated[list[dict], operator.add]       # [{"q": ..., "a": ...}]
    pending_questions: list[str]
    artifacts: Annotated[dict[str, str], merge_dicts]    # name -> project-relative path
    runs: list[Run]
    training_status: str                                 # running | anomaly | failed | done
    anomalies: list[dict]                                # events from watchdog awaiting diagnosis
    gates: Annotated[dict[str, dict], merge_dicts]       # gate -> {"approved": bool, "feedback": str}; {} once consumed
    attempts: Annotated[dict[str, int], merge_dicts]     # node -> retry count
    last_error: str                                      # set/cleared by producers, shown at the next gate
    agent_note: str                                      # last agent's final message (for error context)
    budget_usd: float                                    # episode LLM spend cap; unset = limits.episode_budget_usd
