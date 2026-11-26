"""
research_questions ⇄ ask_human → research_compile → GATE scenario
  → env_builder → env_smoke_test (retry ×3, then GATE env_help)
  → reward_designer → GATE reward
  → plan_runs → poll_training ⇄ training_wait (pauses while training runs outside the graph)
        ├─ anomaly → diagnose → GATE fix → apply_fix | dismiss → poll_training
        └─ runs failed → GATE training → requeue_failed → poll_training | (reject) storyteller
  → storyteller → GATE story → video_planner → video_assemble → GATE final → END

Rule: nodes with side effects never call interrupt(); gates and training_wait only interrupt.
Exception: every LLM node is wrapped by budget.budgeted, which may stop at gate_budget BEFORE the node does
anything (a read-only check), so replaying it on resume repeats nothing.
"""
from langgraph.graph import END, START, StateGraph

from .budget import budgeted
from .gates import approved, ask_human, make_gate
from .nodes.env import env_builder, env_smoke_test, route_after_smoke
from .nodes import research as research_mod, reward as reward_mod
from .nodes.research import research_compile, research_questions
from .nodes.reward import reward_designer
from .nodes.story import storyteller
from .nodes.training import (apply_fix, diagnose, dismiss_anomalies, plan_runs, poll_training,
                             requeue_failed, route_training, training_wait)
from .nodes.video import video_assemble, video_planner
from .state import EpisodeState


# Nodes that call the LLM (and so spend money). Each is checked against the episode budget.
LLM_NODES = ("research_questions", "research_compile", "env_builder", "reward_designer", "diagnose",
             "storyteller", "video_planner")


def _branch(gate: str, yes: str, no: str, require: str | None = None):
    """Route to `yes` only if the gate was approved, the producer reported no error, and (optionally)
    the required artifact exists; otherwise back to `no`."""
    ok = approved(gate)

    def route(s):
        good = ok(s) and not s.get("last_error") and (require is None or require in s.get("artifacts", {}))
        return yes if good else no
    return route


def build_graph(checkpointer=None):
    g = StateGraph(EpisodeState)

    nodes = {
        "research_questions": research_questions, "ask_human": ask_human,
        "research_compile": research_compile,
        "gate_scenario": make_gate("gate_scenario", ["scenario", "sources", "ground_truth"],
                                   "Are the scenario facts, initial conditions and sources correct? "
                                   "(You may fix the files by hand, then approve.)",
                                   validate=research_mod.check_outputs),
        "env_builder": env_builder, "env_smoke_test": env_smoke_test,
        "gate_env_help": make_gate("gate_env_help", ["env", "env_spec"],
                                   "EnvBuilder failed smoke tests 3 times. Approve = I fixed it by hand, re-run the "
                                   "smoke tests; reject = retry env_builder with my guidance.",
                                   extra={"attempts": {"env_builder": 0}}),
        "reward_designer": reward_designer,
        "gate_reward": make_gate("gate_reward", ["reward", "reward_summary"],
                                 "Approve the reward structure and curriculum before training? "
                                 "(You may edit the files by hand, then approve.)",
                                 validate=reward_mod.check_outputs),
        "plan_runs": plan_runs, "poll_training": poll_training, "training_wait": training_wait,
        "diagnose": diagnose,
        "gate_fix": make_gate("gate_fix", ["diagnosis"],
                              "Apply the proposed fix and restart runs? (reject = ignore, keep training)"),
        "apply_fix": apply_fix, "dismiss_anomalies": dismiss_anomalies,
        "gate_training": make_gate("gate_training", [],
                                   "Some training runs failed. Approve = requeue the failed runs; "
                                   "reject = continue to the story with what finished."),
        "requeue_failed": requeue_failed,
        "storyteller": storyteller,
        "gate_story": make_gate("gate_story", ["beats", "script", "results_matrix"],
                                "Approve the story beats and narration script?"),
        "video_planner": video_planner, "video_assemble": video_assemble,
        "gate_final": make_gate("gate_final", ["edit_plan", "vo_script", "rough_cut_status"],
                                "Record VO into vo/, edit in your NLE. Approve = episode done; reject = re-plan."),
    }
    for name in LLM_NODES:
        nodes[name] = budgeted(name, nodes[name])
    for name, fn in nodes.items():
        g.add_node(name, fn)

    g.add_edge(START, "research_questions")
    g.add_conditional_edges("research_questions",
                            lambda s: "ask_human" if s.get("pending_questions") else "research_compile",
                            ["ask_human", "research_compile"])
    g.add_edge("ask_human", "research_questions")
    g.add_edge("research_compile", "gate_scenario")   # failures surface at the gate, not in a loop
    g.add_conditional_edges("gate_scenario", _branch("gate_scenario", "env_builder", "research_compile", "scenario"),
                            ["env_builder", "research_compile"])

    g.add_edge("env_builder", "env_smoke_test")
    g.add_conditional_edges("env_smoke_test", route_after_smoke,
                            ["reward_designer", "gate_env_help", "env_builder"])
    g.add_conditional_edges("gate_env_help",
                            lambda s: "env_smoke_test" if approved("gate_env_help")(s) else "env_builder",
                            ["env_smoke_test", "env_builder"])

    g.add_edge("reward_designer", "gate_reward")
    g.add_conditional_edges("gate_reward", _branch("gate_reward", "plan_runs", "reward_designer", "reward"),
                            ["plan_runs", "reward_designer"])

    g.add_edge("plan_runs", "poll_training")
    g.add_conditional_edges("poll_training", route_training,
                            ["diagnose", "storyteller", "gate_training", "training_wait"])
    g.add_edge("training_wait", "poll_training")
    g.add_edge("diagnose", "gate_fix")
    g.add_conditional_edges("gate_fix", lambda s: "apply_fix" if approved("gate_fix")(s) else "dismiss_anomalies",
                            ["apply_fix", "dismiss_anomalies"])
    g.add_edge("apply_fix", "poll_training")
    g.add_edge("dismiss_anomalies", "poll_training")
    g.add_conditional_edges("gate_training",
                            lambda s: "requeue_failed" if approved("gate_training")(s) else "storyteller",
                            ["requeue_failed", "storyteller"])
    g.add_edge("requeue_failed", "poll_training")

    g.add_edge("storyteller", "gate_story")
    g.add_conditional_edges("gate_story", _branch("gate_story", "video_planner", "storyteller", "beats"),
                            ["video_planner", "storyteller"])
    g.add_edge("video_planner", "video_assemble")
    g.add_edge("video_assemble", "gate_final")
    # VO-missing errors are informational at the final gate, so don't require last_error == "".
    g.add_conditional_edges("gate_final", lambda s: END if approved("gate_final")(s) else "video_planner",
                            [END, "video_planner"])

    return g.compile(checkpointer=checkpointer)
