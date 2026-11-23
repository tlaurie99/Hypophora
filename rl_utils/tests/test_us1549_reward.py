"""Reward spec v2 checks (fast static part + the full scripted-episode self-check, a few minutes)."""
from rl_utils.rewards import us1549_reward as R


def test_static_budgets_consistency_and_terminals():
    spec = R.load_spec()
    assert R._consistency_checks(spec) == []
    assert R._budget_checks(spec) == []
    assert R._synthetic_terminal_checks(spec) == []


def test_tau_is_time_neutral_under_the_trainer_discount():
    spec = R.load_spec()
    P = {k: v["value"] for k, v in spec["parameters"].items()}
    vals = []
    for t in (14.0, 60.0, 150.0, 211.6, 250.0, 280.0):
        tau = min(P["tau_max"], P["gamma_decision"] ** ((P["T_nom_s"] - t) / P["decision_dt_s"]))
        vals.append(tau * P["gamma_decision"] ** (t / P["decision_dt_s"]))
    assert max(vals) - min(vals) < 1e-9


def test_full_self_check_dive_scores_below_zero_input():
    assert R.main() == 0
