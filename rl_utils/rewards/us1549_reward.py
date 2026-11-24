"""Reference evaluator + self-check for rl_utils/rewards/us1549_reward.yaml (RewardDesigner output, episode us1549, spec v2).

The YAML is the source of truth. This module only *executes* its formulas so that the spec can be tested against the real env
before GATE 2, and so the Trainer has an unambiguous reference wrapper:

    spec = RewardSpec(variant="lga", stage="navigation")
    spec.reset(info["reward_inputs"])                    # info from env.reset()
    r, parts = spec.step(info["reward_inputs"])          # info from env.step(); parts = per-term breakdown (log it!)
    score = spec.reported_score(info["reward_inputs"])   # results-matrix score (no shaping), only on the outcome step

    m = EpisodeMetrics(spec); m.reset(ri0); m.update(ri) per env step (AFTER spec.step(ri)); summary = m.finish(ri_last)
        -> reference implementation of every `episode_metrics` entry (the Trainer may import it).

Self-check:  python -m rl_utils.rewards.us1549_reward            (runs the env, several minutes)
             python -m rl_utils.rewards.us1549_reward --tables   (prints the overrun partial-credit table)
Formulas are evaluated with eval() on strings from OUR OWN yaml only (never on anything under scenario/ or runs/).

v2 (after training attempt 1, dive hack): see `changes_after_attempt1` in the yaml. The self-check now
  * runs scripted episodes (full nose-down, full nose-up, zero input, 205-kt speed hold) for every variant x fairness x stage and
    asserts dive < zero input, UNDISCOUNTED and DISCOUNTED (gamma 0.998 per decision, action_repeat 2);
  * runs accounting "ladders" (ideal flight of length t, then an uncontrolled / controlled-off-target / ideal-success ending) and
    asserts the return never decreases with flight length, undiscounted and discounted;
  * checks the stage advance rules reject the degenerate policies.
"""
from __future__ import annotations

import ast
import json
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

SPEC_PATH = Path(__file__).with_name("us1549_reward.yaml")
TRAIN_CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "us1549_train.yaml"
STAGES = ("control", "energy", "navigation", "touchdown", "waypoints")   # waypoints = v3 single stage (2026-11-23)
# v3 (human decision 2026-11-23): stages with NO survival bonus. The survival-based invariants (I3: an airborne step is
# never net negative; return strictly increasing with flight length; worst-case airborne flow >= 0) do not apply; they
# are replaced by: I3v3  the uncontrolled-ending penalty exceeds every penalty an episode can accrue up to the env time
# limit AND every positive non-terminal term (so crashing never escapes cost and collecting then crashing never pays);
# I13 a success beats a controlled off-target ending of the same length that collected EVERY waypoint and all progress.
SURVIVAL_FREE = ("waypoints",)
OPS = {">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, "<": lambda a, b: a < b}


def _clip(x, lo, hi):
    return max(lo, min(hi, x))


def _interp(x, xs, ys):
    return float(np.interp(x, xs, ys))


HELPERS = dict(clip=_clip, interp=_interp, exp=math.exp, sqrt=math.sqrt, abs=abs, max=max, min=min, bool=bool, float=float)


def potential_terms(spec: dict, stage: str) -> list[str]:
    """v3.2: ids of the stage's active POTENTIAL terms. They are exempt from the term-dominance rule: their undiscounted
    episode sum is (1 - gamma_shape) x sum|Phi| > 0 whenever Phi < 0 (an accounting artefact of the discounted
    difference), while their DISCOUNTED sum is exactly -w x Phi_0 for every policy, so they cannot be farmed."""
    defs = dict(spec["core"]["terms"])
    for sn in spec["stages"]:
        defs.update(spec["stages"][sn].get("terms", {}))
    return [t for t, w in spec["stages"][stage]["active_weights"].items() if w and defs.get(t, {}).get("type") == "potential"]


def load_spec(path: Path = SPEC_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


class _Expr:
    """A compiled formula with optional sequential `let` bindings."""

    def __init__(self, formula: str, let: dict | None = None):
        self.formula = formula
        self.let = [(k, compile(v, f"<let {k}>", "eval")) for k, v in (let or {}).items()]
        self.code = compile(formula, f"<{formula[:40]}>", "eval")
        self.let_src = dict(let or {})

    def __call__(self, ns: dict):
        loc = dict(ns)
        for k, c in self.let:
            loc[k] = eval(c, {"__builtins__": {}}, loc)
        return eval(self.code, {"__builtins__": {}}, loc)


class RewardSpec:
    def __init__(self, variant: str, stage: str, gamma: float | None = None, spec: dict | None = None):
        assert stage in STAGES, stage
        self.spec = spec or load_spec()
        self.variant, self.stage = variant, stage
        s = self.spec
        self.P = SimpleNamespace(**{k: v["value"] for k, v in s["parameters"].items()})
        self.V = SimpleNamespace(**s["variants"][variant]["params"])
        self.gamma = float(gamma) if gamma is not None else float(self.P.gamma_decision)
        st = s["stages"][stage]
        self.W_T, self.W_Q = st["terminals"]["W_T"], st["terminals"]["W_Q"]
        self.derived = [(k, compile(v, f"<derived {k}>", "eval")) for k, v in s["derived"].items()]
        defs = dict(s["core"]["terms"])
        for sn in STAGES:
            defs.update(s["stages"][sn].get("terms", {}))
        self.terms = []
        for tid, w in st["active_weights"].items():
            d = defs[tid]
            if w == 0.0 or (d.get("applies_to") and variant not in d["applies_to"]):
                continue
            self.terms.append(dict(
                id=tid, type=d["type"], w=float(w), expr=_Expr(d["formula"], d.get("let")),
                active=_Expr(d.get("active_when", "True")), time_neutral=bool(d.get("time_neutral", False)),
                segment=_Expr(d.get("segment", "0")), single_segment=bool(d.get("single_segment", False))))
        vq = s["variants"][variant]["quality"]
        self.q_expr = _Expr(vq["q"], vq["let"])
        self.outcomes = {}
        for name, o in s["variants"][variant]["outcomes"].items():
            self.outcomes[name] = dict(score=_Expr(o["score"], o.get("let")), bonus=o.get("training_bonus"))
        self.prev_phi: dict[str, float] = {}
        self.prev_flap = 0
        self.t_contact: float | None = None          # wrapper memory: time_s of the first contact step
        self.last_derived: dict = {}

    # ------------------------------------------------------------------------------------------------------------
    def _ns(self, ri: dict, with_derived: bool = False) -> dict:
        ns = dict(HELPERS)
        ns.update(ri)
        tc = self.t_contact if self.t_contact is not None else ri.get("time_s")
        ns.update(P=self.P, V=self.V, prev_flap_lever=self.prev_flap, gamma=self.gamma, t_contact_s=tc)
        if with_derived:
            for k, c in self.derived:
                ns[k] = eval(c, {"__builtins__": {}}, ns)
            self.last_derived = {k: ns[k] for k, _ in self.derived}
        return ns

    def reset(self, ri: dict) -> None:
        self.t_contact = None
        self.phi_closed = False
        ns = self._ns(ri)
        self.prev_flap = ri["flap_lever"]
        self.prev_phi = {t["id"]: float(t["expr"](ns)) for t in self.terms if t["type"] == "potential"}
        # v2.3 progress terms: (previous closeness, previous segment)
        self.prev_prog = {t["id"]: (float(t["expr"](ns)), t["segment"](ns)) for t in self.terms if t["type"] == "progress"}
        # review v2.3 A1: units gained so far and the maximum an episode can gain (1 - C0 in the first segment, plus the
        # nominal second segment 1 - C(P.close_seg2_start_m)); a SUCCESS is settled up to that maximum
        self.prog_gain = {tid: 0.0 for tid in self.prev_prog}
        self.prog_max = {}
        for t in self.terms:
            if t["type"] == "progress" and t["single_segment"]:
                self.prog_max[t["id"]] = 1.0 - self.prev_prog[t["id"]][0]      # v3 route_progress: C = 1 at the end
            elif t["type"] == "progress":
                c2 = float(t["expr"](dict(ns, aim_d3_m=self.P.close_seg2_start_m)))
                self.prog_max[t["id"]] = (1.0 - self.prev_prog[t["id"]][0]) + (1.0 - c2)
        self.prog_settled = False

    def step(self, ri: dict) -> tuple[float, dict]:
        if ri["touchdown"] and self.t_contact is None:
            self.t_contact = ri["time_s"]
        ns = self._ns(ri, with_derived=True)
        scale = ri["dt_s"] / self.P.T_nom_s
        tau, unc = ns["tau"], ns["uncontrolled"]
        parts: dict[str, float] = {}
        for t in self.terms:
            tid, w, typ = t["id"], t["w"], t["type"]
            if typ == "bonus" and ri["time_s"] > self.P.survival_cap_s:
                parts[tid] = 0.0                    # v2.1 (A1): no positive per-second pay after the survival cap
            elif typ in ("penalty", "bonus"):
                parts[tid] = w * scale * float(t["expr"](ns)) if t["active"](ns) else 0.0
            elif typ == "event":
                parts[tid] = w * float(t["expr"](ns)) if t["active"](ns) else 0.0
            elif typ == "potential":
                # v2.1 (review): Phi(terminal) = 0. On the first contact step (or the outcome step if there is no contact)
                # the remaining potential is settled: w * (0 - Phi_prev). Total discounted shaping is then -w*Phi_0 for
                # EVERY policy (Ng et al. 1999), so shaping guides learning but cannot make ending earlier or later pay.
                # (v2 froze Phi at contact instead; with gamma_shape < 1 a constant negative Phi then paid (1-gamma)|Phi|
                # per step, so a long off-target flight out-earned an earlier success.)
                if self.phi_closed:
                    parts[tid] = 0.0
                elif ri["touchdown"] or ri["outcome"] is not None:
                    parts[tid] = w * (0.0 - self.prev_phi[tid])
                    self.prev_phi[tid] = 0.0
                else:
                    phi = float(t["expr"](ns))
                    parts[tid] = w * (self.P.gamma_shape * phi - self.prev_phi[tid])
                    self.prev_phi[tid] = phi
            elif typ == "progress":
                # v2.3: NON-cancelling progress, w * (C_t - C_{t-1}) with NO settlement at contact. The episode total is
                # w * sum over segments of (C_end - C_start): ending closer to the aim keeps the reward, flying away
                # gives it back, circling nets zero. When the segment changes (FAP passed -> touchdown point) the step
                # pays 0 and the new segment's closeness becomes the baseline. Closed at the first contact / outcome.
                # review v2.3 A1: a controlled SUCCESS settles the term to its maximum (w * (max - gained)), so a
                # success that made little progress toward the goal aim (e.g. hudson upriver, a non-goal runway) can
                # never lose to an off-target contact that collected all of it. Paid once, on the outcome step.
                # review v2.3 round 2 (A3, low): every CONTROLLED outcome with a positive score (overrun, hard landing) is
                # settled in proportion to that score, so the training ranking follows the results-matrix score.
                if ri["outcome"] is not None and not unc and not self.prog_settled:
                    sc = 1.0 if ri["outcome"] == "success" else max(self._score_q(ri, ns)[0], 0.0)
                    parts[tid] = w * sc * max(self.prog_max[tid] - self.prog_gain[tid], 0.0)
                elif self.phi_closed or ri["touchdown"] or ri["outcome"] is not None:
                    parts[tid] = 0.0
                else:
                    c, seg = float(t["expr"](ns)), t["segment"](ns)
                    c_prev, seg_prev = self.prev_prog[tid]
                    du = (c - c_prev) if seg == seg_prev else 0.0
                    parts[tid] = w * du
                    self.prog_gain[tid] += du
                    self.prev_prog[tid] = (c, seg)
            elif typ == "terminal":
                v = w * float(t["expr"](ns)) if ri["outcome"] is not None else 0.0
                parts[tid] = v * tau if t["time_neutral"] else v
        if ri["touchdown"] or ri["outcome"] is not None:
            self.phi_closed = True
        if ri["outcome"] is not None:
            self.prog_settled = True
        if ri["outcome"] is not None:
            sc, q = self._score_q(ri, ns)
            gate = 1.0 - unc                         # no positive outcome pay for an uncontrolled ending
            parts["terminal_score"] = self.W_T * sc * tau * gate
            parts["terminal_quality_bonus"] = self.W_Q * q * tau * gate if (ri["outcome"] == "success") else 0.0
        self.prev_flap = ri["flap_lever"]
        total = float(sum(parts.values()))
        return total, parts

    def _score_q(self, ri: dict, ns: dict) -> tuple[float, float]:
        out = ri["outcome"]
        q = 0.0
        if out in ("success", "hard_landing") and ri.get("td_sink_rate_fpm") is not None:
            q = float(self.q_expr(ns))
        ns2 = dict(ns, q=q)
        sc = float(self.outcomes[out]["score"](ns2)) if out in self.outcomes else 0.0
        return sc, q

    def reported_score(self, ri: dict) -> float:
        """Outcome score with NO shaping and no stage weights: the number for the 3x2 results matrix."""
        return self._score_q(ri, self._ns(ri))[0]


# ----------------------------------------------------------------------------------------------------------------------
# per-episode metrics (reference implementation of the yaml `episode_metrics`)
# ----------------------------------------------------------------------------------------------------------------------
class EpisodeMetrics:
    """Call reset(ri0) after env.reset(); update(ri) on every env step AFTER RewardSpec.step(ri) (it reads the derived
    `uncontrolled` of that step); finish(ri_last) on the outcome step. Returns the dict the stage rules are evaluated on."""

    def __init__(self, rs: RewardSpec):
        self.rs, self.P = rs, rs.P

    def reset(self, ri: dict) -> None:
        self.t0 = float(ri["time_s"])
        self.last_air_t = self.t0
        self.n_air = self.n_aoa_ok = self.n_bank_ok = 0
        self.max_nz, self.max_cas = -math.inf, -math.inf
        self.n_band_elig = self.n_band = 0
        self.t: list[float] = []
        self.e: list[float] = []

    def update(self, ri: dict) -> None:
        if not ri["touchdown"] and not ri["on_ground"]:
            self.last_air_t = float(ri["time_s"])
            self.n_air += 1
            self.n_aoa_ok += ri["aoa_deg"] <= ri["alpha_prot_deg"]
            self.n_bank_ok += abs(ri["roll_deg"]) <= 45.0
            self.max_nz = max(self.max_nz, ri["nz_g"])
            self.max_cas = max(self.max_cas, ri["airspeed_kcas"])
        if ri["flap_lever"] == 0 and ri["alt_agl_ft"] > 600.0:
            self.n_band_elig += 1
            self.n_band += abs(ri["airspeed_kcas"] - self.P.v_glide_kcas) <= self.P.v_glide_halfwidth
        if 60.0 <= ri["time_s"] <= 150.0:
            self.t.append(ri["time_s"])
            self.e.append(ri["alt_msl_ft"] + (ri["airspeed_kcas"] * 1.68781) ** 2 / (2 * 32.174))

    def finish(self, ri: dict) -> dict:
        P = self.P
        unc = float(self.rs.last_derived["uncontrolled"])
        controlled = 1.0 - unc
        flight = self.last_air_t - self.t0
        if self.rs.V.target_type == "water":
            arrived = bool(ri.get("td_in_water_region"))
        else:
            arrived = ri.get("td_runway") is not None
        sink = None
        if len(self.t) >= 20 and self.t[-1] - self.t[0] >= 30.0:
            sink = float(-np.polyfit(self.t, self.e, 1)[0] * 60.0)
        frac = lambda a, b: (a / b) if b else None  # noqa: E731
        return {
            "loc_free_rate": float(ri.get("outcome_reason") not in P.loc_reasons),
            "controlled_contact_rate": controlled,
            "controlled_arrival_rate": float(arrived and controlled == 1.0),
            "flight_time_s": flight,
            "full_flight_rate": float(ri.get("outcome_reason") not in P.loc_reasons and flight >= P.min_flight_s),
            "max_cas_kt": self.max_cas if self.n_air else None,
            "frac_time_aoa_below_prot": frac(self.n_aoa_ok, self.n_air),
            "frac_time_bank_le_45": frac(self.n_bank_ok, self.n_air),
            "max_nz_g": self.max_nz if self.n_air else None,
            "frac_glide_time_in_band": frac(self.n_band, self.n_band_elig),
            "mean_energy_sink_fpm_t60_150": sink,
            "target_area_contact_rate": float(arrived),
            "success_rate": float(ri.get("outcome") == "success"),
            "wp_captured_frac": (ri["wp_captured_total"] / max(ri["wp_capturable"], 1)) if "wp_capturable" in ri else None,
            "wp_passed_frac": (ri["wp_passed_total"] / max(ri["wp_capturable"], 1)) if "wp_capturable" in ri else None,
            "length_s": float(ri["time_s"]),
        }


MIN_DEFINED_FRAC = 0.95   # v2.1 (review A6): a rule fails when fewer than 95 % of the episodes define its metric


def check_rules(rules: list[dict], eps: list[dict]) -> tuple[bool, list[dict]]:
    """Same logic as rl_utils/train.py::check_criteria: mean (or p95 when stat == 'p95') over the episodes that define the
    metric; the rule FAILS if fewer than MIN_DEFINED_FRAC of the episodes define it (undefined never silently passes)."""
    detail = []
    for r in rules:
        vals = [e.get(r["metric"]) for e in eps if e.get(r["metric"]) is not None]
        defined = len(vals) / len(eps) if eps else 0.0
        v = None if not vals else (float(np.percentile(vals, 95)) if r.get("stat") == "p95" else float(np.mean(vals)))
        ok = v is not None and defined >= MIN_DEFINED_FRAC and OPS[r["op"]](v, r["value"])
        detail.append(dict(metric=r["metric"], value=v, op=r["op"], target=r["value"], ok=bool(ok)))
    return bool(rules) and all(d["ok"] for d in detail), detail


# ----------------------------------------------------------------------------------------------------------------------
# static checks
# ----------------------------------------------------------------------------------------------------------------------
def _names_in(expr: str, let: dict | None) -> set[str]:
    bound = set((let or {}).keys())
    names = set()
    for src in [expr, *(let or {}).values()]:
        for n in ast.walk(ast.parse(src, mode="eval")):
            if isinstance(n, ast.Name):
                names.add(n.id)
    return names - bound


def _static_checks(spec: dict, ri_keys: set[str]) -> list[str]:
    errs = []
    derived_names = set(spec["derived"].keys())
    allowed = set(HELPERS) | {"P", "V", "prev_flap_lever", "gamma", "q", "t_contact_s", "True", "False", "None"} | derived_names
    defs = dict(spec["core"]["terms"])
    for sn in STAGES:
        defs.update(spec["stages"][sn].get("terms", {}))
    exprs = []   # (label, formula, let, variants it applies to)
    all_v = list(spec["variants"])
    for tid, d in defs.items():
        av = d.get("applies_to") or all_v
        exprs.append((tid, d["formula"], d.get("let"), av))
        exprs.append((tid + ".active_when", d.get("active_when", "True"), None, av))
        if "segment" in d:
            exprs.append((tid + ".segment", d["segment"], None, av))
    for dn, dsrc in spec["derived"].items():
        exprs.append(("derived." + dn, dsrc, None, all_v))
    for vn, v in spec["variants"].items():
        exprs.append((vn + ".q", v["quality"]["q"], v["quality"]["let"], [vn]))
        for on, o in v["outcomes"].items():
            exprs.append((f"{vn}.{on}", o["score"], o.get("let"), [vn]))
    declared = set(spec["inputs"].keys())
    for name, e, let, av in exprs:
        for n in _names_in(e, let) - allowed:
            if n not in ri_keys:
                errs.append(f"{name}: unknown name {n!r} (not in env reward_inputs)")
            if n not in declared:
                errs.append(f"{name}: input {n!r} used but not documented under `inputs`")
        for src in [e, *(let or {}).values()]:
            for m in re.finditer(r"\bP\.(\w+)", src):
                if m.group(1) not in spec["parameters"]:
                    errs.append(f"{name}: P.{m.group(1)} undefined")
            for vn in av:
                for m in re.finditer(r"\bV\.(\w+)", src):
                    if m.group(1) not in spec["variants"][vn]["params"]:
                        errs.append(f"{name}: V.{m.group(1)} undefined in variant {vn}")
    for sn in STAGES:
        for tid in spec["stages"][sn]["active_weights"]:
            if tid not in defs:
                errs.append(f"stage {sn}: active term {tid!r} has no definition")
        # every advance rule must name a metric that is defined under episode_metrics
        for r in spec["stages"][sn]["advance_when"].get("all", []):
            if r["metric"] not in spec["episode_metrics"]:
                errs.append(f"stage {sn}: advance rule metric {r['metric']!r} not defined under episode_metrics")
        for r in (spec["stages"][sn]["advance_when"].get("confirm_eval") or {}).get("all_seeds", []):
            if r["metric"] not in spec["episode_metrics"]:
                errs.append(f"stage {sn}: confirm_eval metric {r['metric']!r} not defined under episode_metrics")
    for k in spec["inputs"]:
        if k not in ri_keys:
            errs.append(f"inputs: documented key {k!r} not in env reward_inputs")
    return errs


def _consistency_checks(spec: dict) -> list[str]:
    """Discount / action-repeat constants in the spec must equal the trainer's, otherwise the time-neutral terminals and the
    discount-consistent potentials are silently wrong."""
    errs = []
    P = {k: v["value"] for k, v in spec["parameters"].items()}
    cfg = yaml.safe_load(TRAIN_CFG_PATH.read_text(encoding="utf-8"))
    if abs(float(cfg["ppo"]["gamma"]) - P["gamma_decision"]) > 1e-12:
        errs.append(f"P.gamma_decision {P['gamma_decision']} != trainer ppo.gamma {cfg['ppo']['gamma']}")
    if int(cfg["control"]["action_repeat"]) != int(P["action_repeat"]):
        errs.append(f"P.action_repeat {P['action_repeat']} != trainer control.action_repeat {cfg['control']['action_repeat']}")
    if abs(P["gamma_shape"] - P["gamma_decision"] ** (1.0 / P["action_repeat"])) > 1e-6:
        errs.append(f"P.gamma_shape {P['gamma_shape']} != gamma_decision^(1/action_repeat) = {P['gamma_decision'] ** (1.0 / P['action_repeat']):.7f}")
    if abs(P["decision_dt_s"] - 0.1 * P["action_repeat"]) > 1e-12:
        errs.append("P.decision_dt_s != 0.1 s * action_repeat")
    return errs


def overrun_table(spec: dict | None = None):
    spec = spec or load_spec()
    r = RewardSpec("lga", "touchdown", spec=spec)
    speeds = [0, 10, 20, 30, 40, 60, 80, 100]
    dists = [0, 25, 50, 100, 200, 400, 600]
    rows = []
    for v in speeds:
        row = []
        for d in dists:
            ri = dict(outcome="overrun", exit_speed_kt=float(v), groundspeed_kt=float(v), overrun_distance_m=float(d),
                      terminal_info={"overrun_kind": "end"}, touchdown=True)
            row.append(r.reported_score(ri))
        rows.append(row)
    return speeds, dists, rows


def _synthetic_terminal_checks(spec: dict) -> list[str]:
    errs = []
    for vn in ("hudson", "lga", "teb"):
        r = RewardSpec(vn, "touchdown", spec=spec)
        base = dict(touchdown=True, gear_pos=0.0 if vn == "hudson" else 1.0, td_lateral_m=2.0, terminal_info={}, exit_speed_kt=None,
                    groundspeed_kt=0.0, overrun_distance_m=0.0)
        good = dict(base, outcome="success", td_sink_rate_fpm=210.0 if vn == "hudson" else 360.0, td_pitch_deg=10.0, td_roll_deg=0.5,
                    td_airspeed_kcas=118.0)
        ok = r.reported_score(good)
        if ok != 1.0:
            errs.append(f"{vn}: success score {ok} != 1.0")
        hard = dict(good, outcome="hard_landing", td_sink_rate_fpm=700.0 if vn == "hudson" else 800.0)
        hs = r.reported_score(hard)
        if not (0.0 <= hs <= 0.4):
            errs.append(f"{vn}: hard_landing score {hs} outside [0,0.4]")
        if r.reported_score(dict(base, outcome="crash")) != 0.0:
            errs.append(f"{vn}: crash score != 0")
        qs = []
        for s in (100, 210, 400, 750, 1200, 1600):
            q = r._score_q(dict(good, td_sink_rate_fpm=float(s)), r._ns(dict(good, td_sink_rate_fpm=float(s))))[1]
            qs.append(q)
        if any(b > a + 1e-12 for a, b in zip(qs, qs[1:])):
            errs.append(f"{vn}: quality not monotone in sink rate: {qs}")
    sp, di, rows = overrun_table(spec)
    a = np.array(rows)
    if not (np.all(np.diff(a, axis=0) <= 1e-12) and np.all(np.diff(a, axis=1) <= 1e-12)):
        errs.append("overrun score not monotone non-increasing in speed/distance")
    if a.max() > 0.9 + 1e-12:
        errs.append("overrun score exceeds cap 0.9")
    return errs


def _budget_checks(spec: dict) -> list[str]:
    """Static weight-budget invariants."""
    errs = []
    defs = dict(spec["core"]["terms"])
    for sn in STAGES:
        defs.update(spec["stages"][sn].get("terms", {}))
    for sn in STAGES:
        st = spec["stages"][sn]
        aw = st["active_weights"]
        pen = sum(-w for k, w in aw.items() if defs[k]["type"] == "penalty")
        surv = aw.get("survival", 0.0)
        if sn in SURVIVAL_FREE:
            C = -aw.get("uncontrolled_ending_penalty", 0.0)
            P_ = {k: v["value"] for k, v in spec["parameters"].items()}
            pos = sum(w for k, w in aw.items() if defs[k]["type"] in ("event", "progress", "bonus", "potential") and w > 0)
            if not (C > pen * 450.0 / P_["T_nom_s"] and C > pos):
                errs.append(f"{sn}: [I3v3] uncontrolled penalty {C} must exceed max envelope cost {pen * 450.0 / P_['T_nom_s']:.2f} "
                            f"and the positive non-terminal total {pos}")
        elif not surv >= pen - 1e-12:
            errs.append(f"{sn}: survival weight {surv} < sum of time-scaled penalty weights {pen} (airborne step could be negative)")
        pot = sum(abs(w) for k, w in aw.items() if defs[k]["type"] == "potential")
        pot += sum(abs(w) * float(defs[k].get("max_total_per_weight", 1.0)) for k, w in aw.items() if defs[k]["type"] == "progress")
        C = -aw.get("uncontrolled_ending_penalty", 0.0)
        if not C >= max(spec["parameters"]["C_min"]["value"], pot) - 1e-12:
            errs.append(f"{sn}: uncontrolled penalty {C} < max(C_min, sum|w_potential|={pot})")
        pos_terms = [k for k, w in aw.items() if defs[k]["type"] == "terminal" and w > 0 and not defs[k].get("time_neutral")]
        if pos_terms:
            errs.append(f"{sn}: positive terminal(s) {pos_terms} are not time_neutral")
    # shaping can never out-pay a success at equal flight time
    for sn in ("navigation", "touchdown", "waypoints"):
        st = spec["stages"][sn]
        # v2.4: every potential and every per-time bonus except survival (paired with the penalties by I3; the
        # flight-length trade-off it creates is checked by I11), not a fixed list, so a newly enabled bonus is counted.
        cap = spec["parameters"]["survival_cap_s"]["value"] / spec["parameters"]["T_nom_s"]["value"]   # review A: a
        # per-time bonus pays up to w x cap/T_nom before the survival cap, not w
        gain = sum(abs(w) for k, w in st["active_weights"].items() if defs[k]["type"] == "potential")
        gain += sum(abs(w) * cap for k, w in st["active_weights"].items() if defs[k]["type"] == "bonus" and k != "survival")
        gain += sum(abs(w) * float(defs[k].get("max_total_per_weight", 1.0)) for k, w in st["active_weights"].items()
                    if defs[k]["type"] == "progress")
        gain += sum(w for k, w in st["active_weights"].items() if defs[k]["type"] == "event" and w > 0)   # v3 captures
        floor = st["terminals"]["W_T"] + st["active_weights"].get("target_reached_terminal", 0.0)
        if not gain < floor:
            errs.append(f"{sn}: max non-terminal gain {gain} >= min success terminal {floor}")
    return errs


# ----------------------------------------------------------------------------------------------------------------------
# accounting checks on synthetic (ideal-flight) episodes
# ----------------------------------------------------------------------------------------------------------------------
def _ideal_air_ri(tpl: dict, t: float) -> dict:
    ri = dict(tpl)
    ri.update(time_s=t, touchdown=False, on_ground=False, outcome=None, outcome_reason=None, terminal_info=None,
              aoa_deg=5.5, roll_deg=0.0, nz_g=1.0, airspeed_kcas=205.0, roll_rate_dps=0.0, pitch_rate_dps=0.0, sideslip_deg=0.0,
              flap_lever=0, action_delta=[0.0, 0.0, 0.0, 0.0], td_sink_rate_fpm=None, td_roll_deg=None, td_pitch_deg=None,
              td_airspeed_kcas=None, td_in_water_region=None, td_runway=None, td_lateral_m=None)
    return ri


def _ending_ri(tpl: dict, vn: str, t: float, kind: str) -> dict:
    ri = _ideal_air_ri(tpl, t)
    if kind == "uncontrolled":
        ri.update(outcome="crash", outcome_reason="structural_overload", terminal_info={"reason": "structural_overload"})
        return ri
    water = vn == "hudson"
    if kind == "controlled_off_target":
        ri.update(touchdown=True, outcome="crash", outcome_reason="contact_outside_water_region" if water else "contact_off_runway",
                  td_sink_rate_fpm=800.0, td_roll_deg=0.0, td_pitch_deg=5.0, td_airspeed_kcas=150.0, td_in_water_region=False,
                  td_runway=None, terminal_info={"reason": "off_target"})
        return ri
    assert kind == "success"
    ri.update(touchdown=True, outcome="success", outcome_reason="ditching_within_limits" if water else "stopped_on_runway",
              td_sink_rate_fpm=210.0 if water else 360.0, td_roll_deg=0.5, td_pitch_deg=10.0, td_airspeed_kcas=118.0,
              td_in_water_region=water, td_runway=None if water else "13", td_lateral_m=2.0, gear_pos=0.0 if water else 1.0,
              exit_speed_kt=None, groundspeed_kt=0.0, overrun_distance_m=0.0, terminal_info={"overrun_kind": None})
    return ri


def _aim_profile(d0: float, t_fap: float, t_end: float, d_end: float, seg2_start: float):
    """aim(t) -> (aim_d3_m, goal_phase): straight-line approach to the FAP by t_fap, latch, then to d_end at t_end."""
    def f(t: float):
        if t < t_fap:
            return d0 * (1.0 - t / t_fap), 0
        u = min((t - t_fap) / max(t_end - t_fap, 1e-9), 1.0)
        return seg2_start + (d_end - seg2_start) * u, 1
    return f


def _ladder_return(spec: dict, vn: str, stage: str, tpl: dict, t_end: float, kind: str, gamma: float, K: int,
                   rollout_s: float = 0.0, aim=None, route_full: bool = False) -> tuple[float, float]:
    """Return (undiscounted, discounted) for ideal flight until t_end followed by `kind` ending. The agent acts every K env steps.
    rollout_s > 0 (runway success): contact at t_end, then rollout_s on the ground, and the outcome is paid at its end."""
    rs = RewardSpec(vn, stage, spec=spec)
    n_wp = max(int(tpl.get("wp_capturable", 1)), 1)
    R0 = float(tpl.get("route_start_remaining_m", 1.0))
    L0 = float(tpl.get("route_track_len_m", R0))      # v3.2: on-track progress normaliser
    def A(ri, t):
        if aim is not None:
            d, ph = aim(min(t, t_end))
            ri.update(aim_d3_m=d, goal_phase=ph)
        if route_full:   # review A #5: fly the WHOLE route, capturing every waypoint (evenly spaced) by t_end
            f = min(t / t_end, 1.0)
            ncap = int(math.floor(f * n_wp + 1e-9)) - int(math.floor(max(t - 0.1, 0.0) / t_end * n_wp + 1e-9))
            ri.update(route_remaining_m=R0 * (1.0 - f), wp_captured_now=ncap, wp_capture_credit_now=float(ncap),   # on the route: credit 1
                      route_track_len_m=L0, route_credit_m=L0 * f, wp_miss_norm=0.0, wp_xtk_m=0.0, wp_dh_ft=0.0)
        else:
            ri.update(route_remaining_m=R0, wp_captured_now=0, wp_capture_credit_now=0.0,
                      route_track_len_m=L0, route_credit_m=0.0, wp_miss_norm=0.0, wp_xtk_m=0.0, wp_dh_ft=0.0)
        return ri
    rs.reset(A(_ideal_air_ri(tpl, 0.0), 0.0))
    n_c = int(round(t_end / 0.1))
    n = n_c + int(round(rollout_s / 0.1))
    und = dis = 0.0
    for k in range(1, n + 1):
        t = k * 0.1
        if k < n_c:
            ri = _ideal_air_ri(tpl, t)
        elif k < n:     # on the runway, rolling out: contact recorded, no outcome yet
            ri = _ending_ri(tpl, vn, t, kind)
            ri.update(on_ground=True, outcome=None, outcome_reason=None, terminal_info=None)
        else:
            ri = _ending_ri(tpl, vn, t, kind)
        r, _ = rs.step(A(ri, t))
        und += r
        dis += gamma ** ((k - 1) // K) * r
    return und, dis


def _ladder_checks(spec: dict, tpl_by_variant: dict, verbose: bool) -> list[str]:
    errs = []
    P = {k: v["value"] for k, v in spec["parameters"].items()}
    gamma, K = P["gamma_decision"], int(P["action_repeat"])
    grid = [10.0, 30.0, 60.0, 100.0, 150.0, 200.0, P["T_nom_s"]]
    for vn, tpl in tpl_by_variant.items():
        for stage in STAGES:
            for kind in ("uncontrolled", "controlled_off_target", "success"):
                if stage in SURVIVAL_FREE:
                    continue                       # no survival flow by design: only the ordering below applies
                if kind == "success" and stage in ("control",):
                    pass                           # still evaluated: stage 1 pays nothing for success, so it must be flat-or-up too
                und, dis = zip(*[_ladder_return(spec, vn, stage, tpl, t, kind, gamma, K) for t in grid])
                for name, seq in (("undiscounted", und), ("discounted", dis)):
                    d = np.diff(seq)
                    if np.any(d <= 1e-12):
                        errs.append(f"{vn}/{stage}/{kind}: {name} return NOT strictly increasing with flight length {np.round(seq, 4).tolist()}")
                if verbose and vn == "hudson":
                    print(f"   ladder {vn}/{stage:10s}/{kind:22s} disc: " + " ".join(f"{x:7.3f}" for x in dis))
            # an uncontrolled ending must be strictly worse than ANY controlled-off-target ending of the same length
            for t in grid:
                if stage in SURVIVAL_FREE:     # I13: success beats a controlled off-target ending of the same length
                    # both fly the whole route and capture every waypoint (review A #5: the template must move)
                    sc_ = _ladder_return(spec, vn, stage, tpl, t, "success", gamma, K, route_full=True)
                    c_ = _ladder_return(spec, vn, stage, tpl, t, "controlled_off_target", gamma, K, route_full=True)
                    u_ = _ladder_return(spec, vn, stage, tpl, t, "uncontrolled", gamma, K, route_full=True)
                    if not (sc_[0] > c_[0] > u_[0] and sc_[1] > c_[1] > u_[1]):
                        errs.append(f"[I13] {vn}/{stage}: full-route success > off-target > crash violated at t={t} "
                                    f"({sc_} / {c_} / {u_})")
                u = _ladder_return(spec, vn, stage, tpl, t, "uncontrolled", gamma, K)
                c = _ladder_return(spec, vn, stage, tpl, t, "controlled_off_target", gamma, K)
                if not (u[0] < c[0] and u[1] < c[1]):
                    errs.append(f"{vn}/{stage}: uncontrolled ending at t={t} not worse than controlled off-target ({u} vs {c})")
    return errs


def _cross_length_checks(spec: dict, tpl_by_variant: dict, verbose: bool) -> list[str]:
    """[I11] (review A3/A1): a success beats a later controlled off-target contact; nothing after the survival cap pays more."""
    errs = []
    P = {k: v["value"] for k, v in spec["parameters"].items()}
    gamma, K, cap = P["gamma_decision"], int(P["action_repeat"]), P["survival_cap_s"]
    for vn, tpl in tpl_by_variant.items():
        roll = 0.0 if vn == "hudson" else 20.0
        for stage in ("navigation", "touchdown"):
            for t in (60.0, 100.0, 150.0, P["T_nom_s"]):
                s_ = _ladder_return(spec, vn, stage, tpl, t, "success", gamma, K, rollout_s=roll)
                for T in sorted({min(t + 10.0, cap), 205.0, cap}):
                    if T <= t:
                        continue
                    o = _ladder_return(spec, vn, stage, tpl, T, "controlled_off_target", gamma, K)
                    # Required on the DISCOUNTED return (what PPO optimises at gamma_decision). Undiscounted, tau pays an
                    # early success less face value by design (time-neutral only under the discount), so it is reported only.
                    if not s_[1] > o[1]:
                        errs.append(f"{vn}/{stage}: success at {t:.0f}s (+{roll:.0f}s rollout) {np.round(s_, 3).tolist()} "
                                    f"does not beat off-target at {T:.0f}s {np.round(o, 3).tolist()}")
                if verbose and vn != "hudson" and t in (60.0, 100.0):
                    o = _ladder_return(spec, vn, stage, tpl, cap, "controlled_off_target", gamma, K)
                    print(f"   cross {vn}/{stage:10s} success@{t:.0f}s {s_[1]:.3f} vs off-target@{cap:.0f}s {o[1]:.3f} (discounted)")
        for stage in STAGES:
            if stage in SURVIVAL_FREE:
                continue
            for kind in ("uncontrolled", "controlled_off_target"):
                at_cap = _ladder_return(spec, vn, stage, tpl, cap, kind, gamma, K)
                for T in (cap + 60.0, 450.0):
                    late = _ladder_return(spec, vn, stage, tpl, T, kind, gamma, K)
                    if late[1] > at_cap[1] + 1e-6:     # discounted (see I11); undiscounted potentials are not invariant
                        errs.append(f"{vn}/{stage}/{kind}: ending at {T:.0f}s {late} beats ending at the survival cap {at_cap}")
    return errs


def _progress_checks(spec: dict, tpl_by_variant: dict, verbose: bool) -> list[str]:
    """[I12] (review v2.3 A1-A3) the progress term with a MOVING aim, on the DISCOUNTED return:
    (a) a success that made NO progress beats a controlled off-target contact 50 m from the touchdown point after a full
        FAP approach, at any later time;  (b) an uncontrolled ending right at the aim (full progress) is worse than a
        controlled off-target ending with NO progress, for the same or any later contact time (up to the survival cap)."""
    errs = []
    P = {k: v["value"] for k, v in spec["parameters"].items()}
    gamma, K, cap = P["gamma_decision"], int(P["action_repeat"]), P["survival_cap_s"]
    seg2 = P["close_seg2_start_m"]
    for vn, tpl in tpl_by_variant.items():
        d0 = float(tpl["aim_d3_m"])
        roll = 0.0 if vn == "hudson" else 20.0
        for stage in ("navigation", "touchdown"):
            for t in (60.0, 100.0, 150.0):
                s_ = _ladder_return(spec, vn, stage, tpl, t, "success", gamma, K, rollout_s=roll)          # aim never moves
                for T in sorted({t + 10.0, 205.0, cap}):
                    o = _ladder_return(spec, vn, stage, tpl, T, "controlled_off_target", gamma, K,
                                       aim=_aim_profile(d0, max(T - 60.0, 5.0), T, 50.0, seg2))
                    if not s_[1] > o[1]:
                        errs.append(f"[I12a] {vn}/{stage}: no-progress success at {t:.0f}s {s_[1]:.3f} <= full-progress "
                                    f"off-target at {T:.0f}s {o[1]:.3f} (discounted)")
            worst = math.inf
            for T in (60.0, 100.0, 150.0, 205.0):
                u = _ladder_return(spec, vn, stage, tpl, T, "uncontrolled", gamma, K,
                                   aim=_aim_profile(d0, max(T - 40.0, 5.0), T, 0.0, seg2))
                for T2 in sorted({T, 205.0, cap}):
                    if T2 < T:
                        continue
                    c = _ladder_return(spec, vn, stage, tpl, T2, "controlled_off_target", gamma, K)        # no progress
                    worst = min(worst, c[1] - u[1])
                    if not u[1] < c[1]:
                        errs.append(f"[I12b] {vn}/{stage}: uncontrolled at the aim at {T:.0f}s {u[1]:.3f} >= no-progress "
                                    f"controlled off-target at {T2:.0f}s {c[1]:.3f} (discounted)")
            if verbose:
                print(f"   progress {vn}/{stage:10s} I12b worst margin (controlled far - crash at aim, discounted) {worst:+.3f}")
    return errs


def _worst_case_flow_checks(spec: dict, tpl_by_variant: dict) -> list[str]:
    """Airborne time-scaled terms (survival + bonuses + penalties) must never sum below 0, even with every penalty saturated."""
    errs = []
    for vn, tpl in tpl_by_variant.items():
        for stage in STAGES:
            if stage in SURVIVAL_FREE:
                continue                           # no survival bonus by design (v3); I3v3 bounds the envelope cost
            rs = RewardSpec(vn, stage, spec=spec)
            rs.reset(_ideal_air_ri(tpl, 0.0))
            ri = _ideal_air_ri(tpl, 1.0)
            ri.update(aoa_deg=ri["alpha_max_deg"] + 5.0, roll_deg=70.0, nz_g=3.5, airspeed_kcas=370.0, roll_rate_dps=90.0,
                      pitch_rate_dps=40.0, sideslip_deg=25.0, action_delta=[2.0, 2.0, 0.0, 2.0])
            _, parts = rs.step(ri)
            flow = sum(v for k, v in parts.items() if rs_term_type(rs, k) in ("penalty", "bonus"))
            if flow < -1e-12:
                errs.append(f"{vn}/{stage}: worst-case airborne time-scaled flow {flow:.6f} < 0 ({parts})")
    return errs


def rs_term_type(rs: RewardSpec, tid: str) -> str | None:
    for t in rs.terms:
        if t["id"] == tid:
            return t["type"]
    return None


# ----------------------------------------------------------------------------------------------------------------------
# scripted episodes in the real env
# ----------------------------------------------------------------------------------------------------------------------
SCRIPTED = {
    "dive": lambda s: np.array([-1.0, 0.0, 0.0], dtype=np.float32),
    "nose_up": lambda s: np.array([1.0, 0.0, 0.0], dtype=np.float32),
    "zero": lambda s: np.zeros(3, dtype=np.float32),
    "speed_hold_205": lambda s: np.array([_clip(0.008 * (s["airspeed_kcas"] - 205.0), -1, 1), 0.0, 0.0], dtype=np.float32),
}


def run_scripted(spec: dict, variant: str, fairness: str, policy: str, stages=STAGES) -> dict:
    from rl_utils.envs.us1549_env import Env

    P = {k: v["value"] for k, v in spec["parameters"].items()}
    gamma, K = P["gamma_decision"], int(P["action_repeat"])
    env = Env(variant, fairness, seed=0, control_mode="sidestick")   # scripted STICK pilots
    obs, info = env.reset(seed=0, options={"eval_mode": True})
    specs = {st: RewardSpec(variant, st, spec=spec) for st in stages}
    mets = {st: EpisodeMetrics(sp) for st, sp in specs.items()}
    for st in stages:
        specs[st].reset(info["reward_inputs"])
        mets[st].reset(info["reward_inputs"])
    und = {st: 0.0 for st in stages}
    dis = {st: 0.0 for st in stages}
    terms = {st: {} for st in stages}
    fn = SCRIPTED[policy]
    k = 0
    while True:
        a = fn(info["state"])
        obs, _, term, trunc, info = env.step(a)
        ri = info["reward_inputs"]
        for st in stages:
            r, parts = specs[st].step(ri)
            mets[st].update(ri)
            if not math.isfinite(r) or any(not math.isfinite(v) for v in parts.values()):
                raise AssertionError(f"non-finite reward {variant}/{st}/{policy}: {parts}")
            und[st] += r
            dis[st] += gamma ** (k // K) * r
            for kk, v in parts.items():
                terms[st][kk] = terms[st].get(kk, 0.0) + v
        k += 1
        if term or trunc:
            break
    td = (ri.get("terminal_info") or {}).get("touchdown") or {}
    return dict(variant=variant, fairness=fairness, policy=policy, steps=k, t_end=ri["time_s"], outcome=info["outcome"],
                reason=ri["outcome_reason"], td_sink=td.get("sink_rate_fpm"), und=und, dis=dis, terms=terms,
                metrics={st: mets[st].finish(ri) for st in stages}, uncontrolled=specs[stages[0]].last_derived["uncontrolled"])


def _env_checks(spec: dict, verbose: bool = True, fairness_list=("nodelay", "delay35")) -> list[str]:
    from rl_utils.envs.us1549_env import Env

    errs = []
    tpl = {}
    for vn in ("hudson", "lga", "teb"):
        env = Env(vn, "nodelay", seed=0)
        obs, info = env.reset(seed=0, options={"eval_mode": True})
        ri_keys = set(info["reward_inputs"].keys())
        tpl[vn] = dict(info["reward_inputs"])
        if vn == "hudson":
            errs += _static_checks(spec, ri_keys)
        lim = info["reward_inputs"]["limits"]
        for k, expr in spec["variants"][vn].get("gate_consistency_check", {}).items():
            want = spec["variants"][vn]["params"][k]
            got = eval(expr, {"__builtins__": {}}, {"limits": lim})
            if abs(float(got) - float(want)) > 1e-9:
                errs.append(f"{vn}: params.{k}={want} but env {expr}={got}")
        for k in ("crash_vs_fpm", "crash_roll_deg"):
            if abs(float(lim[k]) - float(spec["parameters"][k]["value"])) > 1e-9:
                errs.append(f"{vn}: P.{k}={spec['parameters'][k]['value']} but env limits[{k}]={lim[k]}")
        if vn == "hudson":
            if abs(spec["variants"][vn]["params"]["pitch_lo_deg"] - lim["pitch_window_deg"][0] - 4.0) > 1e-9:
                errs.append("hudson pitch window mismatch with env")
    errs += _worst_case_flow_checks(spec, tpl)
    if verbose:
        print("\n== accounting ladders (hudson; ideal flight of length t then an ending; discounted gamma 0.998/decision, repeat 2) ==")
        print("   t_end (s):                                                 " + " ".join(f"{x:7.1f}" for x in (10, 30, 60, 100, 150, 200, 211.6)))
    errs += _ladder_checks(spec, tpl, verbose)
    errs += _cross_length_checks(spec, tpl, verbose)
    errs += _progress_checks(spec, tpl, verbose)

    # ---- scripted policies ----------------------------------------------------------------------------------------
    results = {}
    for fairness in fairness_list:
        for vn in ("hudson", "lga", "teb"):
            for pol in SCRIPTED:
                results[(vn, fairness, pol)] = run_scripted(spec, vn, fairness, pol)
    if verbose:
        print("\n== scripted episodes (return per stage: undiscounted / discounted gamma=0.998 per decision, action_repeat 2) ==")
        hdr = f"{'cell':22s}{'policy':16s}{'t_end':>7s} {'outcome/reason':44s}" + "".join(f"{s[:7]:>18s}" for s in STAGES)
        print(hdr)
        for (vn, fa, pol), r in results.items():
            row = f"{vn + '/' + fa:22s}{pol:16s}{r['t_end']:7.1f} {str(r['outcome']) + '/' + str(r['reason']):44s}"
            row += "".join(f"{r['und'][s]:9.2f}/{r['dis'][s]:8.3f}" for s in STAGES)
            print(row)
    for fairness in fairness_list:
        for vn in ("hudson", "lga", "teb"):
            d, z = results[(vn, fairness, "dive")], results[(vn, fairness, "zero")]
            for st in STAGES:
                if not d["und"][st] < z["und"][st]:
                    errs.append(f"{vn}/{fairness}/{st}: dive undiscounted {d['und'][st]:.3f} !< zero-input {z['und'][st]:.3f}")
                if not d["dis"][st] < z["dis"][st]:
                    errs.append(f"{vn}/{fairness}/{st}: dive discounted {d['dis'][st]:.4f} !< zero-input {z['dis'][st]:.4f}")
                if not d["dis"][st] < 0.0:
                    errs.append(f"{vn}/{fairness}/{st}: dive discounted return {d['dis'][st]:.4f} is not negative")
            # per-term dominance on the zero-input run (Watchdog flags a single term > 80 % of sum|terms|)
            for st in STAGES:
                tm = z["terms"][st]
                tot = sum(abs(v) for v in tm.values())
                if tot > 0:
                    exempt = {"survival", *potential_terms(spec, st)}            # same rule as orchestrator/watchdog.py
                    pos = {k: v for k, v in tm.items() if v > 0 and k not in exempt}
                    name, val = max(pos.items(), key=lambda kv: kv[1]) if pos else ("-", 0.0)
                    share = val / tot
                    if verbose and fairness == "nodelay":
                        print(f"   dominance zero-input {vn}/{st:10s}: largest term {name} = {share:.0%} of sum|terms|")
                    if share > 0.80:
                        errs.append(f"{vn}/{fairness}/{st}: term {name} is {share:.0%} of |reward| on the zero-input run (Watchdog threshold 80 %)")
    # ---- advance rules must reject degenerate policies --------------------------------------------------------------
    if verbose:
        print("\n== stage advance rules evaluated on one scripted episode (hudson/nodelay, shared stages) ==")
    for pol in SCRIPTED:
        r = results[("hudson", "nodelay", pol)]
        for st in ("control", "energy"):
            rules = spec["stages"][st]["advance_when"]["all"]
            ok, det = check_rules(rules, [r["metrics"][st]])
            if verbose:
                bad = [f"{d['metric']}={d['value'] if d['value'] is None else round(d['value'], 3)}" for d in det if not d["ok"]]
                print(f"   {st:8s} {pol:16s} passes={ok}  failing: {bad}")
            if pol in ("dive", "nose_up") and ok:
                errs.append(f"stage {st}: degenerate policy {pol} PASSES the advance rules")
    # v2.4 (review A, two-phase): navigation's advance rules are the only gate a two-phase run uses
    for vn in ("hudson", "lga", "teb"):
        for fa in fairness_list:
            for pol in ("dive", "nose_up", "zero"):
                ok, det = check_rules(spec["stages"]["navigation"]["advance_when"]["all"], [results[(vn, fa, pol)]["metrics"]["navigation"]])
                if ok:
                    errs.append(f"{vn}/{fa}: scripted {pol} PASSES the navigation advance rules")
    for vn in ("hudson", "lga", "teb"):
        for fa in fairness_list:
            for pol in ("dive",):
                r = results[(vn, fa, pol)]
                m = r["metrics"]["control"]
                if m["full_flight_rate"] != 0.0 or m["controlled_contact_rate"] != 0.0:
                    errs.append(f"{vn}/{fa}: dive episode counted as controlled/full flight: {m}")
    zr = results[("hudson", "nodelay", "zero")]["metrics"]["control"]
    if zr["full_flight_rate"] != 1.0 or zr["controlled_contact_rate"] != 1.0:
        errs.append(f"hudson zero-input does not count as a full controlled flight: {zr}")
    sh = results[("hudson", "nodelay", "speed_hold_205")]["metrics"]["control"]
    if sh["full_flight_rate"] != 1.0:
        errs.append(f"hudson 205-kt speed hold does not meet the flight-length rule: {sh}")
    return errs


def main() -> int:
    spec = load_spec()
    if "--tables" in sys.argv:
        sp, di, rows = overrun_table(spec)
        print("exit speed (kt) \\ distance past end (m): " + " ".join(f"{d:>6d}" for d in di))
        for v, row in zip(sp, rows):
            print(f"{v:>6d} kt                               " + " ".join(f"{x:6.3f}" for x in row))
        return 0
    errs = _consistency_checks(spec)
    errs += _synthetic_terminal_checks(spec)
    errs += _budget_checks(spec)
    errs += _env_checks(spec)
    if errs:
        print("\nFAILED:")
        for e in errs:
            print(" -", e)
        return 1
    print("\nOK: spec formulas evaluate on all 3 variants; inputs exist in env reward_inputs; invariants hold "
          "(incl. dive < zero input, undiscounted and discounted).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
