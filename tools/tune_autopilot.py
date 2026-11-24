"""Empirical PID tuning + gain scheduling of the us1549 autopilot (rl_utils/envs/common/autopilot.py) in the JSBSim sim.

At each tuning condition (clean 250/205 kt, CONF 1 160 kt, CONF 2 145 kt, FULL 130 kt) the loops are tuned in cascade
order, inner loops first (pitch, roll, then course on top of the tuned roll loop), with the procedure from
robotics.stackexchange.com/q/167 (accepted answer), run as an automated experiment:

    1. set all gains of the loop to zero
    2. increase P until the response to a step is a STEADY oscillation
    3. increase D until the oscillation is gone (critically damped: no bounce back after the first peak, <= 2 %)
    4. repeat 2-3 until increasing D no longer stops the oscillation (or the output starts to chatter), or P reaches
       the linear-range cap (the step alone saturates the loop output)
    5. keep the last stable P and D
    6. increase I until the loop reaches the setpoint (|steady error| <= 2 %) without overshoot (I adds <= 2 %)

The tuned points form a gain schedule (each gain linear in dynamic pressure between them). The schedule is then
validated at the tuning points AND at in-between conditions (which exercise the interpolation): a step must be stable,
chatter-free, bounce <= 10 %, overshoot-and-return <= 10 %. A loop that fails anywhere is backed off by x0.8 at every
point until it passes ("back off by 2-4x for margin", other answers in the same thread). Steady error after the window
is reported as tracking quality (> 5 % of the step is flagged), not used for back-off: lowering every gain only makes
it worse; it is the I trade-off of step 6 (pitch: the speed change after a pitch step keeps moving the trim).

Honest limits (review B6): the course loop (and roll at FULL 130 kt) never oscillates under P alone inside its linear
range, so there P is the linear-range cap (OUT_LIM / step size) and depends on the chosen step; only D comes from the
"until the oscillation is gone" rule. Tuning and validation use small steps; large setpoint changes (90 deg course,
10 deg pitch) are covered by rl_utils/tests/test_autopilot.py and limited by the setpoint slew rates.

"Disturbance" = a setpoint step (pitch -2 deg, bank +3 deg, course +3 deg; small so the response stays linear; pitch
nose-down so a slow-flight step never runs into the alpha limiter) from a glide that was settled and trimmed for 6 s on
the B&M design gains. A loop with ki = 0 keeps the settled trim in its integrator. Without I the pitch response drifts
slowly afterwards (phugoid: the speed change moves the trim); the damping metric ("bounce") removes that drift.

    python tools/tune_autopilot.py            # tune, validate, write rl_utils/envs/common/autopilot_gains.yaml + log/CSV
    python tools/tune_autopilot.py --check    # validate the schedule currently in the yaml only
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rl_utils.envs.common.autopilot import GAIN_KEYS, GAINS_FILE, AutopilotParams, wrap_pi  # noqa: E402
from rl_utils.envs.common.jsbsim_core import DEG, RAD  # noqa: E402
from rl_utils.envs.us1549_env import Env  # noqa: E402

REPORT_DIR = ROOT / "rl_utils" / "envs" / "common" / "autopilot_tuning"
TUNE_CONDITIONS = [
    dict(name="clean_250kt", cas_kt=250.0, flap_lever=0),
    dict(name="clean_205kt", cas_kt=205.0, flap_lever=0),
    dict(name="conf1_160kt", cas_kt=160.0, flap_lever=1),
    dict(name="conf2_145kt", cas_kt=145.0, flap_lever=2),
    dict(name="full_130kt", cas_kt=130.0, flap_lever=4, gear_down=True),
]
BETWEEN_CONDITIONS = [              # validation only: between the tuned points, and off the speed/flap pairing
    dict(name="clean_230kt", cas_kt=230.0, flap_lever=0),
    dict(name="clean_180kt", cas_kt=180.0, flap_lever=0),
    dict(name="conf1_185kt", cas_kt=185.0, flap_lever=1),
    dict(name="conf3_140kt", cas_kt=140.0, flap_lever=3),
    dict(name="clean_160kt", cas_kt=160.0, flap_lever=0),     # review A5: clean at low qbar (gets the CONF 1 gains)
    dict(name="conf1_215kt", cas_kt=215.0, flap_lever=1),     # review A5: flaps at high qbar (gets clean gains)
]
CASCADE = ("pitch", "roll", "course")
STEP = dict(pitch=-2.0, roll=3.0, course=3.0)        # deg (small: the loop must stay linear while it is tuned)
# Loop output limits (rad): elevator TE-up stop, aileron (smaller side), course-loop bank command. P is capped where the
# step alone would drive the output to its limit -- beyond that the loop is bang-bang, not linear, and never oscillates.
OUT_LIM = dict(pitch=0.45, roll=0.30, course=math.radians(35.0))   # = AutopilotParams limits
WINDOW = dict(pitch=15.0, roll=10.0, course=60.0)    # s after the step (steps 2-5)
# step 6 and validation (review B4): long enough that a slow overshoot-and-return finishes inside the window instead of
# being booked as "steady error" (at FULL 130 kt the pitch overshoot came back only after ~45 s)
LONG_WINDOW = dict(pitch=60.0, roll=20.0, course=90.0)
MIN_TRACK = 0.5              # review B2: the response must reach and end at >= 50 % of the step (else: not tracking)
SETTLE_S = 6.0
ALT_FT = 9000.0

GONE_BOUNCE = 0.02           # step 3: oscillation gone
SETPOINT_TOL = 0.02          # step 6: reached the setpoint ...
I_OVERSHOOT = 0.02           # ... without overshoot
VALID_BOUNCE = 0.10
VALID_OVERSHOOT = 0.10
VALID_SS_ERR = 0.05
BACKOFF = 0.8
GRID = 1.3                   # geometric increase of P / D / I per trial


@dataclass
class Result:
    t: np.ndarray
    f: np.ndarray                 # response as a fraction of the step (0 -> 1)
    u: np.ndarray                 # surface position (rad)
    unstable: bool = False
    sustained: bool = False
    chatter: bool = False
    overshoot: float = 0.0        # past the SETPOINT (max f - 1)
    bounce: float = 0.0           # first peak minus the following trough, less the slow drift
    final: float = 0.0
    ss_err: float = 1.0

    @property
    def rose(self) -> bool:
        """It actually tracks: peak and end value both >= MIN_TRACK of the step, same sign (review B2: a flat or
        wrong-way response has zero bounce and zero overshoot and used to count as 'damped')."""
        return len(self.f) > 0 and float(np.max(self.f)) >= MIN_TRACK and self.final >= MIN_TRACK

    @property
    def gone(self) -> bool:
        return not (self.unstable or self.sustained or self.chatter) and self.bounce <= GONE_BOUNCE and self.rose

    def brief(self) -> str:
        tag = "UNSTABLE" if self.unstable else "CHATTER" if self.chatter else "OSC" if self.sustained else "ok"
        return (f"{tag:8s} bounce={self.bounce * 100:5.1f}% os={self.overshoot * 100:5.1f}% "
                f"final={self.final:5.2f} ss_err={self.ss_err * 100:5.1f}%")


def analyse(t: np.ndarray, f: np.ndarray, u: np.ndarray, rate: float, dt_s: float) -> Result:
    r = Result(t, f, u)
    if len(f) < 10 or not np.all(np.isfinite(f)) or np.max(np.abs(f)) > 6.0:
        r.unstable = True
        return r
    n = len(f)
    r.final = float(np.mean(f[int(0.85 * n):]))
    r.ss_err = abs(r.final - 1.0)
    r.overshoot = max(0.0, float(np.max(f)) - 1.0)
    # sustained oscillation: >= 4 crossings of the late trend with a visible amplitude (the phugoid, period > 30 s,
    # cannot do that, and it is not the loop's oscillation)
    late, tl = f[int(0.6 * n):], t[int(0.6 * n):]
    coef = np.polyfit(tl, late, 1)
    slope = float(coef[0])
    d = late - np.polyval(coef, tl)
    sgn = np.sign(d[np.abs(d) > 0.02])
    crossings = int(np.sum(sgn[1:] != sgn[:-1])) if len(sgn) > 1 else 0
    r.sustained = float(np.ptp(d)) > 0.10 and crossings >= 4
    k_pk = int(np.argmax(f[: n // 2]))
    post = f[k_pk:] - r.final
    h = len(post) // 2
    if r.sustained and h > 1 and np.ptp(post[h:]) > 1.5 * np.ptp(post[:h]) > 0.3:
        r.unstable = True
    # bounce: fall from the FIRST peak to the trough within ~2x the time-to-peak, minus the slow drift over that time
    rising = f > 0.1
    if rising.any():
        k0 = int(np.argmax(rising))
        dd = np.diff(f[k0:])
        k_pk = k0 + (int(np.argmax(dd < 0)) if (dd < 0).any() else len(dd))
        tp = t[k_pk] - t[0]
        w = (t > t[k_pk]) & (t <= t[k_pk] + max(2.0 * tp, 2.0))
        if w.any():
            k_tr = int(np.nonzero(w)[0][np.argmin(f[w])])
            drift = max(0.0, -slope) * (t[k_tr] - t[k_pk])
            r.bounce = max(0.0, float(f[k_pk] - f[k_tr]) - drift)
    # chatter: the surface keeps reversing at a meaningful rate (D too high / servo-rate limit cycle)
    du = np.diff(u)
    big = du[np.abs(du) > 0.1 * rate * dt_s]
    rev = int(np.sum(np.sign(big[1:]) != np.sign(big[:-1]))) if len(big) > 1 else 0
    r.chatter = rev >= 2.0 * (t[-1] - t[0])
    return r


def os_back(r: Result) -> float:
    """Overshoot that comes BACK: the peak above max(end value, setpoint). A response that sags past the setpoint and stays
    there (decelerating, trim still moving) is steady error -- what I removes -- not overshoot."""
    return max(0.0, float(np.max(r.f)) - max(r.final, 1.0)) if len(r.f) else 0.0


class Bench:
    def __init__(self):
        self.params = AutopilotParams(gain_source="bm_design", tuned=None)   # switched per phase in _settle/run
        self.env = Env("hudson", "nodelay", seed=0, eval_mode=True, autopilot_params=self.params)
        self.n_runs = 0

    def _settle(self, cond: dict):
        env = self.env
        self.params.gain_source = "bm_design"          # the env builds a fresh Autopilot on these params at reset
        ov = dict(alt_ft=ALT_FT, cas_kt=cond["cas_kt"], flap_lever=cond["flap_lever"], gear_down=cond.get("gear_down", False),
                  vs_fpm=-800.0, pitch_deg=2.0 if cond["flap_lever"] == 0 else 4.0, wind_kt=0.0, heading_deg=0.0, roll_deg=0.0)
        env.reset(seed=0, options={"eval_mode": True, "ic_override": ov})
        ap, s = env.ap, env.sim
        ap.p.gain_source = "bm_design"                  # settle + trim on the B&M design gains
        th_hold = s["attitude/theta-deg"]
        for _ in range(int(round(SETTLE_S / env.sim_dt))):
            ap.update(th_hold, 0.0, 0.0, env.sim_dt, phi_c_override_deg=0.0)
            s.step()
        ap.p.gain_source = "tuned"
        return ap, s

    def bm_gains(self, cond: dict) -> dict:
        ap, s = self._settle(cond)
        g = ap.bm_design_gains()
        out = {k: float(g[k]) for k in GAIN_KEYS}
        out.update(qbar_psf=float(s["aero/qbar-psf"]), vg_fps=float(s["velocities/vg-fps"]))
        return out

    def run(self, loop: str, gains: dict, cond: dict, window: float) -> Result:
        """Settle/trim on the B&M gains, then step `loop` with `gains` (flat dict or {"schedule": [...]})."""
        self.n_runs += 1
        env = self.env
        ap, s = self._settle(cond)
        ap.p.tuned = gains
        th0, phi0 = s["attitude/theta-deg"], s["attitude/phi-deg"]
        chi0 = math.atan2(s["velocities/v-east-fps"], s["velocities/v-north-fps"])
        A = STEP[loop]
        th_c, phi_c, chi_c = th0, 0.0, chi0 * DEG
        if loop == "pitch":
            th_c = th0 + A
        elif loop == "roll":
            phi_c = phi0 + A
        else:
            chi_c = chi0 * DEG + A
            ap.course_from_roll.reset(0.0, wrap_pi(chi_c * RAD - chi0))
            ap.phi_slew.reset(s["attitude/phi-rad"])
        ap.theta_slew.rate = 1e6                       # step the loop itself (the slew prefilter is outside it)
        ap.theta_slew.reset(th0 * RAD)
        n = int(round(window / env.sim_dt))
        t, y, u = [], [], []
        for i in range(n):
            ap.update(th_c, chi_c, 0.0, env.sim_dt, phi_c_override_deg=None if loop == "course" else phi_c)
            s.step()
            if loop == "pitch":
                yy, uu = s["attitude/theta-deg"] - th0, ap.elevator_servo.x
            elif loop == "roll":
                yy, uu = s["attitude/phi-deg"] - phi0, ap.aileron_servo.x
            else:
                yy = wrap_pi(math.atan2(s["velocities/v-east-fps"], s["velocities/v-north-fps"]) - chi0) * DEG
                uu = ap.cmd["phi_c_deg"] * RAD            # the course loop's own output: the bank command
            t.append((i + 1) * env.sim_dt); y.append(yy); u.append(uu)
            if s["position/h-agl-ft"] < 1000.0 or abs(s["attitude/phi-deg"]) > 80 or not math.isfinite(yy):
                break
        rate = dict(pitch=ap.p.elevator_rate_dps, roll=ap.p.aileron_rate_dps, course=ap.p.phi_rate_limit_dps)[loop] * RAD
        res = analyse(np.array(t), np.array(y) / A, np.array(u), rate, env.sim_dt)
        if len(t) < n:
            res.unstable = True
        return res


# ------------------------------------------------------------------------------------------------------------------
def tune_loop(b: Bench, loop: str, cond: dict, base: dict, say) -> dict:
    """Steps 1-6 for one loop at one condition. `base` = the other loops' gains (and this loop's B&M start values)."""
    sg = math.copysign(1.0, base[f"{loop}_kp"])
    p_bm = abs(base[f"{loop}_kp"])
    P_MAX, D_MAX_S = OUT_LIM[loop] / math.radians(abs(STEP[loop])), 20.0     # linear-range cap (see OUT_LIM)

    def R(P, D, I=0.0, w=None):
        g = dict(base, **{f"{loop}_kp": sg * P, f"{loop}_kd": sg * D, f"{loop}_ki": sg * I})
        return b.run(loop, g, cond, w or WINDOW[loop])

    def find_osc_P(P0: float, D: float) -> float | None:
        lo, P = None, P0
        while P <= P_MAX:
            r = R(P, D)
            say(f"    P={P:.4g} D={D:.4g}  {r.brief()}")
            if r.sustained or r.unstable:
                if lo is None:
                    return P
                hi = P
                for _ in range(4):
                    mid = math.sqrt(lo * hi)
                    rm = R(mid, D)
                    say(f"      bisect P={mid:.4g}  {rm.brief()}")
                    lo, hi = (lo, mid) if (rm.sustained or rm.unstable) else (mid, hi)
                return hi
            lo, P = P, P * GRID
        return None

    def find_D(P: float, D0: float) -> float | None:
        D = max(D0, 0.01 * P)
        while D <= D_MAX_S * P:
            r = R(P, D)
            say(f"    P={P:.4g} D={D:.4g}  {r.brief()}")
            if r.gone:
                return D
            if r.chatter:
                return None
            D *= GRID
        return None

    say(f"  [{cond['name']}] {loop}: steps 1-2, gains 0, raise P until steady oscillation")
    P = find_osc_P(0.02 * p_bm, 0.0)
    capped = P is None
    if capped:
        # no steady oscillation anywhere in the linear range: P goes to the cap and D only removes the bounce (step 3)
        P = P_MAX
        say(f"    no steady oscillation up to the linear-range cap: P = cap = {P:.4g}")
    say(f"  [{cond['name']}] {loop}: step 3, raise D until the oscillation is gone (P={P:.4g})")
    D = find_D(P, 0.0)
    for _ in range(12):            # accepted answer: "if the oscillations grow bigger and bigger, reduce the P gain"
        if D is not None:
            break
        P /= GRID
        say(f"    D cannot remove it: reduce P to {P:.4g} and repeat step 3")
        D = find_D(P, 0.0)
    if D is None:
        raise RuntimeError(f"{loop}@{cond['name']}: D could not remove the oscillation even at P={P:.4g}")
    history = [(P, D)]
    for it in range(0 if capped else 10):
        say(f"  [{cond['name']}] {loop}: step 4 #{it + 1}, raise P from {P:.4g} until it oscillates again (D={D:.4g})")
        P2 = find_osc_P(P * GRID, D)
        if P2 is None:
            say(f"    no oscillation up to the P cap: keep P={P:.4g}")
            break
        D2 = find_D(P2, D)
        if D2 is None:
            say(f"    D cannot stop the oscillation at P={P2:.4g}: step 5, keep P={P:.4g} D={D:.4g}")
            break
        P, D = P2, D2
        history.append((P, D))
    say(f"  [{cond['name']}] {loop}: step 6, raise I until the setpoint is reached without overshoot")
    w = LONG_WINDOW[loop]
    r0 = R(P, D, 0.0, w)
    say(f"    I=0  {r0.brief()}")
    I = 0.0

    if r0.ss_err > SETPOINT_TOL:
        # "without overshoot": I may not ADD more than 2 % of overshoot-and-return to the P/D response
        os_limit = os_back(r0) + I_OVERSHOOT
        I_try = 0.002 * P
        while I_try < 10.0 * P:
            r = R(P, D, I_try, w)
            say(f"    I={I_try:.4g}  {r.brief()}")
            if os_back(r) > os_limit or r.sustained or r.unstable or r.chatter:
                break
            I = I_try
            if r.ss_err <= SETPOINT_TOL:
                break
            I_try *= GRID
    else:
        say(f"    already at the setpoint with I=0 ({r0.brief()}): I = 0")
    say(f"  [{cond['name']}] {loop}: kp={sg * P:.4g} kd={sg * D:.4g} ki={sg * I:.4g}")
    return dict(kp=sg * P, kd=sg * D, ki=sg * I, history=[[sg * p, sg * d] for p, d in history])


def validate(b: Bench, schedule: list, loops, conds, say) -> list:
    rows = []
    for loop in loops:
        for c in conds:
            r = b.run(loop, {"schedule": schedule}, c, LONG_WINDOW[loop])
            # back-off is the MARGIN step: it is decided by stability/damping. A small steady error is tracking quality
            # (the I trade-off of step 6) and is reported, not "fixed" by lowering every gain -- but a loop that does
            # not track at all (or goes the wrong way) fails outright (r.rose).
            ok = (not (r.unstable or r.sustained or r.chatter) and r.rose and r.bounce <= VALID_BOUNCE
                  and os_back(r) <= VALID_OVERSHOOT)
            rows.append(dict(loop=loop, cond=c["name"], ok=bool(ok), tracking_ok=bool(r.ss_err <= VALID_SS_ERR),
                             steady_err_deg=float(r.ss_err * abs(STEP[loop])), bounce=float(r.bounce), overshoot=float(os_back(r)),
                             ss_err=float(r.ss_err), unstable=bool(r.unstable), sustained=bool(r.sustained),
                             chatter=bool(r.chatter), res=r))
            trk = "" if r.ss_err <= VALID_SS_ERR else f"  (tracking: steady error {r.ss_err * abs(STEP[loop]):.2f} deg)"
            say(f"  validate {loop:6s} {c['name']:12s} {'PASS' if ok else 'FAIL'}  {r.brief()}{trk}")
    return rows


def write_csv(rows: list, path: Path) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["loop", "cond", "ok", "t_s", "response_deg"])
        for r in rows:
            for tt, ff in zip(r["res"].t[::6], r["res"].f[::6]):
                w.writerow([r["loop"], r["cond"], int(r["ok"]), f"{tt:.2f}", f"{ff * STEP[r['loop']]:.4f}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only validate the schedule in the yaml (exit 1 on any FAIL)")
    ap.add_argument("--csv", default=None, help="--check: also write the step responses to this CSV path")
    args = ap.parse_args()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def say(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    t0 = time.time()
    b = Bench()
    all_conds = TUNE_CONDITIONS + BETWEEN_CONDITIONS
    if args.check:
        sched = yaml.safe_load(GAINS_FILE.read_text())["gains"]["schedule"]
        rows = validate(b, sched, CASCADE, all_conds, say)
        if args.csv:
            write_csv(rows, Path(args.csv))
        n_fail = sum(not r["ok"] for r in rows)
        say(f"{len(rows) - n_fail}/{len(rows)} passed")
        sys.exit(1 if n_fail else 0)

    schedule, per_cond = [], {}
    for c in TUNE_CONDITIONS:
        say(f"== tuning at {c['name']}")
        g = b.bm_gains(c)
        say("  B&M start: " + ", ".join(f"{k}={v:.4g}" for k, v in g.items()))
        per_cond[c["name"]] = {}
        for loop in CASCADE:
            res = tune_loop(b, loop, c, g, say)
            g.update({f"{loop}_{k}": res[k] for k in ("kp", "ki", "kd")})
            per_cond[c["name"]][loop] = res
        schedule.append(dict(condition=c["name"], **{k: float(v) for k, v in g.items()}))

    raw = [dict(r) for r in schedule]
    backoff = {loop: 1.0 for loop in CASCADE}
    for loop in CASCADE:                                  # inner loops first: course is judged on the final inner loops
        for _ in range(12):
            say(f"== validating {loop} at {backoff[loop]:.3g} x the procedure gains")
            rows = validate(b, schedule, [loop], all_conds, say)
            if all(r["ok"] for r in rows):
                break
            backoff[loop] *= BACKOFF
            for s_, r_ in zip(schedule, raw):
                for k in ("kp", "ki", "kd"):
                    s_[f"{loop}_{k}"] = r_[f"{loop}_{k}"] * backoff[loop]
        else:
            say(f"!! {loop}: no back-off factor passed validation; keeping {backoff[loop]:.3g}")

    say("== final validation, all loops, all conditions")
    rows = validate(b, schedule, CASCADE, all_conds, say)
    write_csv(rows, REPORT_DIR / "step_responses.csv")
    out = dict(
        generated=dt.datetime.now().isoformat(timespec="seconds"), tool="tools/tune_autopilot.py",
        method="per condition, cascade pitch->roll->course: robotics.stackexchange.com/q/167 accepted answer (P to steady "
               "oscillation, D until gone, repeat until D cannot stop it, I to the setpoint without overshoot); gains "
               "interpolated linearly in qbar; x0.8 back-off per loop until every validation condition passes",
        criteria=dict(step_deg=STEP, window_s=WINDOW, long_window_s=LONG_WINDOW, min_track=MIN_TRACK, gone_bounce=GONE_BOUNCE, setpoint_tol=SETPOINT_TOL,
                      i_overshoot=I_OVERSHOOT, valid_bounce=VALID_BOUNCE, valid_overshoot=VALID_OVERSHOOT,
                      valid_ss_err=VALID_SS_ERR),
        backoff=backoff,
        all_passed=bool(all(r["ok"] for r in rows)),
        gains=dict(schedule=schedule),
        procedure_result=[dict(condition=c, **{loop: {k: float(v) if not isinstance(v, list) else v for k, v in res.items()}
                                               for loop, res in d.items()}) for c, d in per_cond.items()],
        validation=[{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items() if k != "res"} for r in rows],
    )
    GAINS_FILE.write_text("# Written by tools/tune_autopilot.py -- do not hand-edit; re-run the tool.\n" +
                          yaml.safe_dump(out, sort_keys=False, default_flow_style=None, width=140), encoding="utf-8")
    say(f"wrote {GAINS_FILE.relative_to(ROOT)} ({b.n_runs} sim runs, {time.time() - t0:.0f} s); "
        f"all validation passed: {out['all_passed']}")
    (REPORT_DIR / "tuning_log.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
