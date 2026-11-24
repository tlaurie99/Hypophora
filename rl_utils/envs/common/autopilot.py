"""PID autopilot (Beard & McLain, "Small Unmanned Aircraft", ch. 6: successive loop closure) on JSBSim's surfaces.

The RL agent no longer flies the sidestick. It chooses SETPOINTS every control step and this layer tracks them:

    lateral       course chi_c --[PID, course_from_roll]--> phi_c (+ phi_ff) --[PID, roll_from_aileron]--> aileron servo
    longitudinal  pitch theta_c ------------------------------------------[PID, pitch_from_elevator]--> elevator servo
    yaw           the aircraft file's own yaw damper (r and beta feedback, fcs/yaw-damper-*) -- B&M's yaw-damper loop

Every loop has the same form (mavsim_public PD-with-rate + PI blocks combined), with the derivative taken on the
MEASUREMENT (rate feedback, no derivative kick on setpoint steps):

    u = kp * e + ki * integral(e) - kd * ydot,   e = y_ref - y,   ydot = p (roll), q (pitch), chi_dot (course)

with trapezoidal integration and back-calculation anti-windup at the output limit.

GAINS (`AutopilotParams.gain_source`):
* "tuned" (default): the gain schedule in autopilot_gains.yaml, produced by tools/tune_autopilot.py with the standard
  empirical PID procedure run at each of several flight conditions (inner loops first; P up to steady oscillation, D up
  until it is gone, repeat until D cannot stop it, keep the last stable P/D, then I until the setpoint is reached without
  overshoot), then validated (and backed off if needed) at those and in-between conditions. In flight every gain is
  interpolated linearly in dynamic pressure between the tuned points (classic gain scheduling).
* "bm_design": the B&M successive-loop-closure formulas from this aircraft's derivatives (used as the start point and
  for trimming in the tuner):
    roll   a_phi1 = -qbar S b Clp (b / 2V) / Ixx         a_phi2 = qbar S b Clda / Ixx
           kp_phi = wn_phi^2 / a_phi2                    kd_phi = (2 zeta_phi wn_phi - a_phi1) / a_phi2
    course wn_chi = wn_phi / W_chi                        kp_chi = 2 zeta_chi wn_chi Vg / g    ki_chi = wn_chi^2 Vg / g
    pitch  a_th1 = -qbar S c (Cmq + Cmadot) (c / 2V) / Iyy    a_th2 = -qbar S c Cmalpha / Iyy    a_th3 = qbar S c CmDe / Iyy
           kp_th = (wn_th^2 - a_th2) / a_th3             kd_th = (2 zeta_th wn_th - a_th1) / a_th3     ki_th = kp_th wn_th / 6

SERVOS [A]: the aircraft file moves its surfaces instantly. Real A320 surfaces are hydraulic actuators with finite
bandwidth and rate, and tuning against instant surfaces finds gains no aircraft could follow. The autopilot output goes
through a first-order lag + rate limit (servo_tau_s, *_rate_dps) before it reaches fcs/*-cmd-norm.

Other additions that are NOT in B&M, all [A]: setpoint slew-rate limits (theta_c 3 deg/s, phi_c 10 deg/s; a 15 deg
pitch step at 200 kt would otherwise pull ~3.7 g, the env's structural-crash limit), alpha limiter (theta_c <=
theta - alpha + alpha_max(flap), the FBW's alpha_max), bank limit |phi_c| <= 40 deg after the feed-forward.
Sign conventions follow the aircraft file: positive aileron (left-aileron-pos-rad) rolls right; positive elevator
(elevator-pos-rad) is trailing-edge down = nose down, so the pitch gains are negative, as in B&M.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .jsbsim_core import DEG, RAD, JsbsimSim

G_FPS2 = 32.174
GAINS_FILE = Path(__file__).with_name("autopilot_gains.yaml")
LOOPS = ("roll", "pitch", "course")
GAIN_KEYS = tuple(f"{l}_{k}" for l in LOOPS for k in ("kp", "ki", "kd"))


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _sat(u: float, lo: float, hi: float) -> float:
    return lo if u < lo else hi if u > hi else u


# ------------------------------------------------------------------------------------------------------------------
# building blocks (mavsim_public), gains passed per call so they can be scheduled
# ------------------------------------------------------------------------------------------------------------------
class PIDControlWithRate:
    """u = kp e + I - kd ydot, I = trapezoidal integral of ki e, back-calculation anti-windup (mavsim pi_control.py).

    The integrator is kept in OUTPUT units (ki folded in), so scheduling ki does not make the output jump, and with
    ki = 0 it simply holds its value (a trim feed-forward)."""

    def __init__(self, lo: float, hi: float):
        self.lo, self.hi = lo, hi
        self.integrator = 0.0
        self.error_delay_1 = 0.0

    def reset(self, integrator: float = 0.0, error: float = 0.0) -> None:
        self.integrator, self.error_delay_1 = integrator, error

    def update(self, error: float, ydot: float, kp: float, ki: float, kd: float, ts: float) -> float:
        self.integrator += ki * (ts / 2.0) * (error + self.error_delay_1)
        u = kp * error + self.integrator - kd * ydot
        u_sat = _sat(u, self.lo, self.hi)
        if abs(ki) > 1e-12:
            # back-calculation anti-windup exactly as mavsim pi_control.py: integrator += (Ts/ki)(u_sat - u) in error
            # units, i.e. Ts (u_sat - u) in the output units used here (~1 s tracking time constant). NOT a full reset
            # each tick: a brief saturation from the D term must not wipe out the trim held in the integrator.
            self.integrator += ts * (u_sat - u)
        self.error_delay_1 = error
        return u_sat


# kept for reference/tests: the plain mavsim PI block
class PIControl(PIDControlWithRate):
    def update(self, error: float, kp: float, ki: float, ts: float, extra: float = 0.0) -> float:  # type: ignore[override]
        self.integrator += ki * (ts / 2.0) * (error + self.error_delay_1)
        u = kp * error + self.integrator + extra
        u_sat = _sat(u, self.lo, self.hi)
        if abs(ki) > 1e-12:
            self.integrator += ts * (u_sat - u)
        self.error_delay_1 = error
        return u_sat


class RateLimiter:
    def __init__(self, rate: float):
        self.rate, self.y = rate, None

    def reset(self, y: float) -> None:
        self.y = y

    def update(self, u: float, dt: float) -> float:
        if self.y is None:
            self.y = u
            return u
        step = self.rate * dt
        self.y = self.y + _sat(u - self.y, -step, step)
        return self.y


class Servo:
    """First-order lag + rate limit + position limits (rad)."""

    def __init__(self, tau_s: float, rate: float, lo: float, hi: float):
        self.tau, self.rate, self.lo, self.hi = tau_s, rate, lo, hi
        self.x = 0.0

    def update(self, target: float, dt: float) -> float:
        dx = (target - self.x) * (min(dt / self.tau, 1.0) if self.tau > 0 else 1.0)
        self.x = _sat(self.x + _sat(dx, -self.rate * dt, self.rate * dt), self.lo, self.hi)
        return self.x


_GAINS_CACHE: dict = {}


def load_tuned_gains(path: Path = GAINS_FILE) -> dict | None:
    """Read once per process (review B3: it was re-read at every env reset -- ~23 ms -- and a re-tune during training
    would silently change the gains of running workers; the training code hash covers this file instead)."""
    key = str(path)
    if key not in _GAINS_CACHE:
        _GAINS_CACHE[key] = _read_gains(path)
    return _GAINS_CACHE[key]


def _read_gains(path: Path) -> dict | None:
    if not path.exists():
        return None
    d = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return d.get("gains")      # {"schedule": [{qbar_psf, vg_fps, roll_kp, ..., course_kd}, ...]}


# ------------------------------------------------------------------------------------------------------------------
@dataclass
class AutopilotParams:
    # stability derivatives of simulator/plane_type/A320_us1549/A320_us1549.xml (checked by a test against the file)
    Clp: float = -0.5
    Clda: float = 0.2
    Cmq: float = -10.0
    Cmadot: float = -12.0
    Cmalpha: float = -4.0
    CmDe: float = -3.0
    # surface command <-> deflection (aircraft-file aerosurface_scale: range deg x gain rad/deg); asymmetric limits
    aileron_rad_per_cmd_pos: float = 15.0 * 0.02     # cmd +1 -> +0.30 rad (left aileron, rolls right)
    aileron_rad_per_cmd_neg: float = 20.0 * 0.02     # cmd -1 -> -0.40 rad
    elevator_rad_per_cmd_pos: float = 35.0 * 0.018   # cmd +1 -> +0.63 rad (TE down, nose down)
    elevator_rad_per_cmd_neg: float = 25.0 * 0.018   # cmd -1 -> -0.45 rad
    # servos [A] (hydraulic actuator: ~16 rad/s bandwidth; rate limits in the range quoted for transport aircraft)
    servo_tau_s: float = 0.06
    elevator_rate_dps: float = 30.0
    aileron_rate_dps: float = 40.0
    # gains
    gain_source: str = "tuned"                       # "tuned" (autopilot_gains.yaml) | "bm_design"
    tuned: dict | None = field(default_factory=load_tuned_gains)
    # B&M design parameters [A] (B&M: pick inner-loop wn from surface authority, separate outer loops by W = 5..10)
    wn_roll: float = 1.2            # rad/s
    zeta_roll: float = 0.707
    W_course: float = 8.0           # bandwidth separation roll -> course
    zeta_course: float = 0.9
    wn_pitch: float = 3.0           # rad/s (short-period natural frequency is ~1.9 rad/s at 200 kt)
    zeta_pitch: float = 0.8
    W_pitch_int: float = 6.0        # pitch integrator zero at wn_pitch / 6
    # limits and setpoint shaping [A]
    course_bank_limit_deg: float = 35.0   # course-loop output limit (mavsim: 30 deg). 35: the env's route arcs
                                          # (WP_TURN_RADIUS_M 1600 m) need ~35 deg bank at 205 KCAS (review fix)
    bank_limit_deg: float = 40.0          # after adding the feed-forward
    theta_rate_limit_dps: float = 3.0
    phi_rate_limit_dps: float = 10.0
    alpha_limit: bool = True
    alpha_prot_base_deg: float = 13.0     # same envelope as fbw.NormalLawParams (alpha_max = prot + margin)
    alpha_prot_per_flap_deg: float = 0.03
    alpha_max_margin_deg: float = 3.0
    min_tas_fps: float = 100.0      # floor for V in the gain formulas (avoid division blow-up near the ground)
    min_qbar_psf: float = 10.0


class Autopilot:
    """Per-tick controller: `update(theta_c_deg, chi_c_deg, phi_ff_deg, dt)` writes aileron/elevator/rudder commands."""

    def __init__(self, sim: JsbsimSim, params: AutopilotParams | None = None):
        self.sim = sim
        self.p = p = params or AutopilotParams()
        if p.gain_source == "tuned" and not p.tuned:
            raise FileNotFoundError(f"gain_source='tuned' but no gains in {GAINS_FILE}; run tools/tune_autopilot.py "
                                    "or use AutopilotParams(gain_source='bm_design')")
        self.roll_from_aileron = PIDControlWithRate(-p.aileron_rad_per_cmd_neg, p.aileron_rad_per_cmd_pos)
        lim = p.course_bank_limit_deg * RAD
        self.course_from_roll = PIDControlWithRate(-lim, lim)
        self.pitch_from_elevator = PIDControlWithRate(-p.elevator_rad_per_cmd_neg, p.elevator_rad_per_cmd_pos)
        self.aileron_servo = Servo(p.servo_tau_s, p.aileron_rate_dps * RAD, -p.aileron_rad_per_cmd_neg, p.aileron_rad_per_cmd_pos)
        self.elevator_servo = Servo(p.servo_tau_s, p.elevator_rate_dps * RAD, -p.elevator_rad_per_cmd_neg, p.elevator_rad_per_cmd_pos)
        self.theta_slew = RateLimiter(p.theta_rate_limit_dps * RAD)
        self.phi_slew = RateLimiter(p.phi_rate_limit_dps * RAD)
        self.alpha_limited = False
        self.fixed_gains: dict | None = None     # tuner hook: unscheduled gains (dict like design_gains())
        self.cmd = dict(theta_c_deg=0.0, chi_c_deg=0.0, phi_c_deg=0.0, phi_ff_deg=0.0, theta_c_eff_deg=0.0,
                        course_err_deg=0.0, delta_a_rad=0.0, delta_e_rad=0.0)
        self.gains: dict[str, float] = {}
        self._sched_src, self._sched = None, None

    # ------------------------------------------------------------------------------------------------
    def alpha_max_deg(self, flap_deg: float) -> float:
        p = self.p
        return p.alpha_prot_base_deg + p.alpha_prot_per_flap_deg * flap_deg + p.alpha_max_margin_deg

    def initialise(self, elevator_cmd_norm: float | None = None) -> None:
        """Bumpless start from the current state: integrators and servos hold the present elevator (trim) and bank."""
        s = self.sim
        if elevator_cmd_norm is None:
            elevator_cmd_norm = s["fcs/elevator-cmd-norm"]
        de = self._elev_cmd_to_rad(elevator_cmd_norm)
        # bumpless: preset the integrator so the WHOLE PID output equals the present elevator for a "hold" setpoint
        # (u = I - kd*q with e = 0), not just the integrator (review fix: the D term on the existing pitch rate
        # stepped the elevator ~1.8 deg in the first 0.1 s)
        kd = self.design_gains()["pitch_kd"]
        self.pitch_from_elevator.reset(de + kd * s["velocities/q-rad_sec"])
        self.elevator_servo.x = de
        ail = s["fcs/aileron-cmd-norm"]
        self.aileron_servo.x = ail * (self.p.aileron_rad_per_cmd_pos if ail >= 0 else self.p.aileron_rad_per_cmd_neg)
        self.roll_from_aileron.reset(0.0)
        self.course_from_roll.reset(0.0)
        self.theta_slew.reset(s["attitude/theta-rad"])
        self.phi_slew.reset(s["attitude/phi-rad"])
        self.alpha_limited = False

    def _elev_cmd_to_rad(self, c: float) -> float:
        p = self.p
        return c * (p.elevator_rad_per_cmd_pos if c >= 0 else p.elevator_rad_per_cmd_neg)

    def _elev_rad_to_cmd(self, d: float) -> float:
        p = self.p
        return d / (p.elevator_rad_per_cmd_pos if d >= 0 else p.elevator_rad_per_cmd_neg)

    def _ail_rad_to_cmd(self, d: float) -> float:
        p = self.p
        return d / (p.aileron_rad_per_cmd_pos if d >= 0 else p.aileron_rad_per_cmd_neg)

    # ------------------------------------------------------------------------------------------------
    def bm_design_gains(self) -> dict[str, float]:
        """B&M successive-loop-closure gains at the current flight condition (see module docstring)."""
        s, p = self.sim, self.p
        qbar = max(s["aero/qbar-psf"], p.min_qbar_psf)
        V = max(s["velocities/vt-fps"], p.min_tas_fps)
        Vg = max(s["velocities/vg-fps"], p.min_tas_fps)
        S, b, c = s["metrics/Sw-sqft"], s["metrics/bw-ft"], s["metrics/cbarw-ft"]
        Ixx, Iyy = s["inertia/ixx-slugs_ft2"], s["inertia/iyy-slugs_ft2"]
        a_phi1 = -qbar * S * b * p.Clp * (b / (2.0 * V)) / Ixx
        a_phi2 = qbar * S * b * p.Clda / Ixx
        a_th1 = -qbar * S * c * (p.Cmq + p.Cmadot) * (c / (2.0 * V)) / Iyy
        a_th2 = -qbar * S * c * p.Cmalpha / Iyy
        a_th3 = qbar * S * c * p.CmDe / Iyy
        wn_chi = p.wn_roll / p.W_course
        pitch_kp = (p.wn_pitch ** 2 - a_th2) / a_th3
        return dict(a_phi1=a_phi1, a_phi2=a_phi2, a_theta1=a_th1, a_theta2=a_th2, a_theta3=a_th3,
                    roll_kp=p.wn_roll ** 2 / a_phi2, roll_ki=0.0,
                    roll_kd=max((2.0 * p.zeta_roll * p.wn_roll - a_phi1) / a_phi2, 0.0),
                    course_kp=2.0 * p.zeta_course * wn_chi * Vg / G_FPS2, course_ki=wn_chi ** 2 * Vg / G_FPS2,
                    course_kd=0.0,
                    pitch_kp=pitch_kp, pitch_kd=(2.0 * p.zeta_pitch * p.wn_pitch - a_th1) / a_th3,
                    pitch_ki=pitch_kp * p.wn_pitch / p.W_pitch_int,
                    K_theta_DC=pitch_kp * a_th3 / (a_th2 + pitch_kp * a_th3))

    def design_gains(self) -> dict[str, float]:
        """Gains in use at the current flight condition (fixed / tuned + scheduled / B&M design)."""
        if self.fixed_gains is not None:
            self.gains = dict(self.fixed_gains)
            return self.gains
        p = self.p
        if p.gain_source == "bm_design":
            self.gains = self.bm_design_gains()
            return self.gains
        t = p.tuned
        if "schedule" in t:
            # gain schedule: each loop tuned at several flight conditions, linear in qbar between them (clamped)
            if self._sched_src is not t:                       # sort once per schedule, not every tick
                pts = sorted(t["schedule"], key=lambda r: r["qbar_psf"])
                self._sched = (np.array([r["qbar_psf"] for r in pts]),
                               {k: np.array([r[k] for r in pts]) for k in GAIN_KEYS})
                self._sched_src = t
            xs, cols = self._sched
            q = self.sim["aero/qbar-psf"]
            g = {k: float(np.interp(q, xs, cols[k])) for k in GAIN_KEYS}
            g["sched_qbar_psf"] = q
        else:
            g = {k: float(t[k]) for k in GAIN_KEYS}          # fixed (unscheduled) gains -- the tuner's candidates
        self.gains = g
        return g

    # ------------------------------------------------------------------------------------------------
    def update(self, theta_c_deg: float, chi_c_deg: float, phi_ff_deg: float, dt: float,
               phi_c_override_deg: float | None = None, bank_limit_deg: float | None = None,
               theta_rate_dps: float | None = None) -> None:
        """One tick. `phi_c_override_deg` (tuner) commands bank directly, bypassing the course loop and the phi slew.
        `bank_limit_deg` (auto-flare) tightens the bank-command limit, e.g. wings nearly level near the surface.
        `theta_rate_dps` (auto-flare) replaces the pitch-setpoint rate limit for this tick."""
        s, p = self.sim, self.p
        g = self.design_gains()
        theta, phi = s["attitude/theta-rad"], s["attitude/phi-rad"]
        q, pr = s["velocities/q-rad_sec"], s["velocities/p-rad_sec"]
        vn, ve = s["velocities/v-north-fps"], s["velocities/v-east-fps"]
        chi = math.atan2(ve, vn)                                         # ground track (course)
        vg = max(math.hypot(vn, ve), p.min_tas_fps)
        chi_dot = G_FPS2 / vg * math.tan(_sat(phi, -1.4, 1.4))          # coordinated-turn course rate

        # ----- lateral: course -> roll -> aileron ----------------------------------------------------------------
        chi_err = wrap_pi(chi_c_deg * RAD - chi)
        if phi_c_override_deg is None:
            phi_c = self.course_from_roll.update(chi_err, chi_dot, g["course_kp"], g["course_ki"], g["course_kd"], dt)
            bl = (p.bank_limit_deg if bank_limit_deg is None else min(p.bank_limit_deg, bank_limit_deg)) * RAD
            phi_c = self.phi_slew.update(_sat(phi_c + phi_ff_deg * RAD, -bl, bl), dt)
        else:
            phi_c = phi_c_override_deg * RAD
        da = self.roll_from_aileron.update(phi_c - phi, pr, g["roll_kp"], g["roll_ki"], g["roll_kd"], dt)

        # ----- longitudinal: pitch -> elevator (alpha-limited setpoint) ------------------------------------------
        th_c = theta_c_deg * RAD
        self.alpha_limited = False
        if p.alpha_limit:
            th_max = theta - s["aero/alpha-rad"] + self.alpha_max_deg(s["fcs/flap-pos-deg"]) * RAD
            if th_c > th_max:
                th_c, self.alpha_limited = th_max, True
        self.theta_slew.rate = (p.theta_rate_limit_dps if theta_rate_dps is None else theta_rate_dps) * RAD
        th_c = self.theta_slew.update(th_c, dt)
        de = self.pitch_from_elevator.update(th_c - theta, q, g["pitch_kp"], g["pitch_ki"], g["pitch_kd"], dt)

        da = self.aileron_servo.update(da, dt)
        de = self.elevator_servo.update(de, dt)
        s["fcs/aileron-cmd-norm"] = _sat(self._ail_rad_to_cmd(da), -1.0, 1.0)
        s["fcs/elevator-cmd-norm"] = _sat(self._elev_rad_to_cmd(de), -1.0, 1.0)
        s["fcs/rudder-cmd-norm"] = 0.0           # yaw: the aircraft file's yaw damper (r + beta feedback)
        s["fcs/steer-cmd-norm"] = 0.0
        s["fcs/left-brake-cmd-norm"] = 0.0
        s["fcs/right-brake-cmd-norm"] = 0.0
        s["fcs/speedbrake-cmd-norm"] = 0.0
        self.cmd = dict(theta_c_deg=theta_c_deg, chi_c_deg=chi_c_deg % 360.0, phi_ff_deg=phi_ff_deg,
                        phi_c_deg=phi_c * DEG, theta_c_eff_deg=th_c * DEG, course_err_deg=chi_err * DEG,
                        delta_a_rad=da, delta_e_rad=de)


# ----------------------------------------------------------------------------------------------------------------------
# Automatic flare (branch pid-autoflare, human decision 2026-11-24: "make the flares automatic so the agent doesn't
# have to learn it, at a certain altitude")
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class FlareParams:
    # [A] tuned 2026-11-24 over 18 scripted approaches (3 variants x 2 fairness x 150/f0, 140/f2, 130/f3): lead 8 s,
    # 150-250 ft -> 18/18 controlled contacts, 17/18 <= 800 fpm, median 510 fpm (lead 4 s / 40 ft: 14/18, 12/18, 659).
    # Agrees with the pid-autopilot Monte Carlo (tools/sully_autopilot_mc.py): a flare from 150 ft works, from 100 ft
    # the alpha protection caps the pitch and it hits the water at ~1,800 fpm.
    lead_s: float = 8.0             # engage when the time to the surface at the present sink is <= lead_s ...
    engage_min_ft: float = 150.0    # ... but never below 150 ft or above 250 ft radio height
    engage_max_ft: float = 250.0
    theta_rate_dps: float = 6.0     # [A] pitch-setpoint rate in the flare (cruise loops: 3 deg/s)
    td_sink_fps: float = 2.0        # [A] sink the exponential aims for AT the surface (120 fpm): touch down, don't float
    tau_min_s: float = 2.0          # [A] time constant bounds (tau is set at engagement from the entry sink)
    tau_max_s: float = 30.0         # wide enough that a gentle entry sink never asks for MORE sink (continuous start)
    kp_deg_per_fps: float = 0.6     # [A] pitch-attitude correction per ft/s of sink-rate error
    ki_deg_per_ft: float = 0.15     # [A] integral (deg per ft of accumulated sink error)
    theta_max_deg: float = 15.0     # = AP_PITCH_RANGE_DEG; the autopilot's alpha limiter still applies on top
    theta_drop_max_deg: float = 3.0 # never commands more than 3 deg nose-down from the entry attitude
    bank_limit_deg: float = 3.0     # [A] wings nearly level in the flare (success gate: |roll| <= 5 deg at contact)


class FlareLaw:
    """Exponential flare: commanded climb rate hdot_c = -h / tau - td_sink, so the sink rate decays with height and
    reaches td_sink at the surface. tau = h_entry / (entry sink - td_sink), bounded, so the law starts continuous.
    Output: pitch-attitude setpoint for Autopilot.update (theta_entry + PI on the sink-rate error)."""

    def __init__(self, p: FlareParams | None = None):
        self.p = p or FlareParams()
        self.active = False
        self.theta0 = self.tau = self.ie = 0.0
        self.t_engage: float | None = None

    def reset(self) -> None:
        self.active = False
        self.theta0 = self.tau = self.ie = 0.0
        self.t_engage = None

    def engage_height_ft(self, hdot_fps: float) -> float:
        p = self.p
        return min(max(max(-hdot_fps, 0.0) * p.lead_s, p.engage_min_ft), p.engage_max_ft)

    def should_engage(self, h_ft: float, hdot_fps: float) -> bool:
        return (not self.active) and h_ft <= self.engage_height_ft(hdot_fps)

    def engage(self, h_ft: float, hdot_fps: float, theta_deg: float, t_s: float) -> None:
        p = self.p
        self.active, self.theta0, self.ie, self.t_engage = True, float(theta_deg), 0.0, float(t_s)
        self.tau = float(min(max(max(h_ft, 1.0) / max(-hdot_fps - p.td_sink_fps, 1.0), p.tau_min_s), p.tau_max_s))

    def theta_cmd_deg(self, h_ft: float, hdot_fps: float, dt: float) -> float:
        p = self.p
        hdot_c = -max(h_ft, 0.0) / self.tau - p.td_sink_fps
        err = hdot_c - hdot_fps                          # > 0: sinking faster than wanted -> more nose-up
        self.ie = min(max(self.ie + err * dt, -40.0), 40.0)
        th = self.theta0 + p.kp_deg_per_fps * err + p.ki_deg_per_ft * self.ie
        return float(min(max(th, self.theta0 - p.theta_drop_max_deg), p.theta_max_deg))
