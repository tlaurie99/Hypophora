"""PID autopilot (Beard & McLain, "Small Unmanned Aircraft", ch. 6: successive loop closure) on JSBSim's surfaces.

The RL agent no longer flies the sidestick. It chooses SETPOINTS every control step and this layer tracks them:

    lateral       course chi_c --[PI, course_from_roll]--> phi_c (+ phi_ff) --[PD w/ rate, roll_from_aileron]--> aileron
    longitudinal  pitch theta_c --------------------------------------------[PID w/ rate, pitch_from_elevator]--> elevator
    yaw           the aircraft file's own yaw damper (r and beta feedback, fcs/yaw-damper-*) -- B&M's yaw-damper loop

Building blocks follow byu-magicc/mavsim_public (controllers/pd_control_with_rate.py, pi_control.py): PD with rate
feedback, PI with trapezoidal integration and back-calculation anti-windup, outputs saturated at the surface limits.

Gains come from the B&M design formulas (successive loop closure), using the transfer-function coefficients of THIS
aircraft (A320_us1549.xml stability derivatives, inertia and geometry). They are recomputed every tick from the current
dynamic pressure and airspeed, i.e. the loops are gain-scheduled on qbar (B&M design at one trim point, re-evaluated):

    roll   a_phi1 = -qbar S b Clp (b / 2V) / Ixx         a_phi2 = qbar S b Clda / Ixx
           kp_phi = wn_phi^2 / a_phi2                    kd_phi = (2 zeta_phi wn_phi - a_phi1) / a_phi2
    course wn_chi = wn_phi / W_chi                        kp_chi = 2 zeta_chi wn_chi Vg / g    ki_chi = wn_chi^2 Vg / g
    pitch  a_th1 = -qbar S c (Cmq + Cmadot) (c / 2V) / Iyy    a_th2 = -qbar S c Cmalpha / Iyy    a_th3 = qbar S c CmDe / Iyy
           kp_th = (wn_th^2 - a_th2) / a_th3             kd_th = (2 zeta_th wn_th - a_th1) / a_th3
           ki_th = kp_th * wn_th / W_th_i   (added integrator: B&M's pitch loop has DC gain K_theta_DC < 1 and relies on
                                             the altitude loop; here the RL commands pitch directly, so the loop must
                                             reach the setpoint itself)

Additions that are NOT in B&M, all [A] assumptions documented in `AutopilotParams`:
* setpoint slew-rate limits (theta_c 3 deg/s, phi_c 10 deg/s): a 15 deg pitch step through a 3 rad/s loop at 200 kt
  would pull ~3.7 g (the env's structural-crash limit).
* alpha limiter: theta_c <= theta - alpha + alpha_max(flap) (the FBW's alpha_max), so a pitch command cannot stall the
  wing. Same envelope the sidestick normal law enforced.
* bank limit |phi_c| <= 40 deg after the feed-forward is added.
Sign conventions follow the aircraft file: positive aileron (left-aileron-pos-rad) rolls right; positive elevator
(elevator-pos-rad) is trailing-edge down = nose down, so a_th3 < 0 and kp_th, kd_th, ki_th are negative, as in B&M.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .jsbsim_core import DEG, RAD, JsbsimSim

G_FPS2 = 32.174


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _sat(u: float, lo: float, hi: float) -> float:
    return lo if u < lo else hi if u > hi else u


# ------------------------------------------------------------------------------------------------------------------
# B&M building blocks (mavsim_public), with gains passed per call so they can be scheduled
# ------------------------------------------------------------------------------------------------------------------
class PDControlWithRate:
    """u = kp (y_ref - y) - kd ydot, saturated to [lo, hi]."""

    def __init__(self, lo: float, hi: float):
        self.lo, self.hi = lo, hi

    def update(self, y_ref: float, y: float, ydot: float, kp: float, kd: float) -> float:
        return _sat(kp * (y_ref - y) - kd * ydot, self.lo, self.hi)


class PIControl:
    """u = kp e + I, I = trapezoidal integral of ki e, back-calculation anti-windup (mavsim pi_control.py).

    The integrator is kept in OUTPUT units (ki folded in) so that scheduling ki does not make the output jump."""

    def __init__(self, lo: float, hi: float):
        self.lo, self.hi = lo, hi
        self.integrator = 0.0
        self.error_delay_1 = 0.0

    def reset(self, integrator: float = 0.0, error: float = 0.0) -> None:
        self.integrator, self.error_delay_1 = integrator, error

    def update(self, error: float, kp: float, ki: float, ts: float, extra: float = 0.0) -> float:
        """`extra` is any other output term (e.g. rate damping) inside the same saturation."""
        self.integrator += ki * (ts / 2.0) * (error + self.error_delay_1)
        u = kp * error + self.integrator + extra
        u_sat = _sat(u, self.lo, self.hi)
        if abs(ki) > 1e-9:
            self.integrator += u_sat - u          # anti-windup: keep the output just at the limit
        self.error_delay_1 = error
        return u_sat


class RateLimiter:
    def __init__(self, rate: float):
        self.rate, self.y = rate, None

    def reset(self, y: float) -> None:
        self.y = y

    def update(self, u: float, dt: float, wrap: bool = False) -> float:
        if self.y is None:
            self.y = u
            return u
        d = wrap_pi(u - self.y) if wrap else u - self.y
        step = self.rate * dt
        self.y = self.y + _sat(d, -step, step)
        if wrap:
            self.y = wrap_pi(self.y)
        return self.y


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
    # design parameters [A] (B&M: pick inner-loop wn from surface authority, separate outer loops by W = 5..10)
    wn_roll: float = 1.2            # rad/s
    zeta_roll: float = 0.707
    W_course: float = 8.0           # bandwidth separation roll -> course
    zeta_course: float = 0.9
    course_bank_limit_deg: float = 30.0   # course-loop output limit (mavsim: 30 deg)
    bank_limit_deg: float = 40.0          # after adding the feed-forward
    wn_pitch: float = 3.0           # rad/s (short-period natural frequency is ~1.9 rad/s at 200 kt)
    zeta_pitch: float = 0.8
    W_pitch_int: float = 6.0        # pitch integrator zero at wn_pitch / 6
    # setpoint shaping and envelope [A]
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
        self.roll_from_aileron = PDControlWithRate(-p.aileron_rad_per_cmd_neg, p.aileron_rad_per_cmd_pos)
        lim = p.course_bank_limit_deg * RAD
        self.course_from_roll = PIControl(-lim, lim)
        self.pitch_from_elevator = PIControl(-p.elevator_rad_per_cmd_neg, p.elevator_rad_per_cmd_pos)
        self.theta_slew = RateLimiter(p.theta_rate_limit_dps * RAD)
        self.phi_slew = RateLimiter(p.phi_rate_limit_dps * RAD)
        self.alpha_limited = False
        self.cmd = dict(theta_c_deg=0.0, chi_c_deg=0.0, phi_c_deg=0.0, phi_ff_deg=0.0, theta_c_eff_deg=0.0)
        self.gains: dict[str, float] = {}

    # ------------------------------------------------------------------------------------------------
    def alpha_max_deg(self, flap_deg: float) -> float:
        p = self.p
        return p.alpha_prot_base_deg + p.alpha_prot_per_flap_deg * flap_deg + p.alpha_max_margin_deg

    def initialise(self, elevator_cmd_norm: float | None = None) -> None:
        """Bumpless start from the current state: integrators hold the present elevator (trim) and bank."""
        s = self.sim
        if elevator_cmd_norm is None:
            elevator_cmd_norm = s["fcs/elevator-cmd-norm"]
        self.pitch_from_elevator.reset(self._elev_cmd_to_rad(elevator_cmd_norm))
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
    def design_gains(self) -> dict[str, float]:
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
        roll_kp = p.wn_roll ** 2 / a_phi2
        roll_kd = max((2.0 * p.zeta_roll * p.wn_roll - a_phi1) / a_phi2, 0.0)
        wn_chi = p.wn_roll / p.W_course
        course_kp = 2.0 * p.zeta_course * wn_chi * Vg / G_FPS2
        course_ki = wn_chi ** 2 * Vg / G_FPS2
        pitch_kp = (p.wn_pitch ** 2 - a_th2) / a_th3
        pitch_kd = (2.0 * p.zeta_pitch * p.wn_pitch - a_th1) / a_th3
        pitch_ki = pitch_kp * p.wn_pitch / p.W_pitch_int
        self.gains = dict(a_phi1=a_phi1, a_phi2=a_phi2, a_theta1=a_th1, a_theta2=a_th2, a_theta3=a_th3,
                          roll_kp=roll_kp, roll_kd=roll_kd, course_kp=course_kp, course_ki=course_ki,
                          pitch_kp=pitch_kp, pitch_kd=pitch_kd, pitch_ki=pitch_ki,
                          K_theta_DC=pitch_kp * a_th3 / (a_th2 + pitch_kp * a_th3))
        return self.gains

    # ------------------------------------------------------------------------------------------------
    def update(self, theta_c_deg: float, chi_c_deg: float, phi_ff_deg: float, dt: float) -> None:
        s, p = self.sim, self.p
        g = self.design_gains()
        theta, phi = s["attitude/theta-rad"], s["attitude/phi-rad"]
        q, pr = s["velocities/q-rad_sec"], s["velocities/p-rad_sec"]
        chi = math.atan2(s["velocities/v-east-fps"], s["velocities/v-north-fps"])   # ground track (course)

        # ----- lateral: course -> roll -> aileron ----------------------------------------------------------------
        chi_err = wrap_pi(chi_c_deg * RAD - chi)
        phi_c = self.course_from_roll.update(chi_err, g["course_kp"], g["course_ki"], dt) + phi_ff_deg * RAD
        bl = p.bank_limit_deg * RAD
        phi_c = self.phi_slew.update(_sat(phi_c, -bl, bl), dt)
        delta_a = self.roll_from_aileron.update(phi_c, phi, pr, g["roll_kp"], g["roll_kd"])

        # ----- longitudinal: pitch -> elevator (alpha-limited setpoint) ------------------------------------------
        th_c = theta_c_deg * RAD
        self.alpha_limited = False
        if p.alpha_limit:
            th_max = theta - s["aero/alpha-rad"] + self.alpha_max_deg(s["fcs/flap-pos-deg"]) * RAD
            if th_c > th_max:
                th_c, self.alpha_limited = th_max, True
        th_c = self.theta_slew.update(th_c, dt)
        delta_e = self.pitch_from_elevator.update(th_c - theta, g["pitch_kp"], g["pitch_ki"], dt,
                                                  extra=-g["pitch_kd"] * q)

        s["fcs/aileron-cmd-norm"] = _sat(self._ail_rad_to_cmd(delta_a), -1.0, 1.0)
        s["fcs/elevator-cmd-norm"] = _sat(self._elev_rad_to_cmd(delta_e), -1.0, 1.0)
        s["fcs/rudder-cmd-norm"] = 0.0           # yaw: the aircraft file's yaw damper (r + beta feedback)
        s["fcs/steer-cmd-norm"] = 0.0
        s["fcs/left-brake-cmd-norm"] = 0.0
        s["fcs/right-brake-cmd-norm"] = 0.0
        s["fcs/speedbrake-cmd-norm"] = 0.0
        self.cmd = dict(theta_c_deg=theta_c_deg, chi_c_deg=chi_c_deg % 360.0, phi_ff_deg=phi_ff_deg,
                        phi_c_deg=phi_c * DEG, theta_c_eff_deg=th_c * DEG, course_err_deg=chi_err * DEG)
