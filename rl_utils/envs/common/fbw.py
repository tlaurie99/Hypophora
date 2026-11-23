"""Simplified Airbus-style "normal law" flight-control layer on top of JSBSim's direct-surface FCS.

The stock JSBSim A320 has no fly-by-wire: the stick moves surfaces directly and there is no trim. The real
A320 (and the real accident aircraft, which stayed in Normal Law the whole flight) flies like this instead:

* Pitch: sidestick commands load factor (Nz). Neutral stick = hold the current flight path (auto-trim).
  Alpha protection: aft stick beyond alpha_prot commands angle of attack instead of load factor, capped at alpha_max.
* Roll: sidestick commands roll rate (15 deg/s at full deflection). Neutral stick holds the bank angle up to
  33 deg, and rolls back to 33 deg if beyond. Hard limit 67 deg.
* Yaw: JSBSim's yaw damper + sideslip feedback (already in the aircraft file) gives turn coordination.
* Ground (after main-gear touchdown): pitch attitude is pulled down gently, wings held level, nosewheel/rudder
  steer to a target heading, autobrake and ground spoilers on.

All gains/limits are in `NormalLawParams` (assumptions, not Airbus data).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .jsbsim_core import DEG, RAD, JsbsimSim


@dataclass
class NormalLawParams:
    # pitch (load-factor demand)
    nz_up_per_stick: float = 1.5          # +1.5 g (=2.5 g) at full aft stick, clean
    nz_up_per_stick_flaps: float = 1.0    # +1.0 g (=2.0 g) with flaps out
    nz_down_per_stick: float = 2.0        # -1 g at full forward stick
    k_gamma_g_per_rad: float = 3.0        # flight-path hold: g demand per rad of path-angle error (stick released)
    kp_nz: float = 0.2                    # elevator cmd (norm) per g error
    ki_nz: float = 0.3                    # per g*s
    kq: float = 0.12                      # elevator cmd per rad/s pitch-rate damping
    cm_alpha: float = 4.0                 # |Cm_alpha| of the aircraft file (for the analytic trim guess)
    cm_de: float = 3.0                    # |Cm_delta_e| of the (patched) aircraft file
    # alpha protection (deg) -- [A] tuned to the JSBSim A320 lift curve
    alpha_prot_base_deg: float = 13.0
    alpha_prot_per_flap_deg: float = 0.03
    alpha_max_margin_deg: float = 3.0
    kp_alpha: float = 0.05                # elevator cmd per deg alpha error (alpha-hold law)
    ki_alpha: float = 0.04                # per deg*s
    # roll (rate demand)
    roll_rate_max_dps: float = 15.0
    bank_hold_max_deg: float = 33.0
    bank_limit_deg: float = 67.0
    k_bank_hold: float = 0.5              # (rad/s) per rad of bank error when holding
    kp_p: float = 0.9                     # aileron cmd per rad/s rate error
    ki_p: float = 0.8
    stick_deadband: float = 0.03
    # ground roll
    brake_cmd: float = 1.0
    ground_pitch_target_deg: float = -1.0
    ground_derotation_kp: float = 0.12    # elevator cmd (norm) per deg of pitch error
    steer_k_heading: float = 0.08         # steering cmd per deg heading error
    steer_k_xtrack: float = 0.01          # steering cmd per metre cross-track error (applied to heading target)
    max_integrator: float = 0.7
    steer_sign: float = -1.0              # JSBSim steer-cmd-norm / rudder: positive = nose LEFT in this aircraft file
    # review round 3 (T1): nose-wheel authority scheduled on ground speed (aircraft file max_steer = 70 deg):
    # pedal steering ~6 deg at/above 80 kt, tiller up to the full 70 deg at/below 10 kt
    nose_steer_max_deg: float = 70.0
    steer_hi_speed_deg: float = 6.0
    steer_hi_speed_kt: float = 80.0
    steer_lo_speed_kt: float = 10.0
    steer_ki_xtrack: float = 0.002        # steering cmd per metre*second of cross-track error (removes steady offset)
    steer_i_max: float = 0.3
    brake_release_gain: float = 0.0       # review round 3 (T1): brake x clip(1 - gain*|steer demand|): directional control first


class SidestickNormalLaw:
    """Per-tick controller. Call `apply(...)` once per JSBSim step."""

    def __init__(self, sim: JsbsimSim, params: NormalLawParams | None = None):
        self.sim = sim
        self.p = params or NormalLawParams()
        self.i_nz = 0.0
        self.i_p = 0.0
        self.bank_ref = 0.0
        self.ground_mode = False
        self.alpha_prot_active = False
        self.last_pitch_up = 0.0
        self.gamma_ref = 0.0
        self.dbg = ()

    # ------------------------------------------------------------------------------------------------
    def alpha_prot_deg(self, flap_deg: float) -> float:
        return self.p.alpha_prot_base_deg + self.p.alpha_prot_per_flap_deg * flap_deg

    def alpha_max_deg(self, flap_deg: float) -> float:
        return self.alpha_prot_deg(flap_deg) + self.p.alpha_max_margin_deg

    def initialise(self) -> None:
        """Pre-load the pitch integrator with the analytic trim elevator for the current alpha (Cm = 0)."""
        s = self.sim
        alpha = s["aero/alpha-rad"]
        flap = s["fcs/flap-pos-deg"]
        cm0 = 0.04 + (-0.14) * min(max(flap / 40.0, 0.0), 1.0)  # Cmo table of the A320.xml
        elev_rad = (cm0 - self.p.cm_alpha * alpha) / self.p.cm_de  # Cm = Cm0 - Cma*alpha - CmDe*elev = 0
        elev_deg = elev_rad * DEG
        # elevator-cmd-norm -> deg: +35*1.0313 deg per unit (up side), 25*1.0313 (down side); positive cmd = TE down
        self.i_nz = self._elev_deg_to_pitch_up_cmd(elev_deg)
        self.bank_ref = s["attitude/phi-rad"] * DEG
        self.gamma_ref = s["flight-path/gamma-rad"]
        self.i_p = 0.0
        self.alpha_prot_active = False
        self.ground_mode = False
        self.last_pitch_up = self.i_nz

    @staticmethod
    def _elev_deg_to_pitch_up_cmd(elev_deg: float) -> float:
        # positive elevator-cmd-norm gives TE-down (nose-down). pitch_up_cmd = -elevator_cmd.
        scale = 36.1 if elev_deg >= 0 else 25.78
        return -elev_deg / scale

    # ------------------------------------------------------------------------------------------------
    def apply(self, stick_pitch: float, stick_roll: float, dt: float, spoilers: bool = False,
              heading_err_deg: float = 0.0, xtrack_m: float = 0.0, brake: bool = False) -> None:
        s, p = self.sim, self.p
        stick_pitch = max(-1.0, min(1.0, stick_pitch))
        stick_roll = max(-1.0, min(1.0, stick_roll))
        flap = s["fcs/flap-pos-deg"]
        phi = s["attitude/phi-rad"]
        q = s["velocities/q-rad_sec"]
        pr = s["velocities/p-rad_sec"]
        if self.ground_mode:
            self._ground(stick_pitch, stick_roll, q, phi, heading_err_deg, xtrack_m, brake)
            s["fcs/speedbrake-cmd-norm"] = 1.0 if spoilers else 0.0
            return
        # ----- pitch: Nz demand with alpha protection --------------------------------------------------
        gamma = s["flight-path/gamma-rad"]
        cphi = max(math.cos(phi), 0.3)
        n_neutral = math.cos(gamma) / cphi
        up = p.nz_up_per_stick if flap < 5.0 else p.nz_up_per_stick_flaps
        dn_cmd = stick_pitch * (up if stick_pitch >= 0 else p.nz_down_per_stick)
        n_cmd = n_neutral + dn_cmd
        if abs(stick_pitch) <= p.stick_deadband:
            n_cmd += p.k_gamma_g_per_rad * (self.gamma_ref - gamma)   # flight-path hold with the stick released
        else:
            self.gamma_ref = gamma
        alpha = s["aero/alpha-deg"]
        a_prot, a_max = self.alpha_prot_deg(flap), self.alpha_max_deg(flap)
        # alpha protection is a latched mode (as on the real aircraft): engages above alpha_prot, then the stick
        # commands alpha between alpha_prot (neutral) and alpha_max (full aft) until the pilot pushes forward.
        if not self.alpha_prot_active and alpha > a_prot:
            self.alpha_prot_active = True
            self.i_nz = self.last_pitch_up            # bumpless transfer into the alpha law
        elif self.alpha_prot_active and (stick_pitch < -0.5 or (alpha < a_prot - 4.0 and stick_pitch <= 0.0)):
            self.alpha_prot_active = False
            self.i_nz = self.last_pitch_up
        if self.alpha_prot_active:
            # alpha-hold law: elevator drives alpha to the stick-commanded value
            a_target = a_prot + (a_max - a_prot) * max(stick_pitch, 0.0)
            err = a_target - alpha
            self.i_nz = max(-1.0, min(1.0, self.i_nz + p.ki_alpha * err * dt))
            pitch_up = self.i_nz + p.kp_alpha * err - p.kq * q
            self.dbg = (a_target, alpha, self.i_nz, pitch_up)
        else:
            n_cmd = max(-1.0, min(n_cmd, 2.5 if flap < 5.0 else 2.0))
            nz = s["accelerations/Nz"]
            err = n_cmd - nz
            self.i_nz = max(-1.0, min(1.0, self.i_nz + p.ki_nz * err * dt))
            pitch_up = self.i_nz + p.kp_nz * err - p.kq * q
            self.dbg = (n_cmd, nz, self.i_nz, pitch_up)
        pitch_up = max(-1.0, min(1.0, pitch_up))
        self.last_pitch_up = pitch_up
        s["fcs/elevator-cmd-norm"] = -pitch_up
        # ----- roll: rate demand with bank hold/protection ---------------------------------------------
        phi_deg = phi * DEG
        if abs(stick_roll) <= p.stick_deadband:
            ref = max(-p.bank_hold_max_deg, min(p.bank_hold_max_deg, self.bank_ref))
            p_des = p.k_bank_hold * (ref - phi_deg) * RAD
            if abs(self.bank_ref) > p.bank_hold_max_deg:   # beyond the hold limit: roll back to 33 deg
                self.bank_ref = math.copysign(p.bank_hold_max_deg, self.bank_ref)
        else:
            p_des = stick_roll * p.roll_rate_max_dps * RAD
            if phi_deg * stick_roll > 0 and abs(phi_deg) >= p.bank_limit_deg:
                p_des = 0.0
            self.bank_ref = phi_deg
        perr = p_des - pr
        self.i_p = max(-0.5, min(0.5, self.i_p + p.ki_p * perr * dt))
        roll_cmd = self.i_p + p.kp_p * perr
        s["fcs/aileron-cmd-norm"] = max(-1.0, min(1.0, roll_cmd))
        s["fcs/rudder-cmd-norm"] = 0.0
        s["fcs/steer-cmd-norm"] = 0.0
        s["fcs/left-brake-cmd-norm"] = 0.0
        s["fcs/right-brake-cmd-norm"] = 0.0
        s["fcs/speedbrake-cmd-norm"] = 0.0

    # ------------------------------------------------------------------------------------------------
    def _ground(self, stick_pitch, stick_roll, q, phi, heading_err_deg, xtrack_m, brake):
        s, p = self.sim, self.p
        theta_deg = s["attitude/theta-rad"] * DEG
        # de-rotate: command nose-down towards a slightly negative pitch, ignore pilot inputs
        pitch_up = p.ground_derotation_kp * (p.ground_pitch_target_deg - theta_deg) - 0.3 * q
        s["fcs/elevator-cmd-norm"] = -max(-1.0, min(1.0, pitch_up))
        s["fcs/aileron-cmd-norm"] = max(-1.0, min(1.0, -1.0 * phi))
        dt = s.dt if hasattr(s, "dt") else 1.0 / 60.0
        self.i_xt = max(-p.steer_i_max, min(p.steer_i_max, getattr(self, "i_xt", 0.0) + p.steer_ki_xtrack * xtrack_m * dt))
        raw = p.steer_sign * (p.steer_k_heading * heading_err_deg + p.steer_k_xtrack * xtrack_m + self.i_xt)
        rudder = max(-1.0, min(1.0, raw))
        gs_kt = s["velocities/vg-fps"] * 0.592484
        f = max(0.0, min(1.0, (p.steer_hi_speed_kt - gs_kt) / (p.steer_hi_speed_kt - p.steer_lo_speed_kt)))
        lim = (p.steer_hi_speed_deg + f * (p.nose_steer_max_deg - p.steer_hi_speed_deg)) / p.nose_steer_max_deg
        s["fcs/steer-cmd-norm"] = max(-lim, min(lim, raw))
        s["fcs/rudder-cmd-norm"] = rudder
        b = p.brake_cmd if brake else 0.0
        # JSBSim's braked tyres lose most cornering grip, so in a crosswind full braking skids the aircraft off the side.
        # Like anti-skid + a pilot prioritising directional control: release brake pressure while steering hard.
        b *= max(0.0, min(1.0, 1.0 - p.brake_release_gain * abs(raw)))
        s["fcs/left-brake-cmd-norm"] = b
        s["fcs/right-brake-cmd-norm"] = b
