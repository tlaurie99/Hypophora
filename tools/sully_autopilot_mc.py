"""Does the PID autopilot land the Hudson ditching when a pilot gives it setpoints? Monte Carlo against Sully's flight.

    python -m tools.sully_autopilot_mc --out <file.json> [--n 40] [--workers 8] [--pilots fdr,guided]

Two pilots fly the hudson cell through the env's SETPOINT interface (control_mode="autopilot", the agent's interface):

* fdr     -- Sully's own commands as setpoints, open loop in time: theta_c = FDR pitch(t), chi_c = FDR ground track(t),
             flap lever = FDR lever(t). Question: does the autopilot + sim reproduce his flight from his attitudes?
* guided  -- a simple pilot model in the loop (what an RL policy could learn), closed loop on the aircraft's state:
             lateral: follow the route (Sully's FDR track) -- course setpoint = route direction - k * cross-track, plus a
                      B&M turn feed-forward phi_ff = atan(V * d(route course)/dt / g);
             speed:   Sully's airspeed-vs-height schedule flown on pitch (theta_c = theta + k (V - V_ref(h))), with his
                      flap lever-vs-height schedule; a small height-vs-route bias on V_ref;
             flare:   below FLARE_FT: wings level (course = present track), pitch for a sink target of 500 fpm, held by
                      the alpha limiter at worst.

Monte Carlo: each run uses the env's TRAINING randomisation (eval_mode False: start altitude/speed/heading/position and wind
from scenario human_factors.randomization_training, by seed) plus run 0 = the exact NTSB start; cells nodelay and delay35
(delay35 = 35 s of the real crew's inputs through the FBW, then the pilot takes over, 0.3 s reaction delay, sensor
noise on what the pilot model reads is NOT modelled). Every run is scored with the v3 reward (stage `waypoints`) and the
Hudson outcome gates, and compared with Sully's touchdown (750 fpm, pitch 9.5, roll 0.4, 125 KCAS) and track.

RESULTS (2026-11-24, gains autopilot_gains.yaml of commit da3c45d, n = 40 per cell):
* fdr (Sully's attitudes open loop): 0 % success (nodelay 18 hard / 22 crash). The lateral path is followed (mean 500 m
  off his track) but his pitch attitudes do not give his energy profile in this sim: contact ~165 s instead of 208 s,
  ~4 km short, fast (184 kt) and banked. Open-loop attitude replay is not a viable pilot here.
* guided, defaults below (approach speed cap 128 kt from 500 ft, flare from 150 ft): nodelay 40/40 success, delay35
  39/40 (1 hard landing, sink rate). Median touchdown 551 fpm, pitch 10.8, roll 0.0, 127.8 KCAS, 296 m from Sully's
  touchdown point (p90 785 m), mean 226 m off his track, v3 return ~16. Exact NTSB start: success at t = 211 s, 119 m
  from Sully's spot. The energy window is narrow: flaring from 100 ft or arriving slower gives 0-50 % (alpha-limited
  mush into the water at ~1800 fpm, or > 131.25 kt); the sweep is in the session notes of the pid-autopilot branch.
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SULLY_TD = dict(sink_fpm=750.0, pitch_deg=9.5, roll_deg=0.4, cas_kt=125.0)
T_CONTACT = 208.0
FLARE_FT = 150.0
SINK_TARGET_FPM = 500.0         # at FLARE_FT, tapering to SINK_TD_FPM at the surface
SINK_TD_FPM = 300.0
V_FINAL_KT = 128.0              # approach speed cap below V_FINAL_FT (gate: <= 131.25 KCAS at contact)
V_FINAL_FT = 500.0
_G: dict = {}


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def _fdr():
    """Sully's FDR at 10 Hz, strike -> contact: time series + height-indexed schedules for the guided pilot."""
    if "fdr" in _G:
        return _G["fdr"]
    import pandas as pd
    from rl_utils.envs.us1549_env import Env
    env = Env("hudson", "nodelay", seed=0, eval_mode=True)
    d = pd.read_parquet(env.scn_dir / "ground_truth.parquet")
    d = d[d.t_since_strike_s >= 0.0]
    t = np.arange(0.0, T_CONTACT + 1e-9, 0.1)

    def col(c):
        s = d[["t_since_strike_s", c]].dropna()
        return np.interp(t, s.t_since_strike_s.to_numpy(), s[c].to_numpy())
    lat, lon = col("lat_deg"), col("lon_deg")
    xy = np.array([env.frame.to_xy(a, b) for a, b in zip(lat, lon)])
    v = np.gradient(xy, 0.1, axis=0)
    # smooth the position-derived track over ~3 s (the FDR lat/lon is coarse)
    k = np.ones(31) / 31.0
    vs = np.stack([np.convolve(v[:, 0], k, "same"), np.convolve(v[:, 1], k, "same")], axis=1)
    track = np.degrees(np.arctan2(vs[:, 0], vs[:, 1])) % 360.0
    h = np.clip((col("pressure_alt_ft") + 300.0) * 0.926, 0.0, None)      # same correction as the route
    ias = col("airspeed_ind_kt")
    from rl_utils.envs.common.human_factors import FdrReplay
    rep = FdrReplay(env.scn_dir / "ground_truth.parquet")       # decodes the FDR flap-lever labels (delay35 replay)
    lever = np.array([rep.flap_lever_at(tt) for tt in t], dtype=int)
    # height-indexed schedules from the descent (after the climb peak)
    k0 = int(np.argmax(h))
    hh, vv, ll = h[k0:], ias[k0:], lever[k0:]
    order = np.argsort(hh)
    fdr = dict(t=t, xy=xy, track=track, pitch=col("pitch_deg"), roll=col("roll_deg"), h=h, ias=ias, lever=lever,
               sched_h=hh[order], sched_v=vv[order], sched_lever=ll[order])
    _G["fdr"] = fdr
    return fdr


def _lever_action(cur: int, want: int) -> float:
    return 1.0 if want > cur else (-1.0 if want < cur else 0.0)


class GuidedPilot:
    K_XT = 0.03          # deg of course per m of cross-track
    XT_MAX = 30.0
    # speed-on-pitch PI with rate damping (deg pitch per kt, per kt*s, per kt/s); the first version used
    # theta_c = theta + k*dV every 0.1 s -- a fast integrator on top of the autopilot -> pilot-induced oscillation
    KP_V, KI_V, KD_V = 0.3, 0.03, 1.0
    KP_S, KI_S = 0.006, 0.003   # flare: deg per fpm of sink error, per fpm*s
    K_H = 0.02           # kt of extra V_ref per ft above the route height
    V_MIN, V_MAX = 120.0, 230.0

    def __init__(self, env, fdr):
        self.env, self.fdr = env, fdr
        self.prev_ref = None
        self.i_v = self.i_s = None
        self.prev_v = None

    def route_height_ft(self, x, y):
        r = self.env.route
        if r.done:
            return 0.0
        a = r.pts[r.idx - 1] if r.idx > 0 else np.array([*r.start_xy, self.h0])
        b = r.pts[r.idx]
        d = b[:2] - a[:2]
        L2 = float(d @ d)
        s = 0.0 if L2 < 1e-6 else min(max(((x - a[0]) * d[0] + (y - a[1]) * d[1]) / L2, 0.0), 1.0)
        return float((1 - s) * a[2] + s * b[2])

    def act(self, st: dict, dt: float) -> np.ndarray:
        env, f = self.env, self.fdr
        x, y, agl = st["x_east_m"], st["y_north_m"], st["alt_agl_ft"]
        if not hasattr(self, "h0"):
            self.h0 = agl
        ref = env.route.course_ref_deg(x, y)
        ref_rate = 0.0 if self.prev_ref is None else wrap180(ref - self.prev_ref) / dt
        self.prev_ref = ref
        V = st["airspeed_kcas"]
        # Sully's lever-vs-height schedule, one way only (a pilot does not retract flaps when the aircraft balloons)
        lever_want = max(int(np.interp(agl, f["sched_h"], f["sched_lever"])), int(st["flap_lever"]))
        if agl > FLARE_FT:
            xt = env.route.cross_track_m(x, y)                          # + = right of track
            course_rel = float(np.clip(-self.K_XT * xt, -self.XT_MAX, self.XT_MAX))
            vg = st["groundspeed_kt"] * 0.514444
            phi_ff = math.degrees(math.atan(vg * math.radians(ref_rate) / 9.81))
            v_ref = float(np.interp(agl, f["sched_h"], f["sched_v"])) + self.K_H * (agl - self.route_height_ft(x, y))
            v_ref = float(np.clip(v_ref, self.V_MIN, self.V_MAX))
            if agl < V_FINAL_FT:
                v_ref = min(v_ref, V_FINAL_KT)
            if self.i_v is None:
                self.i_v = st["pitch_deg"]
            dv = 0.0 if self.prev_v is None else (V - self.prev_v) / dt
            e = V - v_ref                                               # too fast -> nose up
            self.i_v = float(np.clip(self.i_v + self.KI_V * e * dt, -8.0, 12.0))
            theta_c = self.i_v + self.KP_V * e + self.KD_V * dv
        else:                                                            # flare: wings level, sink target
            course_rel = wrap180(st["track_deg"] - ref)
            phi_ff = 0.0
            sink = -st["vertical_speed_fpm"]
            if self.i_s is None:
                self.i_s = st["pitch_deg"]
            target = SINK_TD_FPM + (SINK_TARGET_FPM - SINK_TD_FPM) * max(agl, 0.0) / FLARE_FT
            e = sink - target                                           # sinking too fast -> nose up
            self.i_s = float(np.clip(self.i_s + self.KI_S * e * dt, -2.0, 15.0))
            theta_c = self.i_s + self.KP_S * e
        self.prev_v = V
        from rl_utils.envs.us1549_env import AP_COURSE_RANGE_DEG, AP_PITCH_RANGE_DEG, AP_ROLL_FF_RANGE_DEG
        return np.array([np.clip(theta_c / AP_PITCH_RANGE_DEG, -1, 1), np.clip(course_rel / AP_COURSE_RANGE_DEG, -1, 1),
                         _lever_action(int(st["flap_lever"]), lever_want),
                         np.clip(phi_ff / AP_ROLL_FF_RANGE_DEG, -1, 1)], dtype=np.float32)


class FdrPilot:
    def __init__(self, env, fdr):
        self.env, self.fdr = env, fdr

    def act(self, st: dict, dt: float) -> np.ndarray:
        from rl_utils.envs.us1549_env import AP_COURSE_RANGE_DEG, AP_PITCH_RANGE_DEG
        f, t = self.fdr, min(st["t_s"], T_CONTACT)
        theta = float(np.interp(t, f["t"], f["pitch"]))
        trk = float(np.interp(t, f["t"], np.unwrap(np.radians(f["track"])))) * 180.0 / math.pi
        ref = self.env.route.course_ref_deg(st["x_east_m"], st["y_north_m"])
        lever = int(f["lever"][min(int(round(t / 0.1)), len(f["lever"]) - 1)])
        return np.array([np.clip(theta / AP_PITCH_RANGE_DEG, -1, 1), np.clip(wrap180(trk - ref) / AP_COURSE_RANGE_DEG, -1, 1),
                         _lever_action(int(st["flap_lever"]), lever), 0.0], dtype=np.float32)


def fly(pilot: str, fairness: str, seed: int, trace: bool = False, params: dict | None = None) -> dict:
    """params: overrides of the guided pilot's energy settings (V_FINAL_KT, V_FINAL_FT, FLARE_FT, SINK_TARGET_FPM)."""
    for k, v in (params or {}).items():
        assert k in ("V_FINAL_KT", "V_FINAL_FT", "FLARE_FT", "SINK_TARGET_FPM", "SINK_TD_FPM"), k
        globals()[k] = v
    from rl_utils.envs.us1549_env import Env
    from rl_utils.rewards import us1549_reward as R
    f = _fdr()
    env = Env("hudson", fairness, seed=seed, eval_mode=(seed == 0))
    _, info = env.reset(seed=seed, options={"eval_mode": seed == 0})
    rs = R.RewardSpec("hudson", "waypoints")
    rs.reset(info["reward_inputs"])
    p = GuidedPilot(env, f) if pilot == "guided" else FdrPilot(env, f)
    ret, rows, st = 0.0, [], info["state"]
    dev = []
    while True:
        a = p.act(st, env.control_dt)
        _, _, te, tr, info = env.step(a)
        st = info["state"]
        r, _ = rs.step(info["reward_inputs"])
        ret += r
        k = min(int(round(st["t_s"] / 0.1)), len(f["t"]) - 1)
        dev.append(math.hypot(st["x_east_m"] - f["xy"][k, 0], st["y_north_m"] - f["xy"][k, 1]))
        if trace and int(round(st["t_s"] * 10)) % 50 == 0:
            rows.append({k_: round(float(st[k_]), 1) for k_ in ("t_s", "alt_agl_ft", "airspeed_kcas", "pitch_deg", "roll_deg",
                                                                "vertical_speed_fpm", "flap_lever", "ap_course_err_deg")})
        if te or tr:
            break
    oi = info.get("outcome_info") or {}
    td = oi.get("touchdown") or {}
    ri = info["reward_inputs"]
    tdx = (td.get("x_east_m"), td.get("y_north_m"))
    sx, sy = f["xy"][-1]
    out = dict(pilot=pilot, fairness=fairness, seed=seed, outcome=info["outcome"], reason=oi.get("reason"), t_end=st["t_s"],
               ret=ret, wp_captured=ri["wp_captured_total"], wp_count=ri["wp_count"],
               td_sink_fpm=td.get("sink_rate_fpm"), td_pitch_deg=td.get("pitch_deg"), td_roll_deg=td.get("roll_deg"),
               td_cas_kt=td.get("airspeed_kcas"), td_in_river=td.get("in_river"),
               td_from_sully_m=(math.hypot(tdx[0] - sx, tdx[1] - sy) if tdx[0] is not None else
                                math.hypot(st["x_east_m"] - sx, st["y_north_m"] - sy)),
               max_dev_from_sully_track_m=float(np.max(dev)) if dev else None,
               mean_dev_from_sully_track_m=float(np.mean(dev)) if dev else None)
    if trace:
        out["trace"] = rows
    return out


def _job(a):
    pilot, fairness, seed, params = a
    return fly(pilot, fairness, seed, params=params)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=40, help="runs per (pilot, cell); run 0 = exact NTSB start")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--pilots", default="fdr,guided")
    ap.add_argument("--fairness", default="nodelay,delay35")
    ap.add_argument("--v-final", type=float, default=None, help="guided: approach speed cap, KCAS")
    ap.add_argument("--v-final-ft", type=float, default=None, help="guided: height below which the cap applies")
    ap.add_argument("--flare-ft", type=float, default=None, help="guided: flare height")
    args = ap.parse_args()
    params = {k: v for k, v in (("V_FINAL_KT", args.v_final), ("V_FINAL_FT", args.v_final_ft), ("FLARE_FT", args.flare_ft))
              if v is not None}
    jobs = [(p, fr, s, params) for p in args.pilots.split(",") for fr in args.fairness.split(",") for s in range(args.n)]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(_job, jobs, chunksize=1))
    summary = {}
    for p in args.pilots.split(","):
        for fr in args.fairness.split(","):
            rr = [r for r in res if r["pilot"] == p and r["fairness"] == fr]
            oc = {}
            for r in rr:
                oc[r["outcome"]] = oc.get(r["outcome"], 0) + 1
            def stat(k, rr=rr):
                v = [r[k] for r in rr if r[k] is not None]
                return dict(median=float(np.median(v)), p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90))) if v else None
            summary[f"{p}/{fr}"] = dict(n=len(rr), outcomes=oc, success_rate=oc.get("success", 0) / max(len(rr), 1),
                                        exact_ntsb_start=next((r for r in rr if r["seed"] == 0), None),
                                        **{k: stat(k) for k in ("ret", "td_sink_fpm", "td_pitch_deg", "td_roll_deg", "td_cas_kt",
                                                                "td_from_sully_m", "mean_dev_from_sully_track_m",
                                                                "max_dev_from_sully_track_m", "wp_captured")})
    Path(args.out).write_text(json.dumps(dict(sully_touchdown=SULLY_TD, pilot_params=params, wall_s=time.time() - t0,
                                              summary=summary, runs=res),
                                         indent=1, default=float))
    for k, v in summary.items():
        print(f"{k:18s} success {v['success_rate'] * 100:5.1f}%  outcomes {v['outcomes']}")


if __name__ == "__main__":
    main()
