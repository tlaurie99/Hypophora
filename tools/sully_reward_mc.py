"""Sully's flight through the v3 reward (stage `waypoints`, hudson): what does the 'optimal' return look like, and how
sharply does it fall off around his path?

    python -m tools.sully_reward_mc --out <file.json> [--mc 1000] [--sim-mc 40] [--workers 10]

1. KINEMATIC replay: the FDR states (10 Hz, strike -> water contact) are fed straight into RewardSpec (no flight
   dynamics). The touchdown uses Sully's recorded contact state (750 fpm, pitch 9.5, roll 0.4, 125 KCAS, gear up), so an
   un-shifted replay is a success when the contact point is inside the river polygon.
   * grid:   constant lateral (perpendicular to the track) x altitude offsets, tapered to 0 over the last 20 s so every
             flight still touches down at Sully's spot -> return heatmap (what the route + envelope terms pay)
   * mc:     smooth random deviations (4 random sinusoids, periods 20-150 s, NOT tapered: the contact point moves and
             the outcome can change) -> return distribution, capture rate per waypoint
2. CLOSED-LOOP sim: the env flies Sully's recorded pitch/roll (FdrReplay.tracking_sticks, the same tracker the delay35
   cells use) and flap lever for the whole flight; sim-mc adds Ornstein-Uhlenbeck stick noise.
Returns are undiscounted and discounted (gamma 0.998 per decision, action_repeat 2 -> what PPO optimises).
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import copy
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

STAGE = "waypoints"
SULLY_TD = dict(td_sink_rate_fpm=750.0, td_pitch_deg=9.5, td_roll_deg=0.4, td_airspeed_kcas=125.0)
_G = {}


def _setup():
    if _G:
        return _G
    import pandas as pd
    from rl_utils.envs.us1549_env import Env
    from rl_utils.rewards import us1549_reward as R
    env = Env("hudson", "nodelay", seed=0, eval_mode=True, control_mode="sidestick")
    _, info = env.reset(seed=0, options={"eval_mode": True})
    d = pd.read_parquet(env.scn_dir / "ground_truth.parquet")
    d = d[d.t_since_strike_s >= 0.0]
    t_end = 208.0                                           # water contact (FDR; SULLY_TD t in the dashboard)
    t = np.arange(0.0, t_end + 1e-9, 0.1)
    def col(c):
        s = d[["t_since_strike_s", c]].dropna()
        return np.interp(t, s.t_since_strike_s.to_numpy(), s[c].to_numpy())
    lat, lon = col("lat_deg"), col("lon_deg")
    xy = np.array([env.frame.to_xy(a, b) for a, b in zip(lat, lon)])
    # same altitude correction as the route (common/route.py fdr_route)
    h = np.clip((col("pressure_alt_ft") + 300.0) * 0.926, 0.0, None)
    h[-1] = 0.0
    hd = np.gradient(xy, axis=0)
    hd /= np.maximum(np.linalg.norm(hd, axis=1, keepdims=True), 1e-9)
    normal = np.stack([hd[:, 1], -hd[:, 0]], axis=1)       # right of the track
    _G.update(env=env, R=R, spec=R.load_spec(), tpl=dict(info["reward_inputs"]), t=t, xy=xy, h=h, normal=normal,
              cas=col("airspeed_ind_kt"), roll=col("roll_deg"), pitch=col("pitch_deg"), nz=col("nz_g"),
              vs=col("vs_fpm_from_pressure_alt"))
    return _G


def kinematic(dlat: np.ndarray, dh: np.ndarray, detail: bool = False) -> dict:
    """One replay with per-sample lateral (m) and altitude (ft) offsets. Returns return / captures / outcome."""
    from rl_utils.envs.common.geo import point_in_polygon
    g = _setup()
    env, R = g["env"], g["R"]
    xy = g["xy"] + g["normal"] * dlat[:, None]
    h = np.clip(g["h"] + dh, 0.0, None)
    h[-1] = 0.0
    route = copy.deepcopy(env.route)
    route.start_xy = xy[0].copy()
    route.reset_progress(xy[0, 0], xy[0, 1], h[0])
    route.update_track(xy[0, 0], xy[0, 1], h[0])      # v3.2 leg cylinder
    start_rem = max(route.remaining_m(xy[0, 0], xy[0, 1], h[0]), 1.0)
    rs = R.RewardSpec("hudson", STAGE, spec=g["spec"])
    P = g["spec"]["parameters"]
    gamma, K = P["gamma_decision"]["value"], int(P["action_repeat"]["value"])
    n = len(g["t"])

    def ri_at(i, last):
        ri = dict(g["tpl"])
        ri.update(time_s=float(g["t"][i]), alt_agl_ft=float(h[i]), alt_msl_ft=float(h[i]), airspeed_kcas=float(g["cas"][i]),
                  roll_deg=float(g["roll"][i]), pitch_deg=float(g["pitch"][i]), nz_g=float(g["nz"][i]),
                  vertical_speed_fpm=float(g["vs"][i]), sink_rate_fpm=-float(g["vs"][i]), on_ground=False,
                  gear_pos=0.0, touchdown=False, outcome=None, outcome_reason=None, terminal_info=None,
                  wp_index=route.idx, wp_count=route.n, wp_skipped=route.skipped, wp_capturable=route.capturable,
                  wp_passed_total=route.passed, wp_captured_total=route.captured,
                  route_remaining_m=route.remaining_m(xy[i, 0], xy[i, 1], h[i]), route_start_remaining_m=start_rem,
                  route_track_len_m=route.track_len_m, route_credit_m=route.track_credit_m, wp_xtk_m=route.last_xtk_m,
                  wp_dh_ft=route.last_dh_ft, wp_miss_norm=route.last_miss)
        if last:
            inside = point_in_polygon(xy[i, 0], xy[i, 1], env.river_poly)
            ri.update(touchdown=True, **SULLY_TD, td_in_water_region=inside,
                      outcome="success" if inside else "crash",
                      outcome_reason="success" if inside else "contact_outside_water_region")
        return ri

    ri0 = ri_at(0, False)
    ri0.update(wp_passed_now=0, wp_captured_now=0, wp_capture_credit_now=0.0)
    rs.reset(ri0)
    und = dis = 0.0
    terms: dict[str, float] = {}
    cum = []
    for i in range(1, n):
        npass, ncap = route.update(xy[i, 0], xy[i, 1], h[i])
        route.update_track(xy[i, 0], xy[i, 1], h[i])
        ri = ri_at(i, i == n - 1)
        ri.update(wp_passed_now=npass, wp_captured_now=ncap, wp_capture_credit_now=route.last_credit)
        r, parts = rs.step(ri)
        und += r
        dis += gamma ** ((i - 1) // K) * r
        for k, v in parts.items():
            terms[k] = terms.get(k, 0.0) + v
        if detail and i % 10 == 0:
            cum.append([round(float(g["t"][i]), 1), {k: round(v, 4) for k, v in terms.items()}])
    out = dict(und=und, dis=dis, outcome=ri["outcome"], captured=route.captured, passed=route.passed,
               capturable=route.capturable, captured_idx=list(route.captured_idx), terms=terms)
    if detail:
        out["cum"] = cum
    return out


def _smooth(rng, n, t, sigma):
    v = np.zeros(n)
    for _ in range(4):
        per = rng.uniform(20.0, 150.0)
        v += rng.normal() * np.sin(2 * math.pi * t / per + rng.uniform(0, 2 * math.pi))
    return sigma * v / 2.0                                   # 4 unit sinusoids: std ~ sqrt(4 x 0.5) = 1.41 -> /2 ~ 0.7 sigma


def grid_job(a):
    dl, dhh = a
    g = _setup()
    t = g["t"]
    taper = np.clip((t[-1] - t) / 20.0, 0.0, 1.0)
    r = kinematic(dl * taper, dhh * taper)
    return dl, dhh, r["und"], r["dis"], r["captured"], r["capturable"]


def mc_job(a):
    seed, s_lat, s_h = a
    g = _setup()
    rng = np.random.default_rng(seed)
    t = g["t"]
    dl, dh = _smooth(rng, len(t), t, s_lat), _smooth(rng, len(t), t, s_h)
    r = kinematic(dl, dh)
    return dict(seed=seed, und=r["und"], dis=r["dis"], outcome=r["outcome"], captured_idx=r["captured_idx"],
                captured=r["captured"], rms_lat=float(np.sqrt(np.mean(dl ** 2))), rms_h=float(np.sqrt(np.mean(dh ** 2))))


def sim_job(a):
    """Closed loop: the env flies Sully's recorded sticks/flaps (+ OU stick noise of std `noise`)."""
    seed, noise = a
    from rl_utils.envs.us1549_env import Env
    from rl_utils.envs.common.human_factors import FdrReplay
    from rl_utils.envs.common.jsbsim_core import DEG
    from rl_utils.rewards import us1549_reward as R
    env = Env("hudson", "nodelay", seed=seed, eval_mode=True, control_mode="sidestick")
    _, info = env.reset(seed=seed, options={"eval_mode": True})
    rep = FdrReplay(env.scn_dir / "ground_truth.parquet")
    spec = R.load_spec()
    rs = R.RewardSpec("hudson", STAGE, spec=spec)
    rs.reset(info["reward_inputs"])
    gamma, K = spec["parameters"]["gamma_decision"]["value"], int(spec["parameters"]["action_repeat"]["value"])
    rng = np.random.default_rng(seed)
    ou = np.zeros(2)
    und = dis = 0.0
    k = 0
    track = []
    terms: dict[str, float] = {}
    while True:
        s = env.sim
        sp, sr = rep.tracking_sticks(env.t_s, s["attitude/theta-deg"], s["attitude/phi-deg"], s["velocities/q-rad_sec"] * DEG)
        ou += -0.1 * ou + noise * math.sqrt(2 * 0.1) * rng.normal(size=2)     # OU, ~1 s correlation at 10 Hz
        lever = rep.flap_lever_at(env.t_s)
        fa = 1.0 if lever > env.flap_lever else (-1.0 if lever < env.flap_lever else 0.0)
        _, _, te, tr, info = env.step(np.array([np.clip(sp + ou[0], -1, 1), np.clip(sr + ou[1], -1, 1), fa], dtype=np.float32))
        r, parts = rs.step(info["reward_inputs"])
        und += r
        dis += gamma ** (k // K) * r
        for kk, v in parts.items():
            terms[kk] = terms.get(kk, 0.0) + v
        k += 1
        st = info["state"]
        if k % 10 == 0:
            track.append([round(st["lat_deg"], 6), round(st["lon_deg"], 6), round(st["alt_agl_ft"], 1)])
        if te or tr:
            break
    ri = info["reward_inputs"]
    return dict(seed=seed, noise=noise, und=und, dis=dis, outcome=ri["outcome"], reason=ri["outcome_reason"],
                t_end=ri["time_s"], captured=ri["wp_captured_total"], capturable=ri["wp_capturable"],
                contact_from_aim_m=math.hypot(st["x_east_m"] - env.aim.threshold_xy[0], st["y_north_m"] - env.aim.threshold_xy[1]),
                contact_in_river=bool(ri.get("td_in_water_region")),
                td={k: ri.get(k) for k in ("td_sink_rate_fpm", "td_pitch_deg", "td_roll_deg", "td_airspeed_kcas")},
                terms=terms, track=track if seed < 3 else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mc", type=int, default=1000)
    ap.add_argument("--sim-mc", type=int, default=40)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    t0 = time.time()
    g = _setup()
    env = g["env"]
    base = kinematic(np.zeros(len(g["t"])), np.zeros(len(g["t"])), detail=True)
    print(f"sully kinematic: und={base['und']:.3f} dis={base['dis']:.3f} {base['outcome']} "
          f"captured {base['captured']}/{base['capturable']}", flush=True)
    lats = np.arange(-1500.0, 1500.1, 150.0)
    alts = np.arange(-750.0, 750.1, 75.0)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        grid = list(ex.map(grid_job, [(dl, dh) for dh in alts for dl in lats], chunksize=8))
        print(f"grid done ({time.time() - t0:.0f}s)", flush=True)
        mc = list(ex.map(mc_job, [(s, 300.0, 200.0) for s in range(a.mc)], chunksize=16))
        print(f"mc done ({time.time() - t0:.0f}s)", flush=True)
        sim = list(ex.map(sim_job, [(s, 0.0 if s == 0 else 0.15) for s in range(a.sim_mc)]))
        print(f"sim done ({time.time() - t0:.0f}s)", flush=True)
    route = [[*env.frame.to_latlon(float(x), float(y)), float(h)] for x, y, h in env.route.pts]
    fdr = [[*env.frame.to_latlon(float(x), float(y)), float(h)] for (x, y), h in zip(g["xy"][::20], g["h"][::20])]
    out = dict(stage=STAGE, base=base, lats=lats.tolist(), alts=alts.tolist(), grid=grid, mc=mc, sim=sim, route=route,
               fdr=fdr, river=[list(env.frame.to_latlon(x, y)) for x, y in env.river_poly],
               capture_tol={"lateral_m": env.route.cap_lat, "alt_ft": env.route.cap_alt}, wall_s=time.time() - t0)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f)
    s = [x for x in sim if x["seed"] == 0][0]
    print(f"sim sully: {s['outcome']}/{s['reason']} t={s['t_end']:.1f} und={s['und']:.3f} dis={s['dis']:.3f} "
          f"captured {s['captured']}/{s['capturable']} td={s['td']}", flush=True)


if __name__ == "__main__":
    main()
