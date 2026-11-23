import sys, os, math
sys.path.insert(0, os.getcwd())
import numpy as np
from rl_utils.envs.us1549_env import Env

env = Env("lga", "nodelay", seed=0)
rw = [r for r in env.runways if r.name == "13"][0]
tx, ty = rw.threshold_xy
d = float(sys.argv[1]) if len(sys.argv) > 1 else 2500.0
h = math.radians(rw.heading_deg)
lat, lon = env.frame.to_latlon(tx - d * math.sin(h), ty - d * math.cos(h))
alt0 = 11.6 + d * math.tan(math.radians(float(sys.argv[3]) if len(sys.argv) > 3 else 3.0)) / 0.3048
ov = dict(lat_deg=lat, lon_deg=lon, alt_ft=alt0, heading_deg=rw.heading_deg, cas_kt=140.0, vs_fpm=-750.0, pitch_deg=5.0,
          flap_lever=3, wind_kt=0.0)
obs, info = env.reset(seed=0, options=dict(ic_override=ov, eval_mode=True))
n = 0
while True:
    agl = info["state"]["alt_agl_ft"]
    a = np.zeros(3, dtype=np.float32)
    if agl < (float(sys.argv[4]) if len(sys.argv) > 4 else 45) and not env.on_ground:
        a[0] = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3
    obs, r, te, tr, info = env.step(a)
    n += 1
    s = info["state"]
    if env.on_ground and n % 10 == 0:
        ri = info["reward_inputs"]
        print(f"  gnd t={s['t_s']:.1f} gs={s['groundspeed_kt']:.0f} hdg={s['heading_true_deg']:.1f} lat={ri['runway_lateral_m']:.1f} rem={ri['runway_remaining_m']:.0f} exited={ri['runway_exited']}")
    if n % 50 == 0:
        print(f"t={s['t_s']:.0f} alt={s['alt_agl_ft']:.0f} cas={s['airspeed_kcas']:.0f} gs={s['groundspeed_kt']:.0f} vs={s['vertical_speed_fpm']:.0f} th={s['pitch_deg']:.1f} x={s['x_east_m']:.0f}")
    if te or tr:
        break
print(info["outcome"], info["outcome_info"].get("reason"), info["exit_speed_kt"], info["overrun_distance_m"], info["landing_runway"])
td = info["outcome_info"].get("touchdown")
print({k: td[k] for k in ("sink_rate_fpm", "pitch_deg", "airspeed_kcas", "touchdown_beyond_threshold_m", "gates") if td and k in td})
