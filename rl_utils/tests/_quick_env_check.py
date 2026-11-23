import sys, time, os
sys.path.insert(0, os.getcwd())
import numpy as np
from rl_utils.envs.us1549_env import Env

variant, fair = sys.argv[1], sys.argv[2]
env = Env(variant, fair, seed=0)
obs, info = env.reset(seed=0)
print("obs", obs.shape, "t", info["state"]["t_s"], "alt", info["state"]["alt_msl_ft"])
t0 = time.time()
n = 0
while True:
    obs, r, term, trunc, info = env.step(np.zeros(3, dtype=np.float32))
    n += 1
    s = info["state"]
    if n % 100 == 0:
        print(f"t={s['t_s']:.0f} alt={s['alt_msl_ft']:.0f} cas={s['airspeed_kcas']:.0f} vs={s['vertical_speed_fpm']:.0f} th={s['pitch_deg']:.1f} phi={s['roll_deg']:.1f} hdg={s['heading_true_deg']:.0f}")
    if term or trunc:
        break
print(info["outcome"], info["outcome_info"].get("reason"), n, time.time() - t0)
print(info["outcome_info"].get("touchdown"))
