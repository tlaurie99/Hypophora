import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np
from rl_utils.envs.us1549_env import Env

target = float(sys.argv[1])
env = Env("hudson", "nodelay", seed=0)
obs, info = env.reset(seed=0, options={"eval_mode": True})
rows = []
while True:
    s = info["state"]
    # speed hold: faster than target -> pull up (+), slower -> push (-)
    a = np.clip(0.008 * (s["airspeed_kcas"] - target), -1, 1)
    obs, r, term, trunc, info = env.step(np.array([a, 0, 0], dtype=np.float32))
    s = info["state"]
    rows.append((s["t_s"], s["alt_msl_ft"], s["airspeed_kcas"], s["pitch_deg"]))
    if term or trunc:
        break
rows = np.array(rows)
for a, b in [(30, 130), (40, 140)]:
    m = (rows[:, 0] >= a) & (rows[:, 0] <= b)
    sl = np.polyfit(rows[m, 0], rows[m, 1], 1)[0] * 60
    print(target, a, b, "sink fpm", round(sl), "cas", rows[m, 2].mean())
print(info["outcome"], rows[-1])
