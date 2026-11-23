import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
from rl_utils.envs.us1549_env import Env

G = 32.174
KT = 1.68781
def es(alt, cas):  # energy height (ft), CAS as TAS proxy
    v = cas * KT
    return alt + v * v / (2 * G)

df = pd.read_parquet("scenario/us1549/ground_truth.parquet")
d = df[df.t_since_strike_s >= 0].dropna(subset=["pressure_alt_ft", "airspeed_ind_kt"])
for a, b in [(30, 130), (30, 100), (40, 140), (60, 150)]:
    x = d[(d.t_since_strike_s >= a) & (d.t_since_strike_s <= b)]
    r = np.polyfit(x.t_since_strike_s, es(x.pressure_alt_ft * 0.92, x.airspeed_ind_kt), 1)[0] * 60
    print("GT", a, b, round(r), "mean|bank|", round(x.roll_deg.abs().mean(), 1))

env = Env("hudson", "nodelay", seed=0)
obs, info = env.reset(seed=0, options={"eval_mode": True})
rows = []
while True:
    obs, r, term, trunc, info = env.step(np.zeros(3, dtype=np.float32))
    s = info["state"]
    rows.append((s["t_s"], s["alt_msl_ft"], s["airspeed_kcas"]))
    if term or trunc:
        break
rows = np.array(rows)
for a, b in [(30, 130), (30, 100), (40, 140), (60, 150)]:
    m = (rows[:, 0] >= a) & (rows[:, 0] <= b)
    print("SIM", a, b, round(np.polyfit(rows[m, 0], es(rows[m, 1], rows[m, 2]), 1)[0] * 60))
