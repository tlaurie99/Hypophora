import sys, os
sys.path.insert(0, os.getcwd())
import pandas as pd, numpy as np
from rl_utils.envs.us1549_env import Env
df = pd.read_parquet("scenario/us1549/ground_truth.parquet")
env = Env("lga", "delay35", seed=0)
obs, info = env.reset(seed=0)
rep = info["replay_trajectory"]
print("t  | sim: alt cas th phi hdg | fdr: alt(+290) cas th phi hdg_true")
for r in rep[::60]:
    g = df.iloc[(df.t_since_strike_s - r["t_s"]).abs().argmin()]
    print(f"{r['t_s']:5.1f} | {r['alt_msl_ft']:6.0f} {r['airspeed_kcas']:5.0f} {r['pitch_deg']:5.1f} {r['roll_deg']:6.1f} {r['heading_true_deg']:6.1f} | "
          f"{g.pressure_alt_ft+290:6.0f} {g.airspeed_ind_kt:5.0f} {g.pitch_deg:5.1f} {g.roll_deg:6.1f} {g.heading_mag_deg-13:6.1f}")
r = rep[-1]; g = df.iloc[(df.t_since_strike_s - 35).abs().argmin()]
print("END", r["t_s"], r["alt_msl_ft"], r["airspeed_kcas"], r["heading_true_deg"], "| fdr", g.pressure_alt_ft + 290, g.airspeed_ind_kt, g.heading_mag_deg - 13)
