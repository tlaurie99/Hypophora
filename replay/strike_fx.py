"""Bird-strike effects data for the Unreal renderer: the goose flock and per-engine smoke/fan channels.

Called by `python -m replay.unreal_export`; writes into video_editor/us1549/render/fx/:
  birds.csv        frame, t_s, bird, lon_deg, lat_deg, h_msl_m, ue_yaw, visible   (same height datum as the flights)
  engines.csv      frame, t_s, n1_l/r, fan_rpm_l/r, egt_l/r, ff_l/r, smoke_l/r (0..1)
  strike_fx.json   per-bird role/target, surge-puff events, every assumption below

Facts (NTSB AAR-10/03 + FDR):
- Canada geese, migratory population (Smithsonian DNA + isotope analysis, AAR p.49).
- Remains: left engine (male + female, so >=2 birds), right engine (male, >=1), left wing No.3 flap track (female).
- Captain says "birds" at 15:27:10.4, thump at 15:27:11.4 (t = 0).
- NTSB 1.14: "No in-flight or postaccident fire occurred." So no sustained flames. The smoke is driven by the FDR:
  left engine keeps ~34% N1 / ~2,100 pph / 860-890 C EGT until ~135 s; right engine winds down to ~14% N1 and its
  fuel is shut at ~85-90 s.

Assumptions (artistic, labelled as such in strike_fx.json; disclose on screen as a reconstruction):
- Flock of 16 geese in a loose V, heading 200 T (southbound migration), 20 m/s, level. Heading/size/shape unknown.
- Fan-face and flap-track positions come from video_editor/plane_bodies/a320_rig.json (measured on the model;
  the flap-track spot is an estimate).
- Smoke density = clip(ff/2200) * clip((EGT-650)/230), after the strike only. Surge puffs are short pulses in 0-2 s.
- Fan rpm = N1% x 50 (CFM56-5B: 100% N1 = 5,000 rpm), for spinning the fan blades.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

FLOCK_HEADING_DEG = 200.0
GOOSE_SPEED_MS = 20.0
SHOW_FROM_S = -8.0          # birds hidden before this (they're specks beyond ~1 km anyway)
# metres, aircraft body frame (fwd, right, up) relative to the CG, measured on the A320 model (fan faces)
RIG = json.loads((Path(__file__).resolve().parents[1] / "video_editor" / "plane_bodies" / "a320_rig.json").read_text(encoding="utf-8"))
BODY_TARGETS = {k: tuple(v) for k, v in RIG["body_points_m"].items() if not k.startswith("_")}
HITS = [  # (bird, target, hit time s)  -- t = 0 is the CVR thump
    (0, "Engine_L_Intake", -0.04), (1, "Engine_L_Intake", 0.03),
    (2, "Engine_R_Intake", 0.00), (3, "FlapTrack_L3", 0.06),
]
SURGE_PUFFS = {"L": [0.05, 0.45, 1.1, 1.7], "R": [0.02, 0.35, 0.8, 1.3, 2.0]}
EARTH_R = 6378137.0


def _body_to_enu(x, y, z, hdg, pitch, roll):
    """Aircraft body vector (fwd, right, up) -> local East/North/Up, angles in degrees (heading from true north)."""
    h, p, r = map(math.radians, (hdg, pitch, roll))
    # body (fwd, right, down) -> NED via yaw-pitch-roll, then NED -> ENU
    cy, sy, cp, sp, cr, sr = math.cos(h), math.sin(h), math.cos(p), math.sin(p), math.cos(r), math.sin(r)
    R = np.array([[cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
                  [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
                  [-sp, sr * cp, cr * cp]])
    n, e, d = R @ np.array([x, y, -z])
    return np.array([e, n, -d])


def _offset_ll(lat, lon, de, dn):
    return lat + math.degrees(dn / EARTH_R), lon + math.degrees(de / (EARTH_R * math.cos(math.radians(lat))))


def export_fx(out: Path, fps: float, t_min: float = -30.0, ep: str = "us1549", seed: int = 1549) -> Path:
    from replay.unreal_export import load_fdr
    fx = out / "fx"
    fx.mkdir(parents=True, exist_ok=True)
    ac = pd.read_csv(out / "flights" / "sully_fdr.csv")  # 30 fps, Hermite-smoothed, MSL heights
    rng = np.random.default_rng(seed)

    def ac_at(t):
        i = int(np.clip(round((t - ac.t_s.iloc[0]) * fps), 0, len(ac) - 1))
        return ac.iloc[i]

    # --- flock: every bird is defined by where it is at its "event" time (hit or closest approach)
    birds = []
    for b, tgt, th in HITS:
        birds.append({"bird": b, "role": "hit", "target": tgt, "t_event": th, "body_offset": BODY_TARGETS[tgt]})
    for b in range(len(HITS), 16):  # near misses, spread around the nose/wings; a few cross the windscreen view
        side = rng.choice([-1, 1])
        off = (float(rng.uniform(0, 25)), float(side * rng.uniform(3, 30)), float(rng.uniform(-8, 10)))
        birds.append({"bird": b, "role": "miss", "target": None, "t_event": float(rng.uniform(-0.9, 0.4)),
                      "body_offset": off})
    he, hn = math.sin(math.radians(FLOCK_HEADING_DEG)), math.cos(math.radians(FLOCK_HEADING_DEG))
    t_end = 3.0
    ts = np.arange(round(SHOW_FROM_S * fps), round(t_end * fps) + 1) / fps
    rows = []
    for bd in birds:
        r = ac_at(bd["t_event"])
        enu = _body_to_enu(*bd["body_offset"], r.heading_true_deg, r.pitch_deg, r.roll_deg)
        lat0, lon0 = _offset_ll(r.lat_deg, r.lon_deg, enu[0], enu[1])
        h0 = r.h_msl_m + enu[2]
        for t in ts:
            dt = t - bd["t_event"]
            lat, lon = _offset_ll(lat0, lon0, he * GOOSE_SPEED_MS * dt, hn * GOOSE_SPEED_MS * dt)
            visible = int(not (bd["role"] == "hit" and t > bd["t_event"]))
            rows.append((round(t * fps), t, bd["bird"], lon, lat, h0, FLOCK_HEADING_DEG - 90.0, visible))
    pd.DataFrame(rows, columns=["frame", "t_s", "bird", "lon_deg", "lat_deg", "h_msl_m", "ue_yaw", "visible"]) \
        .to_csv(fx / "birds.csv", index=False, float_format="%.7f")

    # --- engines (FDR 1 Hz -> fps, linear: these are slow channels)
    d = load_fdr(ep, t_min)
    t = ac.t_s.to_numpy()
    eng = pd.DataFrame({"frame": np.arange(len(t)), "t_s": t})
    for side, k in (("l", 1), ("r", 2)):
        for col, src in (("n1", f"eng{k}_n1_pct"), ("egt", f"eng{k}_egt_c"), ("ff", f"eng{k}_fuel_flow_pph")):
            eng[f"{col}_{side}"] = np.interp(t, d.t_since_strike_s, d[src].interpolate(limit_direction="both"))
        eng[f"fan_rpm_{side}"] = eng[f"n1_{side}"] * 50.0
        smoke = np.clip(eng[f"ff_{side}"] / 2200.0, 0, 1) * np.clip((eng[f"egt_{side}"] - 650.0) / 230.0, 0, 1)
        eng[f"smoke_{side}"] = np.where(t >= 0, smoke, 0.0)
    eng.to_csv(fx / "engines.csv", index=False, float_format="%.4f")

    meta = {
        "facts": ["Canada geese (migratory), NTSB AAR-10/03 p.49",
                  "remains: left engine >=2 birds, right engine >=1, left No.3 flap track 1",
                  "NTSB 1.14: no in-flight or postaccident fire -> no sustained flames",
                  "engine N1/EGT/fuel flow from the FDR drive smoke and fan speed"],
        "assumptions": {"flock_size": 16, "flock_heading_deg_true": FLOCK_HEADING_DEG, "goose_speed_ms": GOOSE_SPEED_MS,
                        "body_targets_m": BODY_TARGETS, "smoke_model": "clip(ff/2200)*clip((egt-650)/230), t>=0",
                        "fan_rpm": "N1% x 50", "surge_puffs_s": SURGE_PUFFS},
        "birds": birds, "surge_puffs": SURGE_PUFFS,
        "disclosure": "Bird flock and smoke are a reconstruction; positions and smoke look are illustrative.",
    }
    p = fx / "strike_fx.json"
    p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return p
