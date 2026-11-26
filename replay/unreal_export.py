"""Export trajectories to fixed-frame-rate CSVs for the Unreal + Cesium renderer (video_editor/RENDERER_PLAN.md).

    python -m replay.unreal_export                                   # all 6 cells (best flight) + Sully, from the KEEP archive
    python -m replay.unreal_export --runs-dir runs --fps 60
    python -m replay.unreal_export --parquet path/to/flight.parquet --id my_flight

Writes video_editor/us1549/render/flights/<id>.csv (one row per video frame) and manifest.json.

Conventions
- Time 0 = bird strike; frame k is at t = t_start + k / fps. Chip and Sully share the clock.
- Heights are MSL metres, NOT ellipsoid. Google 3D Tiles are WGS84-ellipsoidal (~-32 m geoid here) and their
  surface won't match the sim's ground model to the foot, so the Unreal build step samples the tile surface at
  the manifest's contact point and applies one offset per flight:
      h_ellipsoid = h_msl_m + (tile_surface_h - sim_ground_msl_m)
  That puts every touchdown on the water/runway that is actually rendered. Expect the offset near -32 m;
  anything outside about [-36, -28] means the sample hit a building, a bridge or a hole in the tiles.
- ue_yaw/ue_pitch/ue_roll is an Unreal rotator in the local East-South-Up frame (Cesium's frame):
  yaw = heading_true - 90 (unwrapped, so Sequencer never spins 360), pitch = pitch, roll = roll * ROLL_SIGN.
  ROLL_SIGN is checked in the first test shot (right bank in the data must drop the right wing).
- Position is cubic-Hermite interpolated (Sully's FDR is 1 Hz; linear would show kinks on camera). Discrete
  channels (wow, agent_in_control, phase) use the previous sample.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "runs" / "_archive" / "2026-11-24_pid-autoflare-25M"
OUT = ROOT / "video_editor" / "us1549" / "render"
FT = 0.3048
ROLL_SIGN = 1.0
CELLS = ["hudson-delay35", "hudson-nodelay", "lga-nodelay", "lga-delay35", "teb-nodelay", "teb-delay35"]


def hermite(t_src: np.ndarray, y: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    """Cubic Hermite with finite-difference (Catmull-Rom style) tangents on a non-uniform grid. NaNs in y are
    filled linearly first. Clamped to the source range."""
    y = pd.Series(y, dtype=float).interpolate(limit_direction="both").to_numpy()
    n = len(t_src)
    if n < 3:
        return np.interp(t_dst, t_src, y)
    m = np.empty(n)
    m[1:-1] = (y[2:] - y[:-2]) / (t_src[2:] - t_src[:-2])
    m[0] = (y[1] - y[0]) / (t_src[1] - t_src[0])
    m[-1] = (y[-1] - y[-2]) / (t_src[-1] - t_src[-2])
    td = np.clip(t_dst, t_src[0], t_src[-1])
    i = np.clip(np.searchsorted(t_src, td, side="right") - 1, 0, n - 2)
    h = t_src[i + 1] - t_src[i]
    s = (td - t_src[i]) / h
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    return h00 * y[i] + h10 * h * m[i] + h01 * y[i + 1] + h11 * h * m[i + 1]


def step(t_src: np.ndarray, y: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    i = np.clip(np.searchsorted(t_src, t_dst, side="right") - 1, 0, len(t_src) - 1)
    return np.asarray(y)[i]


def _unwrap_deg(a: np.ndarray) -> np.ndarray:
    a = pd.Series(a, dtype=float).interpolate(limit_direction="both").to_numpy()
    return np.degrees(np.unwrap(np.radians(a)))


def resample(src: pd.DataFrame, fps: float) -> pd.DataFrame:
    """src columns (standardised): t_s, lon_deg, lat_deg, h_msl_m, heading_true_deg, pitch_deg, roll_deg and
    optional elevator_deg, aileron_deg, rudder_deg, flap_deg, slat_deg, gear_pos, speedbrake_pos, ias_kt, vs_fpm,
    agl_ft, wow, agent_in_control."""
    src = src.sort_values("t_s").drop_duplicates("t_s").reset_index(drop=True)
    ts = src.t_s.to_numpy(float)
    n = int(np.floor((ts[-1] - ts[0]) * fps)) + 1
    t = ts[0] + np.arange(n) / fps
    out = pd.DataFrame({"frame": np.arange(n), "t_s": t})
    for c in ("lon_deg", "lat_deg", "h_msl_m", "pitch_deg", "roll_deg"):
        out[c] = hermite(ts, src[c].to_numpy(float), t)
    hdg = hermite(ts, _unwrap_deg(src.heading_true_deg.to_numpy(float)), t)
    out["heading_true_deg"] = np.mod(hdg, 360.0)
    out["ue_yaw"] = hdg - 90.0
    out["ue_pitch"] = out.pitch_deg
    out["ue_roll"] = out.roll_deg * ROLL_SIGN
    for c in ("elevator_deg", "aileron_deg", "rudder_deg", "flap_deg", "slat_deg", "gear_pos", "speedbrake_pos",
              "ias_kt", "vs_fpm", "agl_ft"):
        out[c] = np.interp(t, ts, src[c].interpolate(limit_direction="both").fillna(0.0).to_numpy(float)) if c in src else 0.0
    for c in ("wow", "agent_in_control"):
        out[c] = step(ts, src[c].fillna(0).to_numpy(), t).astype(int) if c in src else 0
    return out


def from_chip(p: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "t_s": p.t_s, "lon_deg": p.lon_deg, "lat_deg": p.lat_deg, "h_msl_m": p.alt_msl_ft * FT,
        "heading_true_deg": p.heading_true_deg, "pitch_deg": p.pitch_deg, "roll_deg": p.roll_deg,
        "elevator_deg": p.elevator_deg, "aileron_deg": p.aileron_deg, "rudder_deg": p.rudder_deg,
        "flap_deg": p.flap_pos_deg, "gear_pos": p.gear_pos, "speedbrake_pos": p.speedbrake_pos,
        "ias_kt": p.airspeed_kcas, "vs_fpm": p.vertical_speed_fpm, "agl_ft": p.alt_agl_ft,
        "wow": (p.wow > 0.5).astype(int), "agent_in_control": (p.agent_in_control > 0.5).astype(int)})


def load_fdr(ep: str = "us1549", t_min: float = 0.0) -> pd.DataFrame:
    """Sully's FDR at 1 Hz from t_min (negative = before the strike; the file starts at -120 s). Same QNH/ISA
    altitude correction as replay.tacview._sully: (pressure alt + 300 ft) x 0.926, clipped at 0."""
    d = pd.read_parquet(ROOT / "scenario" / ep / "ground_truth.parquet")
    d = d[d.t_since_strike_s >= t_min].sort_values("t_since_strike_s").reset_index(drop=True)
    for c in ("lat_deg", "lon_deg", "heading_true_deg_approx", "pressure_alt_ft", "pitch_deg", "roll_deg"):
        d[c] = d[c].interpolate(limit_direction="both")
    d["alt_msl_ft"] = np.clip((d.pressure_alt_ft + 300.0) * 0.926, 0.0, None)
    return d


def from_sully(ep: str = "us1549", t_min: float = 0.0) -> pd.DataFrame:
    d = load_fdr(ep, t_min)
    vs = d.vs_fpm_from_pressure_alt if "vs_fpm_from_pressure_alt" in d else np.gradient(d.alt_msl_ft, d.t_since_strike_s) * 60
    return pd.DataFrame({
        "t_s": d.t_since_strike_s, "lon_deg": d.lon_deg, "lat_deg": d.lat_deg, "h_msl_m": d.alt_msl_ft * FT,
        "heading_true_deg": d.heading_true_deg_approx, "pitch_deg": d.pitch_deg, "roll_deg": d.roll_deg,
        "elevator_deg": (d.elevator_l_deg + d.elevator_r_deg) / 2, "aileron_deg": (d.aileron_l_deg - d.aileron_r_deg) / 2,
        "rudder_deg": d.rudder_deg, "flap_deg": d.flap_pos_deg, "slat_deg": d.slat_pos_deg, "gear_pos": 0.0,
        "ias_kt": d.airspeed_ind_kt, "vs_fpm": vs, "agl_ft": d.radio_alt1_ft,
        "wow": 0, "agent_in_control": 0})


def contact_info(raw: pd.DataFrame, chip_parquet: pd.DataFrame | None) -> dict:
    """First weight-on-wheels/water sample, and the sim's ground height there (MSL - AGL)."""
    c = raw[raw.wow > 0]
    r = c.iloc[0] if len(c) else raw.iloc[-1]
    info = {"contact_t_s": float(r.t_s), "contact_lon_deg": float(r.lon_deg), "contact_lat_deg": float(r.lat_deg),
            "contact_h_msl_m": float(r.h_msl_m), "has_contact": bool(len(c))}
    if chip_parquet is not None:
        q = chip_parquet.iloc[(chip_parquet.t_s - r.t_s).abs().idxmin()]
        info["sim_ground_msl_m"] = float((q.alt_msl_ft - q.alt_agl_ft) * FT)
        info["contact_agl_m"] = float(q.alt_agl_ft * FT)  # CG height above the surface at contact (gear/hull)
    else:
        info["sim_ground_msl_m"] = 0.0  # Sully: the Hudson surface
        info["contact_agl_m"] = None
    return info


def export_one(fid: str, raw: pd.DataFrame, meta: dict, chip: pd.DataFrame | None, fps: float, out_dir: Path) -> dict:
    df = resample(raw, fps)
    path = out_dir / "flights" / f"{fid}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.7f")
    ctrl = raw[raw.agent_in_control > 0]
    return {"id": fid, "csv": str(path.relative_to(out_dir)).replace("\\", "/"), "fps": fps, "frames": len(df),
            "t_start_s": float(df.t_s.iloc[0]), "t_end_s": float(df.t_s.iloc[-1]),
            "agent_takes_control_t_s": float(ctrl.t_s.iloc[0]) if len(ctrl) else None,
            **{k: meta.get(k) for k in ("outcome", "reason", "timesteps", "return", "source")},
            **contact_info(raw, chip)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(ARCHIVE))
    ap.add_argument("--stage", default="waypoints", help="trajectories/best/<stage>.parquet in each run")
    ap.add_argument("--parquet", help="export one trajectory parquet instead of the 6 cells")
    ap.add_argument("--id", help="flight id for --parquet")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--no-sully", action="store_true")
    ap.add_argument("--preroll", type=float, default=30.0,
                    help="seconds of Sully's FDR before the strike (shared prologue: climb out of LGA + geese)")
    a = ap.parse_args()
    out = Path(a.out)
    flights = []
    if a.parquet:
        pq = Path(a.parquet)
        mp = pq.with_suffix(".json")
        meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
        meta["source"] = str(pq)
        p = pd.read_parquet(pq)
        flights.append(export_one(a.id or pq.stem, from_chip(p), meta, p, a.fps, out))
    else:
        for cell in CELLS:
            pq = Path(a.runs_dir) / f"us1549-{cell}-s0" / "trajectories" / "best" / f"{a.stage}.parquet"
            if not pq.exists():
                print(f"skip {cell}: {pq} missing")
                continue
            meta = json.loads(pq.with_suffix(".json").read_text(encoding="utf-8"))
            meta["source"] = str(pq.relative_to(ROOT)).replace("\\", "/")
            p = pd.read_parquet(pq)
            flights.append(export_one(f"chip_{cell.replace('-', '_')}", from_chip(p), meta, p, a.fps, out))
    if not a.no_sully:
        flights.append(export_one("sully_fdr", from_sully(t_min=-a.preroll),
                                  {"outcome": "success", "reason": "ditched (real flight)",
                                   "source": "scenario/us1549/ground_truth.parquet"}, None, a.fps, out))
        from replay.strike_fx import export_fx
        export_fx(out, a.fps, t_min=-a.preroll)
    man = out / "manifest.json"
    man.write_text(json.dumps({"fps": a.fps, "time_zero": "2009-01-15T20:27:11Z (bird strike)",
                               "height_datum": "MSL metres; see replay/unreal_export.py docstring for the tile offset",
                               "rotation": "ue_yaw/ue_pitch/ue_roll in local East-South-Up", "flights": flights},
                              indent=2), encoding="utf-8")
    for f in flights:
        print(f"{f['id']:24s} {f['frames']:5d} frames  {f['t_start_s']:6.1f}-{f['t_end_s']:6.1f} s  "
              f"{f['outcome']}/{f['reason']}  contact {f['contact_t_s']:.1f}s ground {f['sim_ground_msl_m']:.2f} m MSL")
    print(man)


if __name__ == "__main__":
    main()
