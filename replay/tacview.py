"""Export an eval flight (and Sully's real flight) to a Tacview ACMI 2.2 text file.

    python -m replay.tacview --run us1549-hudson-delay35-s0                # best flight of the run's last stage
    python -m replay.tacview --run <run_id> --stage waypoints --out x.acmi
    python -m replay.tacview --parquet path/to/flight.parquet               # any trajectory parquet with the same columns

Open the .acmi in Tacview (the free Starter edition reads text ACMI files). Objects:
  Chip (blue)          the policy's flight, 10 Hz, from the trainer's trajectories/best/<stage>.parquet
  Sully (grey)         the real flight from the FDR (scenario/<ep>/ground_truth.parquet), 1 Hz, strike -> water
  WP nn                the v3 waypoint route of the flight (green = captured, yellow = passed/missed)
Events: bookmark when the agent takes control (35 s-delay cells), message + Landed at the first contact.
Time 0 = the bird strike (2009-01-15 20:27:11 UTC); both flights share that clock.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FT = 0.3048
KT = 0.514444

CHIP, SULLY, WP0 = 0x101, 0x102, 0x200


def _num(v, d=2):
    return "" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{float(v):.{d}f}"


def _sully(ep: str) -> pd.DataFrame:
    """Sully's FDR at 1 Hz from the strike. Altitude MSL with the same QNH/ISA correction the route uses
    ((pressure alt + 300 ft) x 0.926, clipped at 0); position gaps interpolated."""
    d = pd.read_parquet(ROOT / "scenario" / ep / "ground_truth.parquet")
    d = d[d.t_since_strike_s >= 0].sort_values("t_since_strike_s").reset_index(drop=True)
    for c in ("lat_deg", "lon_deg", "heading_true_deg_approx", "pressure_alt_ft", "pitch_deg", "roll_deg"):
        d[c] = d[c].interpolate(limit_direction="both")
    d["alt_msl_ft"] = np.clip((d.pressure_alt_ft + 300.0) * 0.926, 0.0, None)
    return d


def _strike_utc(ep: str) -> dt.datetime:
    d = pd.read_parquet(ROOT / "scenario" / ep / "ground_truth.parquet", columns=["t_since_strike_s", "utc_s_since_midnight"])
    s = float(d.loc[d.t_since_strike_s.abs().idxmin(), "utc_s_since_midnight"])
    return dt.datetime(2009, 1, 15, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=s)


def export(flight: pd.DataFrame, meta: dict, out: Path, ep: str = "us1549", title: str = "", with_sully: bool = True) -> Path:
    t0 = _strike_utc(ep)
    frames: dict[float, list[str]] = {}

    def add(t: float, line: str):
        frames.setdefault(round(float(t), 2), []).append(line)

    # --- Chip
    first = True
    landed = None
    for r in flight.itertuples(index=False):
        t = r.t_s
        T = f"{r.lon_deg:.7f}|{r.lat_deg:.7f}|{r.alt_msl_ft * FT:.1f}|{r.roll_deg:.1f}|{r.pitch_deg:.1f}|{r.heading_true_deg:.1f}"
        props = [f"T={T}", f"IAS={_num(r.airspeed_kcas * KT)}", f"TAS={_num(r.airspeed_ktas * KT)}", f"AOA={_num(r.aoa_deg, 1)}",
                 f"AGL={_num(r.alt_agl_ft * FT, 1)}", f"VerticalGForce={_num(r.nz_g)}",
                 f"LandingGear={_num(r.gear_pos)}", f"Flaps={_num(min(max(r.flap_pos_deg / 40.0, 0.0), 1.0))}"]
        if first:
            props += ["Type=Air+FixedWing", "Name=A320", "Pilot=Chip (PPO)", "CallSign=Cactus 1549 AI", "Color=Blue",
                      "Coalition=Chip"]
            first = False
        add(t, f"{CHIP:x}," + ",".join(p for p in props if not p.endswith("=")))
        if landed is None and bool(getattr(r, "on_ground", False)):
            landed = t
    ctrl = flight[flight.agent_in_control > 0.5]
    if len(ctrl) and ctrl.t_s.iloc[0] > 1.0:
        add(ctrl.t_s.iloc[0], f"0,Event=Bookmark|{CHIP:x}|Agent takes control (crew inputs replayed until here)")
    t_end = float(flight.t_s.iloc[-1])
    msg = f"{meta.get('outcome', '?')}: {meta.get('reason', '')}".replace(",", " ")
    last = flight.iloc[-1]
    msg += f" · sink {abs(last.vertical_speed_fpm):.0f} fpm · {last.airspeed_kcas:.0f} KCAS · pitch {last.pitch_deg:.1f} · roll {last.roll_deg:.1f}"
    add(landed if landed is not None else t_end, f"0,Event=Message|{CHIP:x}|{msg}")
    add(landed if landed is not None else t_end, f"0,Event=Landed|{CHIP:x}|")

    # --- Sully
    if with_sully:
        s = _sully(ep)
        for i, r in enumerate(s.itertuples(index=False)):
            T = f"{r.lon_deg:.7f}|{r.lat_deg:.7f}|{r.alt_msl_ft * FT:.1f}|{r.roll_deg:.1f}|{r.pitch_deg:.1f}|{r.heading_true_deg_approx:.1f}"
            props = [f"T={T}", f"IAS={_num(r.airspeed_ind_kt * KT)}", f"AOA={_num(r.aoa_l_deg, 1)}",
                     f"AGL={_num(r.radio_alt1_ft * FT, 1)}", f"VerticalGForce={_num(r.nz_g)}",
                     f"Flaps={_num(min(max((r.flap_pos_deg if r.flap_pos_deg == r.flap_pos_deg else 0.0) / 40.0, 0.0), 1.0))}",
                     "LandingGear=0"]
            if i == 0:
                props += ["Type=Air+FixedWing", "Name=A320", "Pilot=Sully (FDR)", "CallSign=Cactus 1549", "Color=Grey",
                          "Coalition=Real flight"]
            add(r.t_since_strike_s, f"{SULLY:x}," + ",".join(p for p in props if not p.endswith("=")))
        add(float(s.t_since_strike_s.iloc[-1]), f"0,Event=Landed|{SULLY:x}|Sully ditches in the Hudson")

    # --- waypoints (static, shown for the whole flight)
    route = meta.get("route") or []
    cap = set(meta.get("route_captured") or [])
    skipped = int(meta.get("route_skipped") or 0)
    for i, (lat, lon, h_ft) in enumerate(route):
        last_wp = i == len(route) - 1
        color = "Green" if i in cap else ("Grey" if i < skipped else ("Red" if last_wp else "Yellow"))
        name = "Touchdown point" if last_wp else f"WP {i + 1:02d}"
        add(0.0, f"{WP0 + i:x},T={lon:.7f}|{lat:.7f}|{h_ft * FT:.1f},Type=Navaid+Static+Waypoint,Name={name},Color={color}")

    lines = ["FileType=text/acmi/tacview", "FileVersion=2.2",
             f"0,ReferenceTime={t0.strftime('%Y-%m-%dT%H:%M:%SZ')}",
             f"0,Title={title or 'US1549 replay'}", "0,Author=Can AI (replay/tacview.py)",
             "0,Comments=Time 0 = bird strike. Blue = Chip (policy). Grey = Sully (FDR). Waypoints green = captured."]
    for t in sorted(frames):
        lines.append(f"#{t:.2f}")
        lines += frames[t]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="run id under runs/ (uses trajectories/best/<stage>.parquet)")
    ap.add_argument("--stage", default=None, help="stage name (default: the newest best file)")
    ap.add_argument("--parquet", help="any trajectory parquet instead of --run")
    ap.add_argument("--out", help="output .acmi (default: runs/<run>/tacview/<stage>_<outcome>_<steps>.acmi)")
    ap.add_argument("--no-sully", action="store_true")
    a = ap.parse_args()
    if a.parquet:
        pq = Path(a.parquet)
        mp = pq.with_suffix(".json")
        meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
        out = Path(a.out) if a.out else pq.with_suffix(".acmi")
        title = pq.stem
    else:
        if not a.run:
            ap.error("--run or --parquet is required")
        b = ROOT / "runs" / a.run / "trajectories" / "best"
        cands = [b / f"{a.stage}.parquet"] if a.stage else sorted(b.glob("*.parquet"), key=lambda p: p.stat().st_mtime)
        pq = cands[-1]
        meta = json.loads(pq.with_suffix(".json").read_text(encoding="utf-8"))
        steps = f"{meta.get('timesteps', 0) / 1e6:.2f}M"
        out = Path(a.out) if a.out else ROOT / "runs" / a.run / "tacview" / f"{pq.stem}_{meta.get('outcome', 'x')}_{steps}.acmi"
        title = f"{a.run} · {pq.stem} · {meta.get('outcome')} · {steps} steps · return {meta.get('return', 0):.2f}"
    flight = pd.read_parquet(pq)
    p = export(flight, meta, out, title=title, with_sully=not a.no_sully)
    print(p)


if __name__ == "__main__":
    main()
