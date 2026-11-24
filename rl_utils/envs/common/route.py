"""Waypoint routes (human decision 2026-11-23, reward v3): a sequence of 3D waypoints from the agent's start to the goal.

Route(points)          points = [(x_east_m, y_north_m, alt_agl_ft), ...], the last one is the touchdown point.
route.update(x, y, h)  advances past every waypoint the aircraft has PASSED (crossed the line through the waypoint,
                       perpendicular to the route there), captured or not -- a missed waypoint is never revisited.
                       A pass counts as CAPTURED when, at the crossing, the horizontal miss <= capture_lateral_m and the
                       height error <= capture_alt_ft. Returns (n_passed_now, n_captured_now).
route.remaining_m(x, y, h)  3D distance to the current waypoint + the route length after it (0 once all are passed).

Route sources:
  fdr_route(...)    hudson: Sully's FDR ground track and altitude, resampled every `spacing_m` along track
  dubins_route(...) runways: shortest Dubins path (min turn radius) from the start pose to the final-approach point
                    (FAP) on the goal's extended centreline, then the straight final to the touchdown point, resampled
                    every `spacing_m`; heights fall linearly with path length from the start AGL to 0 at touchdown.
"""
from __future__ import annotations

import math

import numpy as np


class Route:
    def __init__(self, points: list[tuple[float, float, float]], capture_lateral_m: float, capture_alt_ft: float):
        assert len(points) >= 2
        self.pts = np.asarray(points, dtype=np.float64)
        self.n = len(points)
        self.cap_lat, self.cap_alt = float(capture_lateral_m), float(capture_alt_ft)
        xy = self.pts[:, :2]
        # direction of travel at each waypoint: centred difference (one-sided at the ends)
        t = np.zeros_like(xy)
        t[1:-1] = xy[2:] - xy[:-2]
        t[0] = xy[1] - xy[0]
        t[-1] = xy[-1] - xy[-2]
        self.tan = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        leg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        self.after = np.concatenate([np.cumsum(leg[::-1])[::-1], [0.0]])   # route length from waypoint i to the end
        self.length_m = float(self.after[0])
        self.idx = 0
        self.passed = 0
        self.captured = 0
        self.captured_idx: list[int] = []
        self.skipped = 0

    def reset_progress(self, x: float, y: float, h_ft: float) -> None:
        """Start of an episode: skip the waypoints already behind the start position (no capture credit)."""
        self.idx = self.passed = self.captured = 0
        self.captured_idx: list[int] = []
        while self.idx < self.n and self._is_passed(x, y):
            self.idx += 1
        self.skipped = self.idx

    def _is_passed(self, x: float, y: float) -> bool:
        w, t = self.pts[self.idx], self.tan[self.idx]
        return (x - w[0]) * t[0] + (y - w[1]) * t[1] >= 0.0

    def update(self, x: float, y: float, h_ft: float) -> tuple[int, int]:
        n_pass = n_cap = 0
        while self.idx < self.n and self._is_passed(x, y):
            w = self.pts[self.idx]
            if math.hypot(x - w[0], y - w[1]) <= self.cap_lat and abs(h_ft - w[2]) <= self.cap_alt:
                n_cap += 1
                self.captured_idx.append(self.idx)
            n_pass += 1
            self.idx += 1
        self.passed += n_pass
        self.captured += n_cap
        return n_pass, n_cap

    @property
    def done(self) -> bool:
        return self.idx >= self.n

    def current(self) -> np.ndarray | None:
        return None if self.done else self.pts[self.idx]

    def peek(self, k: int) -> np.ndarray | None:
        j = self.idx + k
        return self.pts[j] if j < self.n else None

    def d3_m(self, x: float, y: float, h_ft: float, k: int = 0) -> float:
        w = self.peek(k)
        if w is None:
            return 0.0
        return math.sqrt((x - w[0]) ** 2 + (y - w[1]) ** 2 + ((h_ft - w[2]) * 0.3048) ** 2)

    def remaining_m(self, x: float, y: float, h_ft: float) -> float:
        if self.done:
            return 0.0
        return self.d3_m(x, y, h_ft) + float(self.after[self.idx])

    def cross_track_m(self, x: float, y: float) -> float:
        """Signed lateral offset from the current leg (+ = right of the direction of travel)."""
        if self.done:
            return 0.0
        a = self.pts[max(self.idx - 1, 0), :2]
        b = self.pts[self.idx, :2]
        d = b - a
        L = float(np.linalg.norm(d))
        if L < 1e-6:
            d, L = self.tan[self.idx], 1.0
        return float(((x - a[0]) * d[1] - (y - a[1]) * d[0]) / L)

    def leg_heading_deg(self) -> float:
        t = self.tan[min(self.idx, self.n - 1)]
        return math.degrees(math.atan2(t[0], t[1])) % 360.0


def resample_polyline(xy: np.ndarray, h: np.ndarray, spacing_m: float) -> list[tuple[float, float, float]]:
    """Points every `spacing_m` of path length along a polyline (the first point is NOT included, the last one is)."""
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    L = s[-1]
    n = max(int(math.ceil(L / spacing_m)), 1)
    out = []
    for i in range(1, n + 1):
        si = L * i / n
        out.append((float(np.interp(si, s, xy[:, 0])), float(np.interp(si, s, xy[:, 1])), float(np.interp(si, s, h))))
    return out


def fdr_route(frame, gt_path, spacing_m: float, aim_xy: tuple[float, float]) -> list[tuple[float, float, float]]:
    """Hudson: the real flight path from the bird strike (t = 0) to Sully's touchdown. Altitude: FDR pressure altitude
    corrected for QNH 30.25 / ISA-21 the same way the env's start altitude is ((p_alt + 300 ft) x 0.926: 2,755 ft ->
    2,830 ft MSL at the strike, ~0 ft at the water contact), clipped at 0. The last waypoint is the env's aim point."""
    import pandas as pd
    d = pd.read_parquet(gt_path, columns=["t_since_strike_s", "lat_deg", "lon_deg", "pressure_alt_ft"])
    d = d[d.t_since_strike_s >= 0.0].dropna()
    xy = np.array([frame.to_xy(a, b) for a, b in zip(d.lat_deg, d.lon_deg)])
    h = np.clip((d.pressure_alt_ft.to_numpy() + 300.0) * 0.926, 0.0, None)
    xy = np.vstack([xy, aim_xy])
    h = np.concatenate([h, [0.0]])
    keep = np.concatenate([[True], np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1.0])   # drop repeated fixes
    return resample_polyline(xy[keep], h[keep], spacing_m)


# ----------------------------------------------------------------------------------------------------------------------
# Dubins paths (math frame: x east, y north, theta = counter-clockwise from east)
# ----------------------------------------------------------------------------------------------------------------------
def _mod2pi(a: float) -> float:
    return a % (2.0 * math.pi)


def _dubins_words(alpha: float, beta: float, d: float):
    sa, sb, ca, cb, cab = math.sin(alpha), math.sin(beta), math.cos(alpha), math.cos(beta), math.cos(alpha - beta)
    out = []
    p2 = 2 + d * d - 2 * cab + 2 * d * (sa - sb)                    # LSL
    if p2 >= 0:
        tmp = math.atan2(cb - ca, d + sa - sb)
        out.append(("LSL", _mod2pi(-alpha + tmp), math.sqrt(p2), _mod2pi(beta - tmp)))
    p2 = 2 + d * d - 2 * cab + 2 * d * (sb - sa)                    # RSR
    if p2 >= 0:
        tmp = math.atan2(ca - cb, d - sa + sb)
        out.append(("RSR", _mod2pi(alpha - tmp), math.sqrt(p2), _mod2pi(-beta + tmp)))
    p2 = -2 + d * d + 2 * cab + 2 * d * (sa + sb)                   # LSR
    if p2 >= 0:
        p = math.sqrt(p2)
        tmp = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2.0, p)
        out.append(("LSR", _mod2pi(-alpha + tmp), p, _mod2pi(-_mod2pi(beta) + tmp)))
    p2 = -2 + d * d + 2 * cab - 2 * d * (sa + sb)                   # RSL
    if p2 >= 0:
        p = math.sqrt(p2)
        tmp = math.atan2(ca + cb, d - sa - sb) - math.atan2(2.0, p)
        out.append(("RSL", _mod2pi(alpha - tmp), p, _mod2pi(beta - tmp)))
    tmp = (6.0 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8.0         # RLR
    if abs(tmp) <= 1:
        p = _mod2pi(2 * math.pi - math.acos(tmp))
        t = _mod2pi(alpha - math.atan2(ca - cb, d - sa + sb) + p / 2.0)
        out.append(("RLR", t, p, _mod2pi(alpha - beta - t + p)))
    tmp = (6.0 - d * d + 2 * cab + 2 * d * (sb - sa)) / 8.0         # LRL
    if abs(tmp) <= 1:
        p = _mod2pi(2 * math.pi - math.acos(tmp))
        t = _mod2pi(-alpha - math.atan2(ca - cb, d + sa - sb) + p / 2.0)
        out.append(("LRL", t, p, _mod2pi(_mod2pi(beta) - alpha - t + p)))
    return out


def dubins_path(x0, y0, hdg0_deg, x1, y1, hdg1_deg, radius_m: float, step_m: float = 50.0) -> np.ndarray:
    """Shortest Dubins path between two poses (compass headings), sampled every ~step_m. Returns an (n, 2) array."""
    th0, th1 = math.radians(90.0 - hdg0_deg), math.radians(90.0 - hdg1_deg)
    dx, dy = x1 - x0, y1 - y0
    D = math.hypot(dx, dy)
    d = D / radius_m
    phi = math.atan2(dy, dx)
    alpha, beta = _mod2pi(th0 - phi), _mod2pi(th1 - phi)
    words = _dubins_words(alpha, beta, d)
    if not words:
        raise ValueError("no Dubins path")
    word, *segs = min(words, key=lambda w: w[1] + w[2] + w[3])
    pts = [(x0, y0)]
    x, y, th = x0, y0, th0
    for kind, length in zip(word, segs):
        L = length * radius_m
        n = max(int(math.ceil(L / step_m)), 1)
        for _ in range(n):
            ds = L / n
            if kind == "S":
                x += ds * math.cos(th)
                y += ds * math.sin(th)
            else:
                k = 1.0 if kind == "L" else -1.0
                dth = k * ds / radius_m
                x += radius_m * k * (math.sin(th + dth) - math.sin(th))
                y += radius_m * k * (-math.cos(th + dth) + math.cos(th))
                th += dth
            pts.append((x, y))
    return np.asarray(pts)


def dubins_route(x0, y0, hdg0_deg, h0_ft, fap_xy, td_xy, rwy_hdg_deg, radius_m: float,
                 spacing_m: float) -> list[tuple[float, float, float]]:
    turn = dubins_path(x0, y0, hdg0_deg, fap_xy[0], fap_xy[1], rwy_hdg_deg, radius_m)
    xy = np.vstack([turn, np.asarray(td_xy, dtype=np.float64)[None, :]])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    h = max(h0_ft, 0.0) * (1.0 - s / s[-1])          # linear glide profile to 0 ft at the touchdown point
    return resample_polyline(xy, h, spacing_m)
