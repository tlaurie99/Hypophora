"""Waypoint routes (human decision 2026-11-23, reward v3): a sequence of 3D waypoints from the agent's start to the goal.

Route(points)          points = [(x_east_m, y_north_m, alt_agl_ft), ...], the last one is the touchdown point.
route.update(x, y, h)  advances past a waypoint once the aircraft has PASSED it (crossed the line through the waypoint,
                       perpendicular to the route there, within pass_max_m of it), captured or not -- a missed waypoint
                       is never revisited; crossing a later waypoint's line re-syncs the route there.
                       A pass counts as CAPTURED when, at the crossing, the horizontal miss <= capture_lateral_m and the
                       height error <= capture_alt_ft. Returns (n_passed_now, n_captured_now).
                       route.last_credit (human, 2026-11-23): graded capture credit of THIS update, in [0, 1]:
                       1 - sqrt((miss / capture_lateral_m)^2 + (height error / capture_alt_ft)^2), floored at 0 -- 1 on
                       the route point, falling linearly to 0 at the edge of the capture ellipse (0 in the box corners).
route.remaining_m(x, y, h)  3D distance to the current waypoint + the route length after it (0 once all are passed).
route.update_track(x, y, h) v3.2 (human, 2026-11-24): position relative to the CURRENT LEG (previous waypoint, or the
                       takeover pose, -> current waypoint): cross-track (m), height error vs the leg's height at that
                       point (ft), normalised miss m = sqrt((xtk / capture_lateral_m)^2 + (dh / capture_alt_ft)^2), and
                       the along-route position s. Route progress is credited ONLY inside the leg cylinder (m <= 1) and
                       graded by centrality: credit += (s - s_max) x (1 - m) for new forward distance (s > s_max, the
                       high-water mark). s_max advances inside or outside the cylinder, so distance flown off the track
                       is forfeited for good and going back and forth pays nothing. Each step's credit is capped at the distance
                       actually flown, so a shortcut that skips waypoints never pays for the route it skipped.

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
    """Review B (2026-11-23) M2: a waypoint is passed only by CROSSING its line (perpendicular to the route) within
    `pass_max_m` of it -- an abeam pass kilometres away does not count. If the aircraft crosses a LATER waypoint's line
    (shortcut), the route re-syncs there and the skipped ones count as passed-not-captured. The last waypoint (touchdown
    point) is never passed by crossing: it stays the target until the episode ends (contact)."""

    def __init__(self, points: list[tuple[float, float, float]], capture_lateral_m: float, capture_alt_ft: float,
                 pass_max_m: float = 1500.0, start_xy: tuple[float, float] | None = None):
        assert len(points) >= 2
        self.pts = np.asarray(points, dtype=np.float64)
        self.n = len(points)
        self.cap_lat, self.cap_alt, self.pass_max = float(capture_lateral_m), float(capture_alt_ft), float(pass_max_m)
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
        self.start_xy = np.asarray(start_xy if start_xy is not None else xy[0], dtype=np.float64)
        self.idx = self.passed = self.captured = self.skipped = 0
        self.captured_idx: list[int] = []
        self.last_credit = self.credit_total = 0.0
        self._prev = self.start_xy.copy()
        self._track_init(float(self.start_xy[0]), float(self.start_xy[1]), float(self.pts[0, 2]))

    @property
    def capturable(self) -> int:
        """Waypoints that can pay a capture bonus this episode: all but the touchdown point and the skipped ones."""
        return max(self.n - 1 - self.skipped, 1)

    def _dots(self, x: float, y: float) -> np.ndarray:
        return (x - self.pts[:, 0]) * self.tan[:, 0] + (y - self.pts[:, 1]) * self.tan[:, 1]

    def reset_progress(self, x: float, y: float, h_ft: float) -> None:
        """Start of an episode: skip the waypoints already behind the start position (no capture credit)."""
        self.idx = self.passed = self.captured = 0
        self.captured_idx = []
        self.last_credit = self.credit_total = 0.0
        d = self._dots(x, y)
        while self.idx < self.n - 1 and d[self.idx] >= 0.0:
            self.idx += 1
        self.skipped = self.idx
        self._prev = np.array([x, y], dtype=np.float64)
        self._track_init(x, y, h_ft)

    # ------------------------------------------------------------------------------------------------------------------
    # v3.2: leg cylinder + high-water-mark progress
    # ------------------------------------------------------------------------------------------------------------------
    def _track_init(self, x: float, y: float, h_ft: float) -> None:
        """Track polyline Q = takeover pose + the waypoints still ahead; leg i of Q ends at waypoint skipped + i."""
        self.q = np.vstack([[x, y, max(h_ft, 0.0)], self.pts[self.skipped:]])
        seg = np.linalg.norm(np.diff(self.q[:, :2], axis=0), axis=1)
        self.q_cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.track_len_m = max(float(self.q_cum[-1]), 1.0)
        self.s_max = 0.0
        self.track_credit_m = 0.0
        self.last_xtk_m = self.last_dh_ft = self.last_miss = 0.0
        self.last_s_m = 0.0
        self._track_prev = np.array([x, y], dtype=np.float64)

    def track(self, x: float, y: float, h_ft: float) -> tuple[float, float, float, float]:
        """(s, xtk, dh, miss) on the current leg. s = along-route position (m from takeover, clipped to the leg),
        xtk = signed lateral offset (+ = right of the leg), dh = own height - the leg's height there (+ = above),
        miss = sqrt((xtk / capture_lateral_m)^2 + (dh / capture_alt_ft)^2)."""
        i = min(max(self.idx - self.skipped, 0), len(self.q) - 2)
        a, b = self.q[i], self.q[i + 1]
        d = b[:2] - a[:2]
        L = float(np.hypot(*d))
        if L < 1e-6:
            d, L = self.tan[min(self.idx, self.n - 1)], 1.0
        u = ((x - a[0]) * d[0] + (y - a[1]) * d[1]) / (L * L)
        uc = min(max(u, 0.0), 1.0)
        xtk = ((x - a[0]) * d[1] - (y - a[1]) * d[0]) / L
        if u < 0.0:     # behind the leg start: the offset is the distance from that point, not from its extension
            xtk = math.copysign(math.hypot(x - a[0], y - a[1]), xtk if xtk != 0.0 else 1.0)
        elif u > 1.0:
            xtk = math.copysign(math.hypot(x - b[0], y - b[1]), xtk if xtk != 0.0 else 1.0)
        dh = h_ft - (a[2] + uc * (b[2] - a[2]))
        s = float(self.q_cum[i] + uc * L)
        return s, float(xtk), float(dh), math.hypot(xtk / self.cap_lat, dh / self.cap_alt)

    def update_track(self, x: float, y: float, h_ft: float) -> float:
        """Call once per step AFTER update(). Returns the progress credit of this step (m of route, graded)."""
        s, xtk, dh, miss = self.track(x, y, h_ft)
        flown = math.hypot(x - self._track_prev[0], y - self._track_prev[1])
        self._track_prev = np.array([x, y], dtype=np.float64)
        gain = 0.0
        if s > self.s_max:
            # capped at the distance flown this step: a jump in s (a shortcut that re-syncs past skipped waypoints)
            # never pays for the route it skipped
            gain = min(s - self.s_max, flown) * max(0.0, 1.0 - miss)
            self.s_max = s
        self.track_credit_m += gain
        self.last_s_m, self.last_xtk_m, self.last_dh_ft, self.last_miss = s, xtk, dh, miss
        return gain

    def update(self, x: float, y: float, h_ft: float) -> tuple[int, int]:
        p0 = self._prev
        d0, d1 = self._dots(*p0), self._dots(x, y)
        self._prev = np.array([x, y], dtype=np.float64)
        self.last_credit = 0.0
        hit, miss = None, 0.0
        for j in range(self.n - 2, self.idx - 1, -1):          # the most advanced crossing wins (re-sync)
            if d0[j] < 0.0 <= d1[j]:
                f = -d0[j] / (d1[j] - d0[j])                     # where the step crossed the waypoint's line
                m = math.hypot(p0[0] + f * (x - p0[0]) - self.pts[j, 0], p0[1] + f * (y - p0[1]) - self.pts[j, 1])
                if m <= self.pass_max:
                    hit, miss = j, m
                    break
        if hit is None:
            # review A #1: stuck behind a waypoint missed by > pass_max (no crossing near it) -> re-sync to the leg the
            # aircraft is now closest to; the skipped waypoints count as passed, not captured
            if self.idx < self.n - 1 and math.hypot(x - self.pts[self.idx, 0], y - self.pts[self.idx, 1]) > self.pass_max:
                k = self._closest_leg(x, y, h_ft)[0]
                if k >= self.idx:
                    n_pass = min(k, self.n - 2) - self.idx + 1
                    self.idx += n_pass
                    self.passed += n_pass
                    return n_pass, 0
            return 0, 0
        w = self.pts[hit]
        n_cap = int(miss <= self.cap_lat and abs(h_ft - w[2]) <= self.cap_alt)
        if n_cap:
            self.captured_idx.append(hit)
            self.last_credit = max(0.0, 1.0 - math.hypot(miss / self.cap_lat, (h_ft - w[2]) / self.cap_alt))
            self.credit_total += self.last_credit
        n_pass = hit - self.idx + 1
        self.idx = hit + 1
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

    def _closest_leg(self, x: float, y: float, h_ft: float) -> tuple[int, float]:
        """(k, remaining). k: the leg (pts[k] -> pts[k+1]; k = idx-1 is takeover/previous waypoint -> pts[idx]) at or
        after the current one that is horizontally CLOSEST (re-sync). remaining: min over those legs of the 3D offset
        from its closest point + the route length from there to the end."""
        best_k, best, best_off = self.idx, math.inf, math.inf
        for k in range(self.idx - 1, self.n - 1):
            a = self.pts[k] if k >= 0 else np.array([*self.start_xy, self.pts[0, 2]])
            b = self.pts[k + 1]
            ab = b[:2] - a[:2]
            L = float(np.hypot(*ab))
            u = 0.0 if L < 1e-9 else float(np.clip(((x - a[0]) * ab[0] + (y - a[1]) * ab[1]) / (L * L), 0.0, 1.0))
            px, py, ph = a[0] + u * ab[0], a[1] + u * ab[1], a[2] + u * (b[2] - a[2])
            off = math.sqrt((x - px) ** 2 + (y - py) ** 2 + ((h_ft - ph) * 0.3048) ** 2)
            rem = off + (1.0 - u) * L + float(self.after[k + 1])
            best = min(best, rem)
            hoff = math.hypot(x - px, y - py)
            if hoff < best_off:
                best_k, best_off = k, hoff
        return best_k, best

    def remaining_m(self, x: float, y: float, h_ft: float) -> float:
        """Review A #1: 3D offset from the closest point on the remaining route + the route length after that point
        (was: distance to the current waypoint + the length after it, which pointed BACK at a missed waypoint)."""
        if self.done:
            return 0.0
        return self._closest_leg(x, y, h_ft)[1]

    def cross_track_m(self, x: float, y: float) -> float:
        """Signed lateral offset from the current leg (+ = right of the direction of travel); leg 0 starts at takeover."""
        if self.done:
            return 0.0
        a = self.pts[self.idx - 1, :2] if self.idx > 0 else self.start_xy
        b = self.pts[self.idx, :2]
        d = b - a
        L = float(np.linalg.norm(d))
        if L < 1e-6:
            d, L = self.tan[self.idx], 1.0
        return float(((x - a[0]) * d[1] - (y - a[1]) * d[0]) / L)

    def course_ref_deg(self, x: float, y: float) -> float:
        """Route direction at the aircraft's projected position on the current leg (autopilot course reference).

        Interpolated along the leg from the tangent at its start (previous waypoint; on leg 0 the takeover -> first
        waypoint direction) to the tangent at its end (the current waypoint), so it is continuous when a waypoint is
        passed (review A2: the old reference, the tangent AT the next waypoint, jumped by up to 36 deg per waypoint
        and pointed ~50 deg off the aircraft's track at takeover)."""
        if self.done:
            t = self.tan[-1]
            return math.degrees(math.atan2(t[0], t[1])) % 360.0
        a = self.pts[self.idx - 1, :2] if self.idx > 0 else self.start_xy
        b = self.pts[self.idx, :2]
        d = b - a
        L2 = float(d @ d)
        if self.idx > 0:
            ta = self.tan[self.idx - 1]
        else:
            ta = d / math.sqrt(L2) if L2 > 1e-6 else self.tan[0]
        tb = self.tan[self.idx]
        s = 0.0 if L2 < 1e-6 else min(max(((x - a[0]) * d[0] + (y - a[1]) * d[1]) / L2, 0.0), 1.0)
        v = (1.0 - s) * ta + s * tb
        if float(v @ v) < 1e-12:
            v = tb
        return math.degrees(math.atan2(v[0], v[1])) % 360.0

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
                 spacing_m: float, glide_ratio: float = 16.0) -> list[tuple[float, float, float]]:
    turn = dubins_path(x0, y0, hdg0_deg, fap_xy[0], fap_xy[1], rwy_hdg_deg, radius_m)
    xy = np.vstack([turn, np.asarray(td_xy, dtype=np.float64)[None, :]])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    h0 = max(h0_ft, 0.0)
    # linear profile to 0 ft AT the touchdown point. Review B M1 proposed a 1:16 glide that hits 0 ft before the runway in
    # TEB; review A #2 rejected it (sim glide ~19:1 + ~1,100 ft of energy from 219 kt -> touchdown speed reaches ~22 km vs
    # TEB's 19.3 km route, and 0 ft waypoints short of the runway would pay for landing short). glide_ratio is unused.
    h = h0 * (1.0 - s / s[-1])
    return resample_polyline(xy, h, spacing_m)


# ----------------------------------------------------------------------------------------------------------------------
# v3.2 (human, 2026-11-24): flyable waypoint heights from the simulator's own glide
# ----------------------------------------------------------------------------------------------------------------------
G_MPS2, KT_TO_MPS, M_TO_FT = 9.80665, 0.514444, 3.28084
GLIDE_SPEED_KCAS = 205.0                        # env best_glide_kcas_ref
# [A] measured 2026-11-24 in the env (lga-nodelay start, gear up, flaps 0, speed held at 205 KCAS, constant bank):
# total-energy glide ratio 16.4 wings level, 16.2 at 20 deg, 13.6 at 35 deg (the Dubins radius at 205 kt); 45 deg is
# an extrapolation.
GLIDE_RATIO_BANK_DEG = (0.0, 20.0, 35.0, 45.0)
GLIDE_RATIO_VALUES = (16.4, 16.2, 13.6, 11.0)
FLYABLE_FLOOR_FT = 300.0                        # [A] below this the reachable height no longer defines a waypoint
GEAR_DOWN_GLIDE_RATIO = 9.4                     # [A] measured the same way, gear down (auto below 1,000 ft on runway cells)
FINAL_M = 3000.0                                # env FAP_BEFORE_TD_M: the straight final
TOUCHDOWN_KCAS = 130.0                          # [A] speed at touchdown (runway approach / hudson CAS cap 131 kt)


def _ke_ft(kcas: float) -> float:
    v = kcas * KT_TO_MPS
    return v * v / (2.0 * G_MPS2) * M_TO_FT


def leg_glide_ratios(xy: np.ndarray, speed_kcas: float = GLIDE_SPEED_KCAS) -> np.ndarray:
    """Glide ratio of each leg xy[i] -> xy[i+1]: the bank a coordinated turn needs at `speed_kcas` for the leg's
    curvature (half of the heading change at each end vertex over the leg length), mapped through the measured table."""
    d = np.diff(xy, axis=0)
    L = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
    hdg = np.arctan2(d[:, 0], d[:, 1])
    turn = np.abs((np.diff(hdg) + np.pi) % (2.0 * np.pi) - np.pi)          # at interior vertices
    t = np.zeros(len(L) + 1)
    t[1:-1] = turn
    kappa = 0.5 * (t[:-1] + t[1:]) / L
    v = speed_kcas * KT_TO_MPS
    bank = np.degrees(np.arctan(v * v * kappa / G_MPS2))
    return np.interp(bank, GLIDE_RATIO_BANK_DEG, GLIDE_RATIO_VALUES)


def flyable_heights(start_xy, start_h_ft: float, start_kcas: float, pts: list[tuple[float, float, float]],
                    runway: bool) -> tuple[list[tuple[float, float, float]], dict]:
    """Waypoint heights a best-glide aircraft can actually fly, along the track takeover -> pts (pts = waypoints ahead,
    the last one is the touchdown point, kept at its height).

      avail(s)   = start_h + KE(start speed) - integral of ds / glide_ratio(leg) - KE(v(s))     (what is reachable)
                   v(s) = 205 kt until the last 3 km, then slowing linearly to 130 kt at touchdown (the speed traded
                   for height on the final); runways: gear-down ratio 9.4 on the last 3 km
      needed(s)  = integral from s to touchdown of ds / glide_ratio(leg)        (runways: best glide into touchdown;
                   on the 3 km straight final this is ~600 ft at the FAP, the env's FAP height)
      nominal(s) = runways: max(needed, the v3.0 straight line to 0 ft at touchdown); hudson: Sully's FDR height
      height     = nominal         if avail >= nominal              (the nominal path is flyable)
                   avail           if FLOOR <= avail < nominal      (fly the best glide instead)
                   nominal         if avail < FLOOR                 (cannot be reached: kept out of reach, so a waypoint
                                                                     never pays for a low pass short of the target)"""
    P = np.asarray(pts, dtype=np.float64)
    xy = np.vstack([np.asarray(start_xy, dtype=np.float64)[None, :], P[:, :2]])
    ratio = leg_glide_ratios(xy)
    L = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    cost = L * M_TO_FT / ratio                                            # ft of energy height per leg (clean)
    d_td = np.concatenate([np.cumsum(L[::-1])[::-1][1:], [0.0]])          # track distance from pts[k] to touchdown
    ratio_e = ratio.copy()
    if runway:
        ratio_e = np.where(d_td + 0.5 * L <= FINAL_M, np.minimum(ratio, GEAR_DOWN_GLIDE_RATIO), ratio)
    v = np.where(d_td >= FINAL_M, GLIDE_SPEED_KCAS,
                 TOUCHDOWN_KCAS + (GLIDE_SPEED_KCAS - TOUCHDOWN_KCAS) * d_td / FINAL_M)
    e0 = max(start_h_ft, 0.0) + _ke_ft(start_kcas)
    avail = e0 - np.cumsum(L * M_TO_FT / ratio_e) - np.array([_ke_ft(x) for x in v])   # at pts[k]
    if runway:
        needed = np.concatenate([np.cumsum(cost[::-1])[::-1][1:], [0.0]])  # from pts[k] to the touchdown point
        s = np.cumsum(L)
        linear = max(start_h_ft, 0.0) * (1.0 - s / s[-1])
        nominal = np.maximum(needed, linear)
    else:
        nominal = P[:, 2].copy()
    h = np.where(avail >= nominal, nominal, np.where(avail >= FLYABLE_FLOOR_FT, avail, nominal))
    h[-1] = P[-1, 2]
    out = [(float(x), float(y), float(z)) for (x, y), z in zip(P[:, :2], h)]
    info = dict(avail_ft=avail.tolist(), nominal_ft=nominal.tolist(), ratio=ratio.tolist(),
                unreachable=int(np.sum((avail < FLYABLE_FLOOR_FT) & (avail < nominal))))
    return out, info
