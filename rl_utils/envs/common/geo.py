"""Small geodesy helpers: local metric frame, polygons, runway rectangles.

Everything works in a local equirectangular frame (x = east, y = north, metres) around a reference
point. Over the <30 km scales of these scenarios the error is far below the other model errors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

FT_TO_M = 0.3048
KT_TO_MPS = 0.514444
M_PER_DEG_LAT = 111_132.0


def wrap180(deg: float) -> float:
    """Wrap an angle to (-180, 180]."""
    d = (deg + 180.0) % 360.0 - 180.0
    return 180.0 if d == -180.0 else d


class GeoFrame:
    """Local east/north frame in metres around (lat0, lon0)."""

    def __init__(self, lat0_deg: float, lon0_deg: float):
        self.lat0 = lat0_deg
        self.lon0 = lon0_deg
        self.m_per_deg_lon = M_PER_DEG_LAT * math.cos(math.radians(lat0_deg))

    def to_xy(self, lat_deg: float, lon_deg: float) -> tuple[float, float]:
        return ((lon_deg - self.lon0) * self.m_per_deg_lon, (lat_deg - self.lat0) * M_PER_DEG_LAT)

    def to_latlon(self, x_m: float, y_m: float) -> tuple[float, float]:
        return (self.lat0 + y_m / M_PER_DEG_LAT, self.lon0 + x_m / self.m_per_deg_lon)

    def offset_latlon(self, lat_deg: float, lon_deg: float, bearing_deg: float, dist_m: float) -> tuple[float, float]:
        x, y = self.to_xy(lat_deg, lon_deg)
        b = math.radians(bearing_deg)
        return self.to_latlon(x + dist_m * math.sin(b), y + dist_m * math.cos(b))


def bearing_deg(x0: float, y0: float, x1: float, y1: float) -> float:
    """True bearing from point 0 to point 1 (deg, 0..360)."""
    return math.degrees(math.atan2(x1 - x0, y1 - y0)) % 360.0


def point_in_polygon(x: float, y: float, poly: Sequence[tuple[float, float]]) -> bool:
    """Ray casting point-in-polygon test (poly = list of (x, y))."""
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def corridor_polygon(frame: GeoFrame, centerline: Sequence[tuple[float, float, float]]) -> list[tuple[float, float]]:
    """Polygon (local xy) around a polyline given as (lat, lon, half_width_m) points.

    Used for river-like regions: offset each vertex left/right of the local direction of travel.
    """
    pts = [(*frame.to_xy(lat, lon), hw) for lat, lon, hw in centerline]
    left, right = [], []
    for i, (x, y, hw) in enumerate(pts):
        a = pts[max(i - 1, 0)]
        b = pts[min(i + 1, len(pts) - 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        norm = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / norm, dx / norm  # left normal
        left.append((x + nx * hw, y + ny * hw))
        right.append((x - nx * hw, y - ny * hw))
    return left + right[::-1]


@dataclass
class RunwayGeom:
    """A runway as a rectangle in the local frame, with the landing direction along `heading_deg`.

    `start_xy` is the physical runway end the aircraft lands towards-from (the beginning of the paved
    strip in the landing direction). `threshold_s_m` is the distance from start to the usable threshold
    (displaced thresholds: > 0).
    """

    name: str
    start_xy: tuple[float, float]
    heading_deg: float
    length_m: float
    width_m: float
    threshold_s_m: float = 0.0
    elevation_ft: float = 0.0

    def __post_init__(self):
        h = math.radians(self.heading_deg)
        self._ux, self._uy = math.sin(h), math.cos(h)  # along-runway unit vector (east, north)

    def to_runway_frame(self, x: float, y: float) -> tuple[float, float]:
        """Return (s, d): along-track distance from the start (m) and lateral offset (+ = right of centreline)."""
        dx, dy = x - self.start_xy[0], y - self.start_xy[1]
        s = dx * self._ux + dy * self._uy
        d = dx * self._uy - dy * self._ux  # right-hand lateral
        return s, d

    def contains(self, x: float, y: float, margin_m: float = 0.0) -> bool:
        s, d = self.to_runway_frame(x, y)
        return -margin_m <= s <= self.length_m + margin_m and abs(d) <= self.width_m / 2 + margin_m

    @property
    def threshold_xy(self) -> tuple[float, float]:
        return (self.start_xy[0] + self._ux * self.threshold_s_m, self.start_xy[1] + self._uy * self.threshold_s_m)
