"""Validated ground coordinates and non-overlapping zones."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Zone:
    zone_id: str
    polygon: tuple[tuple[float, float], ...]
    area_m2: float
    width_m: float
    length_m: float
    slope_deg: float
    next_zone: str | None

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        xs, ys = zip(*self.polygon)
        return min(xs), min(ys), max(xs), max(ys)

    def contains(self, x: float, y: float) -> bool:
        # Half-open convention prevents double assignment at adjacent zone edges.
        xmin, ymin, xmax, ymax = self.bounds
        return xmin <= x < xmax and ymin <= y < ymax


@dataclass(frozen=True)
class Site:
    site_id: str
    demo_only: bool
    mapping_verified: bool
    geometry_verified: bool
    mapping: dict
    zones: tuple[Zone, ...]

    def zone_at(self, x: float, y: float) -> Zone | None:
        matches = [z for z in self.zones if z.contains(x, y)]
        if len(matches) > 1:
            raise ValueError("Overlapping zones at ground point")
        return matches[0] if matches else None

    def to_ground(self, u: float, v: float) -> tuple[float, float]:
        if not self.mapping_verified:
            raise ValueError("Camera mapping is not verified")
        kind = self.mapping.get("type")
        if kind == "synthetic_orthographic_topdown":
            ox, oy = self.mapping["origin_px"]
            scale = self.mapping["pixels_per_m"]
            return (u - ox) / scale, (oy - v) / scale
        if kind == "synthetic_mall_to_alley":
            width_px, height_px = self.mapping["image_size_px"]
            return ((u / width_px - 0.5) * self.mapping["mapped_width_m"],
                    (1 - v / height_px) * self.mapping["mapped_length_m"])
        if kind == "synthetic_perspective_mall_to_alley":
            width_px, height_px = self.mapping["image_size_px"]
            q = 1 - v / height_px
            strength = self.mapping["perspective_strength"]
            along_slope = self.mapping["mapped_length_m"] * q / (1 + strength*(1-q))
            mapped_width = self.mapping["mapped_width_m"]
            if self.mapping.get("lateral_scale_by_zone"):
                for zone in self.zones:
                    if zone.bounds[1] <= along_slope < zone.bounds[3]:
                        mapped_width = zone.width_m
                        break
            return ((u / width_px - 0.5) * mapped_width, along_slope)
        if kind == "homography":
            h = self.mapping["pixel_to_ground_h"]
            den = h[2][0] * u + h[2][1] * v + h[2][2]
            if abs(den) < 1e-12:
                raise ValueError("Homography maps point to infinity")
            return ((h[0][0] * u + h[0][1] * v + h[0][2]) / den,
                    (h[1][0] * u + h[1][1] * v + h[1][2]) / den)
        raise ValueError(f"Unsupported mapping type: {kind}")


def _rect_area(points: tuple[tuple[float, float], ...]) -> float:
    xs, ys = zip(*points)
    if (len(points) != 4 or len(set(xs)) != 2 or len(set(ys)) != 2
            or set(points) != {(x, y) for x in set(xs) for y in set(ys)}):
        raise ValueError("This prototype requires axis-aligned rectangular zones")
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


def load_site(path: str | Path) -> Site:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    mapping = raw["camera_mapping"]
    demo = raw.get("demo_only") is True
    if mapping["type"] in ("synthetic_orthographic_topdown", "synthetic_mall_to_alley",
                           "synthetic_perspective_mall_to_alley"):
        if not demo or mapping.get("usable_for_real_camera") is not False:
            raise ValueError("Synthetic mapping can only be used in demo-only sites")
        if mapping["type"] == "synthetic_orthographic_topdown":
            if mapping["pixels_per_m"] <= 0:
                raise ValueError("pixels_per_m must be positive")
        elif (min(mapping["image_size_px"]) <= 0 or mapping["mapped_width_m"] <= 0
              or mapping["mapped_length_m"] <= 0):
            raise ValueError("Synthetic Mall mapping dimensions must be positive")
        if mapping["type"] == "synthetic_perspective_mall_to_alley" and mapping["perspective_strength"] < 0:
            raise ValueError("perspective_strength must be nonnegative")
    elif mapping["type"] == "homography":
        h = mapping.get("pixel_to_ground_h")
        if not isinstance(h, list) or len(h) != 3 or any(len(row) != 3 for row in h):
            raise ValueError("pixel_to_ground_h must be a 3x3 matrix")
        if not all(math.isfinite(float(v)) for row in h for v in row):
            raise ValueError("Homography values must be finite")
    else:
        raise ValueError("Only synthetic top-down or calibrated homography is supported")
    verified = demo or mapping.get("calibration_verified") is True
    geo_verified = demo or raw.get("geometry_verified") is True
    zones = []
    for item in raw["zones"]:
        polygon = tuple(tuple(map(float, p)) for p in item["polygon_xy_m"])
        area = _rect_area(polygon)
        declared = float(item["usable_area_m2"])
        if declared <= 0 or abs(area - declared) > 1e-5:
            raise ValueError(f"Zone area inconsistent: {item['zone_id']}")
        width = float(item["effective_width_m"])
        length = float(item["surface_length_m"])
        if abs(width * length - area) > 1e-5:
            raise ValueError(f"Zone dimensions inconsistent: {item['zone_id']}")
        zones.append(Zone(item["zone_id"], polygon, area, width, length,
                          float(item["slope_deg"]), item.get("next_zone")))
    ids = [z.zone_id for z in zones]
    if len(ids) != len(set(ids)) or not zones:
        raise ValueError("Zone IDs must be unique and nonempty")
    destinations = [z.next_zone for z in zones if z.next_zone is not None]
    if any(target not in ids for target in destinations) or len(destinations) != len(set(destinations)):
        raise ValueError("Each zone must have at most one valid upstream zone")
    for i, first in enumerate(zones):
        ax0, ay0, ax1, ay1 = first.bounds
        for second in zones[i+1:]:
            bx0, by0, bx1, by1 = second.bounds
            if min(ax1, bx1) > max(ax0, bx0) and min(ay1, by1) > max(ay0, by0):
                raise ValueError(f"Zones overlap: {first.zone_id} and {second.zone_id}")
    return Site(raw["site_id"], demo, verified, geo_verified, mapping, tuple(zones))
