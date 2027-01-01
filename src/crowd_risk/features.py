"""STEP 1: metric features from timestamped, persistent person tracks."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from .geometry import Site, Zone, load_site


FEATURES = (
    "n_total", "n_zone", "density_m2", "local_max_density_m2",
    "density_change_m2_s", "mean_speed_mps", "high_density_duration_s",
    "direction_up_share", "direction_down_share", "direction_cross_share",
    "nearest_distance_p10_m", "speed_std_mps",
)


def _float(value: str, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def load_tracks(path: str | Path, site: Site, min_confidence: float = 0.25) -> dict[float, dict[str, dict]]:
    """One row per person per frame. Duplicate IDs at the same time are rejected."""
    frames: dict[float, dict[str, dict]] = defaultdict(dict)
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"time_s", "track_id", "u_px", "v_px", "confidence"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Track CSV requires {sorted(required)}")
        for row in reader:
            t = _float(row["time_s"], "time_s")
            if t < 0:
                raise ValueError("time_s must be nonnegative")
            track_id = str(row["track_id"]).strip()
            if not track_id:
                # A frame marker represents a valid observed frame with zero people.
                frames[t]
                continue
            confidence = _float(row["confidence"], "confidence")
            if not 0 <= confidence <= 1:
                raise ValueError("confidence must be in [0,1]")
            if confidence < min_confidence:
                raise ValueError(f"Track confidence below {min_confidence} at {t}s; input quality must be reviewed")
            u, v = _float(row["u_px"], "u_px"), _float(row["v_px"], "v_px")
            x, y = site.to_ground(u, v)
            zone = site.zone_at(x, y)
            if track_id in frames[t]:
                raise ValueError(f"Duplicate track_id {track_id} at {t}s")
            if zone is not None:
                frames[t][track_id] = {"x": x, "y": y, "zone_id": zone.zone_id,
                                       "confidence": confidence,
                                       "tracking_quality": row.get("tracking_quality", "ok") or "ok"}
    if not frames:
        raise ValueError("No valid track rows; provide at least one observation")
    return dict(sorted(frames.items()))


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * q
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def _local_max_density(points: list[tuple[float, float]], zone: Zone) -> float:
    """Max people in any 1 x 1 metre square wholly inside the rectangle."""
    if not points:
        return 0.0
    xmin, ymin, xmax, ymax = zone.bounds
    if xmax - xmin < 1 or ymax - ymin < 1:
        raise ValueError("Zone cannot contain a full 1 m2 local-density cell")
    xs = {xmin, xmax - 1}
    for x, y in points:
        xs.add(min(max(x, xmin), xmax - 1))
        xs.add(min(max(x - 1, xmin), xmax - 1))
    highest = 0
    for left in xs:
        ys = sorted(y for x, y in points if left <= x <= left + 1)
        first = 0
        for last, y in enumerate(ys):
            while y - ys[first] > 1 + 1e-9:
                first += 1
            highest = max(highest, last - first + 1)
    return float(highest)


def _snapshot(frame: dict[str, dict], zone: Zone) -> dict:
    people = [p for p in frame.values() if p["zone_id"] == zone.zone_id]
    points = [(p["x"], p["y"]) for p in people]
    nearest = []
    for i, (x, y) in enumerate(points):
        nearest.append(min((math.hypot(x - xx, y - yy) for j, (xx, yy) in enumerate(points)
                            if i != j), default=math.nan))
    return {"n_zone": len(points), "density_m2": len(points) / zone.area_m2,
            "local_max_density_m2": _local_max_density(points, zone),
            "nearest_distance_p10_m": _percentile([d for d in nearest if math.isfinite(d)], 0.1)}


def _track_motion(frames: dict[float, dict[str, dict]], start: float, end: float,
                  zone: Zone, max_gap_s: float) -> tuple[list[float], list[str], int]:
    by_track: dict[str, list[tuple[float, dict]]] = defaultdict(list)
    for t, frame in frames.items():
        if start <= t <= end:
            for track_id, p in frame.items():
                by_track[track_id].append((t, p))
    speeds, directions = [], []
    invalid_pairs = 0
    for records in by_track.values():
        pairs = []
        observed_dt = 0.0
        for (t0, p0), (t1, p1) in zip(records, records[1:]):
            # A pair crossing a zone boundary cannot represent within-zone speed.
            # This also avoids lateral jumps from the synthetic width change.
            if p0["zone_id"] != zone.zone_id or p1["zone_id"] != zone.zone_id:
                continue
            dt = t1 - t0
            if dt <= 0 or dt > max_gap_s:
                invalid_pairs += 1
                continue
            if p0["tracking_quality"] == "uncertain" or p1["tracking_quality"] == "uncertain":
                invalid_pairs += 1
                continue
            dx, dy = p1["x"] - p0["x"], p1["y"] - p0["y"]
            speed = math.hypot(dx, dy) / dt
            if speed > 4.0:  # An implausible jump suggests a switched Track ID.
                invalid_pairs += 1
                continue
            pairs.append((speed, dx, dy))
            observed_dt += dt
        if pairs:
            speeds.append(statistics.mean(v[0] for v in pairs))
            dx, dy = sum(v[1] for v in pairs), sum(v[2] for v in pairs)
            if math.hypot(dx, dy) / max(observed_dt, 1e-9) >= 0.1:
                if abs(dy) >= abs(dx):
                    directions.append("up" if dy > 0 else "down")
                else:
                    directions.append("cross")
    return speeds, directions, invalid_pairs


def _duration(history: list[tuple[float, float]], rho_high: float | None,
              max_gap_s: float) -> float | None:
    if rho_high is None:
        return None
    if not history or history[-1][1] < rho_high:
        return 0.0
    start = history[-1][0]
    for (t0, d0), (t1, d1) in zip(reversed(history[:-1]), reversed(history[1:])):
        if d0 < rho_high or d1 < rho_high or t1 - t0 > max_gap_s:
            break
        start = t0
    return history[-1][0] - start


def extract_features(frames: dict[float, dict[str, dict]], site: Site,
                     rho_high: float | None = None, window_s: float = 10,
                     stride_s: float = 5, max_gap_s: float = 2) -> list[dict]:
    if not site.geometry_verified or not site.mapping_verified:
        raise ValueError("Verified geometry and metric camera mapping required")
    if rho_high is not None and rho_high <= 0:
        raise ValueError("rho_high must be positive")
    if min(window_s, stride_s, max_gap_s) <= 0:
        raise ValueError("Time parameters must be positive")
    times = sorted(frames)
    if len(times) < 2 or times[-1] - times[0] < window_s:
        raise ValueError("Tracks must span at least one complete window")
    snaps = {zone.zone_id: {t: _snapshot(frames[t], zone) for t in times}
             for zone in site.zones}
    zone_by_id = {z.zone_id: z for z in site.zones}
    upstream_by_id = {z.next_zone: z for z in site.zones if z.next_zone is not None}
    results = []
    start = times[0] + window_s
    n_windows = int((times[-1] - start) / stride_s) + 1
    for k in range(n_windows):
        target = start + k * stride_s
        # Only an observed frame within half the sampling tolerance may represent t.
        eligible = [t for t in times if t <= target and target - t <= max_gap_s / 2]
        if not eligible:
            continue
        t = eligible[-1]
        old = [v for v in times if v <= t - window_s and t - window_s - v <= max_gap_s / 2]
        for zone in site.zones:
            current = snaps[zone.zone_id][t]
            earlier = snaps[zone.zone_id][old[-1]] if old else None
            speeds, directions, invalid_pairs = _track_motion(frames, t - window_s, t,
                                                                zone, max_gap_s)
            series = [(v, snaps[zone.zone_id][v]["local_max_density_m2"])
                      for v in times if v <= t]
            direction_shares = {f"direction_{d}_share": directions.count(d) / len(directions)
                                if directions else None for d in ("up", "down", "cross")}
            values = {
                "n_total": len(frames[t]),
                "n_zone": current["n_zone"],
                "density_m2": current["density_m2"],
                "local_max_density_m2": current["local_max_density_m2"],
                "density_change_m2_s": ((current["density_m2"] - earlier["density_m2"])
                                        / (t - old[-1])) if earlier else None,
                "mean_speed_mps": statistics.mean(speeds) if speeds else None,
                "high_density_duration_s": _duration(series, rho_high, max_gap_s),
                **direction_shares,
                "nearest_distance_p10_m": current["nearest_distance_p10_m"],
                "speed_std_mps": statistics.pstdev(speeds) if len(speeds) >= 2 else None,
            }
            missing = [name for name in FEATURES if values[name] is None]
            if invalid_pairs:
                missing.append("invalid_track_motion")
            results.append({
                "site_id": site.site_id, "zone_id": zone.zone_id, "window_end_s": t,
                "demo_only": site.demo_only, "feature_quality": "ok" if not missing else "partial",
                "metric_status": "synthetic_assumed_not_measured" if site.demo_only else "calibrated_ground_mapping",
                "missing_or_quality_reasons": missing, "features": values,
                "feature_config": {"rho_high_m2": rho_high, "window_s": window_s,
                                   "stride_s": stride_s, "max_gap_s": max_gap_s},
                "geometry": {"effective_width_m": zone.width_m, "surface_length_m": zone.length_m,
                             "slope_deg": zone.slope_deg, "usable_area_m2": zone.area_m2,
                             "has_downstream_zone": int(zone.next_zone is not None),
                             "upstream_to_current_width_ratio": (upstream_by_id[zone.zone_id].width_m / zone.width_m
                                                                  if zone.zone_id in upstream_by_id else 1.0),
                             "downstream_to_current_width_ratio": (zone_by_id[zone.next_zone].width_m / zone.width_m
                                                                    if zone.next_zone is not None else 1.0)},
            })
    return results


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_tracks(tracks: str | Path, site_path: str | Path, output: str | Path,
               rho_high: float | None = None, session_id: str = "session_01",
               date: str | None = None, min_confidence: float = 0.25) -> list[dict]:
    site = load_site(site_path)
    rows = extract_features(load_tracks(tracks, site, min_confidence=min_confidence),
                            site, rho_high=rho_high)
    track_hash = _sha256(tracks)
    site_hash = _sha256(site_path)
    for row in rows:
        row["session_id"] = session_id
        row["date"] = date
        row["source_tracks_sha256"] = track_hash
        row["site_config_sha256"] = site_hash
    write_jsonl(output, rows)
    return rows
