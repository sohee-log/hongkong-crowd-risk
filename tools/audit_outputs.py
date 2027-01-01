"""Measure coverage and image-space overlap in saved Mall inference outputs."""
from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "mall_torchvision_conf01"


def read_jsonl(name: str) -> list[dict]:
    return [json.loads(line) for line in (OUTPUT / name).read_text(encoding="utf-8").splitlines() if line]


def iou(a: list[float], b: list[float]) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0, x1-x0) * max(0, y1-y0)
    aa = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    bb = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return overlap / (aa+bb-overlap) if aa+bb-overlap else 0


def audit() -> dict:
    windows = read_jsonl("torchvision_features.jsonl")
    grades = read_jsonl("research_grades.jsonl")
    per_zone = {}
    for zone in sorted({r["zone_id"] for r in windows}):
        rows = [r for r in windows if r["zone_id"] == zone]
        zone_grades = [r for r in grades if r["zone_id"] == zone]
        density = [r["features"]["density_m2"] for r in rows]
        nearest = [r["features"]["nearest_distance_p10_m"] for r in rows]
        valid_nearest = [v for v in nearest if v is not None]
        per_zone[zone] = {
            "windows": len(rows),
            "grade_counts": dict(Counter(str(r["research_grade"]) for r in zone_grades)),
            "mean_density_m2": statistics.mean(density),
            "mean_count": statistics.mean(r["features"]["n_zone"] for r in rows),
            "motion_available": sum(r["features"]["mean_speed_mps"] is not None for r in rows),
            "nearest_lt_0_1_m_share": sum(v < .1 for v in valid_nearest)/len(valid_nearest) if valid_nearest else None,
            "nearest_available": len(valid_nearest),
            "opposing_signal_share": sum("opposing_flow" in r["signals"] for r in zone_grades)/len(zone_grades),
            "reference_nonmissing": {key: sum(r["features"].get(key) is not None for r in rows if r["window_end_s"] <= 202.5)
                for key in ("mean_speed_mps", "speed_std_mps", "nearest_distance_p10_m", "direction_up_share")},
        }
    frames = defaultdict(list)
    with (OUTPUT / "torchvision_tracks.csv").open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["track_id"]:
                frames[float(row["time_s"])].append({"box": [float(row[k]) for k in
                    ("box_x1_px", "box_y1_px", "box_x2_px", "box_y2_px")],
                    "u": float(row["u_px"]), "v": float(row["v_px"])})
    close_image_pairs = 0
    high_iou_pairs = 0
    very_high_iou_pairs = 0
    close_10px_high_iou = 0
    foot_v = [p["v"] for people in frames.values() for p in people]
    sorted_v = sorted(foot_v)
    v_quantiles = {str(q): sorted_v[round((len(sorted_v)-1)*q)] for q in (.05, .1, .25, .5, .75, .9, .95)}
    strength_occupancy = {}
    for strength in (0, .25, .5, 1, 1.5):
        region = Counter()
        for v in foot_v:
            q = 1-v/480
            y = 12*q/(1+strength*(1-q))
            region["A" if y < 4 else "B" if y < 8 else "C"] += 1
        strength_occupancy[str(strength)] = dict(region)
    for people in frames.values():
        for i, a in enumerate(people):
            for b in people[i+1:]:
                overlap = iou(a["box"], b["box"])
                distance = math.hypot(a["u"]-b["u"], a["v"]-b["v"])
                if distance < 10:
                    close_image_pairs += 1
                    close_10px_high_iou += overlap >= .5
                high_iou_pairs += overlap >= .5
                very_high_iou_pairs += overlap >= .7
    return {"per_zone": per_zone, "image_pairs": {
        "foot_distance_lt_10_px": close_image_pairs,
        "iou_ge_0_5": high_iou_pairs,
        "iou_ge_0_7": very_high_iou_pairs,
        "foot_lt_10_px_and_iou_ge_0_5": close_10px_high_iou,
    }, "total_windows": len(windows),
            "foot_v_quantiles_px": v_quantiles,
            "occupancy_by_perspective_strength": strength_occupancy,
            "grade_counts": dict(Counter(str(r["research_grade"]) for r in grades))}


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
