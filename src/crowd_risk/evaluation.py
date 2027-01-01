"""Manual-label evaluation for STEP 1. A count CSV is the minimum input."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from .features import extract_features, load_tracks, read_jsonl
from .geometry import load_site


def evaluate_counts(features_path: str | Path, truth_path: str | Path,
                    output: str | Path) -> dict:
    rows = read_jsonl(features_path)
    predicted = {(r["site_id"], r.get("session_id"), r["zone_id"],
                  round(float(r["window_end_s"]), 4)): r for r in rows}
    errors = []
    missing = 0
    with Path(truth_path).open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"site_id", "session_id", "zone_id", "window_end_s", "n_zone"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Count truth requires {sorted(required)}")
        for row in reader:
            key = (row["site_id"], row["session_id"], row["zone_id"],
                   round(float(row["window_end_s"]), 4))
            if key not in predicted:
                missing += 1
                continue
            errors.append(abs(predicted[key]["features"]["n_zone"] - int(row["n_zone"])))
    report = {"count_mae": sum(errors)/len(errors) if errors else None,
              "matched_windows": len(errors), "unmatched_truth_windows": missing,
              "status": "partial_step1_evaluation_counts_only"}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def evaluate_tracks(predicted_path: str | Path, truth_path: str | Path,
                    site_path: str | Path, output: str | Path,
                    rho_high: float | None = None, match_radius_m: float = 0.75) -> dict:
    """Compare manual and predicted trajectories at common frame times."""
    site = load_site(site_path)
    predicted = load_tracks(predicted_path, site)
    truth = load_tracks(truth_path, site)
    if match_radius_m <= 0:
        raise ValueError("match_radius_m must be positive")
    common = sorted(set(predicted) & set(truth))
    if not common:
        raise ValueError("Predicted and manual tracks have no matching timestamps")
    count_errors, position_errors, zone_correct = [], [], []
    speed_errors = []
    id_switches = 0
    previous_id_by_truth = {}
    previous_position_by_truth = {}
    previous_position_by_pred = {}
    unmatched_truth = 0
    for t in common:
        pred, manual = predicted[t], truth[t]
        count_errors.append(abs(len(pred) - len(manual)))
        candidates = sorted((math.hypot(p["x"]-g["x"], p["y"]-g["y"]), gid, pid)
                            for gid, g in manual.items() for pid, p in pred.items())
        used_truth, used_pred = set(), set()
        for distance, gid, pid in candidates:
            if distance > match_radius_m:
                break
            if gid in used_truth or pid in used_pred:
                continue
            used_truth.add(gid)
            used_pred.add(pid)
            position_errors.append(distance)
            zone_correct.append(manual[gid]["zone_id"] == pred[pid]["zone_id"])
            if gid in previous_id_by_truth and previous_id_by_truth[gid] != pid:
                id_switches += 1
            if (gid in previous_position_by_truth and pid in previous_position_by_pred
                    and previous_id_by_truth.get(gid) == pid):
                tg, g0 = previous_position_by_truth[gid]
                tp, p0 = previous_position_by_pred[pid]
                if tg == tp and 0 < t-tg <= 2:
                    true_speed = math.hypot(manual[gid]["x"]-g0[0], manual[gid]["y"]-g0[1])/(t-tg)
                    pred_speed = math.hypot(pred[pid]["x"]-p0[0], pred[pid]["y"]-p0[1])/(t-tp)
                    speed_errors.append(abs(true_speed-pred_speed))
            previous_id_by_truth[gid] = pid
            previous_position_by_truth[gid] = (t, (manual[gid]["x"], manual[gid]["y"]))
            previous_position_by_pred[pid] = (t, (pred[pid]["x"], pred[pid]["y"]))
        unmatched_truth += len(manual) - len(used_truth)
    predicted_features = {(r["zone_id"], r["window_end_s"]): r
                          for r in extract_features(predicted, site, rho_high)}
    truth_features = {(r["zone_id"], r["window_end_s"]): r
                      for r in extract_features(truth, site, rho_high)}
    feature_errors = {}
    for field in ("density_m2", "local_max_density_m2", "density_change_m2_s",
                  "mean_speed_mps", "high_density_duration_s", "direction_up_share",
                  "direction_down_share", "direction_cross_share",
                  "nearest_distance_p10_m", "speed_std_mps"):
        errors = []
        for key in set(predicted_features) & set(truth_features):
            a = predicted_features[key]["features"][field]
            b = truth_features[key]["features"][field]
            if a is not None and b is not None:
                errors.append(abs(a-b))
        feature_errors[field] = {"mae": sum(errors)/len(errors) if errors else None,
                                 "matched_windows": len(errors)}
    report = {
        "status": "manual_track_evaluation",
        "common_frames": len(common),
        "count_mae_per_frame": sum(count_errors)/len(count_errors),
        "matched_person_observations": len(position_errors),
        "unmatched_manual_person_observations": unmatched_truth,
        "ground_position_mae_m": sum(position_errors)/len(position_errors) if position_errors else None,
        "zone_assignment_accuracy_of_matches": sum(zone_correct)/len(zone_correct) if zone_correct else None,
        "matched_id_switches": id_switches,
        "matched_speed_mae_mps": sum(speed_errors)/len(speed_errors) if speed_errors else None,
        "feature_errors": feature_errors,
        "matching_note": f"greedy nearest unique matching within {match_radius_m} m; not standard IDF1",
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report

