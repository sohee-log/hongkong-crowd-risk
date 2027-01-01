"""Use ordered Mall frames and their official per-frame head annotations.

Head locations have no identity IDs. Matching below is an explicit assumption,
not ground-truth tracking or a trained image detector.
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

from .features import run_tracks
from .geometry import load_site


def prepare_mall(data_dir: str | Path, site_path: str | Path, output_dir: str | Path,
                 frame_interval_s: float = 1.0, max_frame_shift_px: float = 60.0,
                 rho_high: float = 3.0, limit_frames: int | None = None) -> dict:
    try:
        import numpy as np
        from scipy.io import loadmat
        from scipy.optimize import linear_sum_assignment
        from scipy.spatial.distance import cdist
    except ImportError as exc:
        raise RuntimeError("Mall adapter requires numpy and scipy: pip install -e '.[mall]'") from exc
    if frame_interval_s <= 0 or max_frame_shift_px <= 0 or rho_high <= 0:
        raise ValueError("Time interval, matching gate and rho_high must be positive")
    root = Path(data_dir)
    site = load_site(site_path)
    if not site.demo_only or site.mapping["type"] not in ("synthetic_mall_to_alley",
                                                           "synthetic_perspective_mall_to_alley"):
        raise ValueError("Mall adapter is limited to the explicit synthetic Mall mapping")
    annotations = loadmat(root / "mall_gt.mat", squeeze_me=True, struct_as_record=False)
    frames = np.ravel(annotations["frame"])
    counts = np.ravel(annotations["count"])
    if len(frames) != 2000 or len(counts) != 2000:
        raise ValueError("Expected 2000 ordered Mall frames and 2000 count labels")
    n_frames = min(len(frames), limit_frames) if limit_frames else len(frames)
    if n_frames < 12:
        raise ValueError("At least 12 frames needed for a 10-second example")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tracks_path = out / "mall_gt_assisted_tracks.csv"
    previous_points = None
    previous_ids = []
    next_id = 1
    matched_count = 0
    uncertain_count = 0
    new_count = 0
    shifts = []
    with tracks_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["time_s", "track_id", "u_px", "v_px", "confidence", "tracking_quality"])
        for index in range(n_frames):
            path = root / "frames" / f"seq_{index+1:06d}.jpg"
            if not path.is_file():
                raise FileNotFoundError(path)
            points = np.asarray(frames[index].loc, dtype=float).reshape(-1, 2)
            if len(points) != int(counts[index]) or not np.isfinite(points).all():
                raise ValueError(f"Mall count/head positions disagree at frame {index+1}")
            if any(site.zone_at(*site.to_ground(float(u), float(v))) is None for u, v in points):
                raise ValueError(f"Synthetic mapping lost a head at frame {index+1}")
            ids = [None] * len(points)
            qualities = ["new"] * len(points)
            if previous_points is not None and len(previous_points) and len(points):
                distances = cdist(previous_points, points)
                old_indices, new_indices = linear_sum_assignment(distances)
                for old, new in zip(old_indices, new_indices):
                    shift = float(distances[old, new])
                    if shift > max_frame_shift_px:
                        continue
                    alternatives = np.sort(distances[:, new])
                    ambiguous = (len(alternatives) >= 2 and alternatives[1] - alternatives[0] < 3.0)
                    ids[new] = previous_ids[old]
                    qualities[new] = "uncertain" if ambiguous or shift > 45 else "ok"
                    matched_count += 1
                    uncertain_count += int(qualities[new] == "uncertain")
                    shifts.append(shift)
            for person, (u, v) in enumerate(points):
                if ids[person] is None:
                    ids[person] = f"m{next_id}"
                    next_id += 1
                    new_count += 1
                writer.writerow([round(index * frame_interval_s, 4), ids[person],
                                 float(u), float(v), 1.0, qualities[person]])
            if not len(points):
                writer.writerow([round(index * frame_interval_s, 4), "", "", "", "", ""])
            previous_points, previous_ids = points, ids
    features_path = out / "mall_features.jsonl"
    rows = run_tracks(tracks_path, site_path, features_path, rho_high=rho_high,
                      session_id="MALL_ASSUMED_1S", date="unknown_mall_recording_date")
    count_errors = [abs(row["features"]["n_total"] - int(counts[round(row["window_end_s"] / frame_interval_s)]))
                    for row in rows]
    report = {
        "status": "ground_truth_assisted_synthetic_geometry_not_real_risk_model",
        "source_frames": n_frames,
        "ground_truth_counts_used_as_input": True,
        "count_mae_against_same_annotations": sum(count_errors) / len(count_errors),
        "count_mae_is_not_a_model_performance_metric": True,
        "annotation_head_positions_have_person_ids": False,
        "assumed_frame_interval_s": frame_interval_s,
        "measured_frame_interval_s": None,
        "synthetic_metre_mapping": True,
        "associated_pairs": matched_count,
        "uncertain_associated_pairs": uncertain_count,
        "new_track_segments": new_count,
        "median_associated_shift_px": statistics.median(shifts) if shifts else None,
        "zone_windows": len(rows),
        "quality_ok_windows": sum(r["feature_quality"] == "ok" for r in rows),
        "quality_partial_windows": sum(r["feature_quality"] != "ok" for r in rows),
        "tracks_csv": str(tracks_path),
        "features_jsonl": str(features_path),
    }
    (out / "mall_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
