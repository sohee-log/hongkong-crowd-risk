"""Pretrained MMDetection RTMDet on ordered photographs.

This adapter never reads Mall ground-truth annotations at inference.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .features import run_tracks


def infer_sequence(frame_dir: str | Path, model_config: str | Path,
                   checkpoint: str | Path, site_path: str | Path,
                   output_dir: str | Path, start_frame: int = 801,
                   end_frame: int = 900, frame_interval_s: float = 1.0,
                   confidence: float = 0.3, device: str = "cpu",
                   rho_high: float = 3.0) -> dict:
    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment
        from scipy.spatial.distance import cdist
        from mmdet.apis import init_detector, inference_detector
    except ImportError as exc:
        raise RuntimeError("Install MMDetection and scipy in a supported Python/Colab environment") from exc
    if not Path(checkpoint).is_file() or not Path(model_config).is_file():
        raise FileNotFoundError("RTMDet config and pretrained checkpoint must exist")
    if start_frame < 1 or end_frame < start_frame or frame_interval_s <= 0 or not 0 <= confidence <= 1:
        raise ValueError("Invalid frame range, interval, or confidence")
    model = init_detector(str(model_config), str(checkpoint), device=device)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tracks = out / "rtmdet_tracks.csv"
    previous_points, previous_ids, next_id = None, [], 1
    counts = []
    with tracks.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["time_s", "track_id", "u_px", "v_px", "confidence",
                         "tracking_quality", "head_u_px", "head_v_px"])
        for index in range(start_frame, end_frame+1):
            photo = Path(frame_dir) / f"seq_{index:06d}.jpg"
            if not photo.is_file():
                raise FileNotFoundError(photo)
            prediction = inference_detector(model, str(photo)).pred_instances
            boxes = prediction.bboxes.cpu().numpy()
            scores = prediction.scores.cpu().numpy()
            labels = prediction.labels.cpu().numpy()
            chosen = (labels == 0) & (scores >= confidence)
            boxes, scores = boxes[chosen], scores[chosen]
            feet = np.column_stack(((boxes[:, 0]+boxes[:, 2])/2, boxes[:, 3])) if len(boxes) else np.empty((0,2))
            heads = np.column_stack(((boxes[:, 0]+boxes[:, 2])/2, boxes[:, 1])) if len(boxes) else np.empty((0,2))
            counts.append(len(boxes))
            ids = [None] * len(boxes)
            qualities = ["new"] * len(boxes)
            if previous_points is not None and len(previous_points) and len(feet):
                distance = cdist(previous_points, feet)
                old_indices, new_indices = linear_sum_assignment(distance)
                for old, new in zip(old_indices, new_indices):
                    if distance[old, new] <= 80:
                        ids[new] = previous_ids[old]
                        qualities[new] = "ok" if distance[old, new] <= 40 else "uncertain"
            t = round((index-start_frame)*frame_interval_s, 4)
            for j in range(len(boxes)):
                if ids[j] is None:
                    ids[j] = f"d{next_id}"
                    next_id += 1
                writer.writerow([t, ids[j], float(feet[j, 0]), float(feet[j, 1]),
                                 float(scores[j]), qualities[j], float(heads[j, 0]), float(heads[j, 1])])
            if not len(boxes):
                writer.writerow([t, "", "", "", "", "", "", ""])
            previous_points, previous_ids = feet, ids
    features_path = out / "rtmdet_features.jsonl"
    rows = run_tracks(tracks, site_path, features_path, rho_high=rho_high,
                      session_id=f"MALL_RTMDET_{start_frame}_{end_frame}",
                      date="unknown_mall_recording_date")
    report = {"status": "pretrained_person_detection_with_synthetic_mapping",
              "input_frames": len(counts), "mean_detected_people": sum(counts)/len(counts),
              "feature_windows": len(rows), "ground_truth_used_at_inference": False,
              "tracks": str(tracks), "features": str(features_path)}
    (out / "rtmdet_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
