"""Run a locally stored TorchVision COCO person detector on ordered photographs."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .features import run_tracks


def infer_sequence(frame_dir: str | Path, checkpoint: str | Path,
                   site_path: str | Path, output_dir: str | Path,
                   start_frame: int = 801, end_frame: int = 900,
                   frame_interval_s: float = 1.0, confidence: float = 0.3,
                   device: str = "cpu", rho_high: float = 3.0) -> dict:
    if start_frame < 1 or end_frame < start_frame or frame_interval_s <= 0 or not 0 <= confidence <= 1:
        raise ValueError("Invalid frame range, interval, or confidence")
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    try:
        import numpy as np
        import torch
        from PIL import Image
        from scipy.optimize import linear_sum_assignment
        from scipy.spatial.distance import cdist
        from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
        from torchvision.transforms.functional import to_tensor
    except ImportError as exc:
        raise RuntimeError("Install torch, torchvision, pillow, numpy, and scipy") from exc

    model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=None, weights_backbone=None)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device).eval()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tracks_path = out / "torchvision_tracks.csv"
    previous_points, previous_ids, next_id = None, [], 1
    counts = []
    with tracks_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["time_s", "track_id", "u_px", "v_px", "confidence",
                         "tracking_quality", "head_u_px", "head_v_px",
                         "box_x1_px", "box_y1_px", "box_x2_px", "box_y2_px"])
        for index in range(start_frame, end_frame + 1):
            photo = Path(frame_dir) / f"seq_{index:06d}.jpg"
            if not photo.is_file():
                raise FileNotFoundError(photo)
            with Image.open(photo) as image:
                rgb = image.convert("RGB")
                tensor = to_tensor(rgb).to(device)
            with torch.inference_mode():
                prediction = model([tensor])[0]
            selected = ((prediction["labels"] == 1)
                        & (prediction["scores"] >= confidence))
            boxes = prediction["boxes"][selected].cpu().numpy()
            scores = prediction["scores"][selected].cpu().numpy()
            feet = (np.column_stack(((boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]))
                    if len(boxes) else np.empty((0, 2)))
            heads = (np.column_stack(((boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 1]))
                     if len(boxes) else np.empty((0, 2)))
            counts.append(len(boxes))
            ids = [None] * len(boxes)
            qualities = ["uncertain" if score < 0.25 else "new" for score in scores]
            if previous_points is not None and len(previous_points) and len(feet):
                distances = cdist(previous_points, feet)
                old_indices, new_indices = linear_sum_assignment(distances)
                for old, new in zip(old_indices, new_indices):
                    if distances[old, new] <= 80:
                        ids[new] = previous_ids[old]
                        qualities[new] = ("ok" if distances[old, new] <= 40 and scores[new] >= 0.25
                                          else "uncertain")
            time_s = round((index - start_frame) * frame_interval_s, 4)
            for j in range(len(boxes)):
                if ids[j] is None:
                    ids[j] = f"tv{next_id}"
                    next_id += 1
                writer.writerow([time_s, ids[j], float(feet[j, 0]), float(feet[j, 1]),
                                 float(scores[j]), qualities[j], float(heads[j, 0]),
                                 float(heads[j, 1]), *map(float, boxes[j])])
            if not len(boxes):
                writer.writerow([time_s, "", "", "", "", "", "", "", "", "", "", "", ""])
            previous_points, previous_ids = feet, ids
    features_path = out / "torchvision_features.jsonl"
    rows = run_tracks(tracks_path, site_path, features_path, rho_high=rho_high,
                      session_id=f"MALL_TORCHVISION_{start_frame}_{end_frame}",
                      date="unknown_mall_recording_date", min_confidence=confidence)
    report = {"status": "pretrained_person_detection_with_synthetic_mapping",
              "model": "fasterrcnn_mobilenet_v3_large_320_fpn_coco",
              "input_frames": len(counts),
              "mean_detected_people": sum(counts) / len(counts),
              "feature_windows": len(rows),
              "ground_truth_used_at_inference": False,
              "tracks": str(tracks_path), "features": str(features_path)}
    (out / "torchvision_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
