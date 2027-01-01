"""Small Mall-specific head candidate detector trained from raw grayscale pixels.

Inference reads image pixels and a fitted model. Official Mall head annotations
are accessed only by train/evaluate commands, never by run_pixel().
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from .features import run_tracks


def _deps():
    try:
        import numpy as np
        from scipy import ndimage as ndi
        from scipy.io import loadmat
        from scipy.optimize import linear_sum_assignment, minimize
        from scipy.spatial.distance import cdist
        from scipy.special import expit
    except ImportError as exc:
        raise RuntimeError("Install numpy and scipy (project extra: .[mall])") from exc
    return np, ndi, loadmat, linear_sum_assignment, minimize, cdist, expit


def _read_pgm(path: Path, np):
    with path.open("rb") as fh:
        if fh.readline() != b"P5\n":
            raise ValueError(f"Expected binary grayscale PGM: {path}")
        width, height = map(int, fh.readline().split())
        if fh.readline() != b"255\n":
            raise ValueError("Expected 8-bit PGM")
        pixels = np.frombuffer(fh.read(), dtype=np.uint8)
    if pixels.size != width * height:
        raise ValueError(f"Incomplete image: {path}")
    return pixels.reshape(height, width)


def _frame_path(folder: Path, index: int) -> Path:
    return folder / f"seq_{index:06d}.pgm"


def _candidates(image, background, roi, np, ndi, threshold: int = 30):
    diff = np.abs(image.astype(np.int16)-background.astype(np.int16))
    binary = (diff >= threshold) & roi
    labels, n = ndi.label(binary)
    areas = np.bincount(labels.ravel(), minlength=n+1)
    boxes = ndi.find_objects(labels)
    all_features, all_points = [], []
    for label_id, slices in enumerate(boxes, start=1):
        if slices is None or areas[label_id] < 10:
            continue
        ys, xs = slices
        width, height = xs.stop-xs.start, ys.stop-ys.start
        if width > 130 or height > 180:
            continue
        component = labels[slices] == label_id
        local_diff = diff[slices][component]
        local_gray = image[slices][component]
        point = ((xs.start+xs.stop)/2, float(ys.start))
        features = [math.log1p(int(areas[label_id])), math.log1p(width), math.log1p(height),
                    width/max(height, 1), areas[label_id]/(width*height),
                    point[0]/image.shape[1], point[1]/image.shape[0],
                    float(local_diff.mean())/255, float(local_diff.max())/255,
                    float(local_gray.mean())/255]
        all_features.append(features)
        all_points.append(point)
    vectors = np.asarray(all_features, dtype=float).reshape(-1, 10)
    points = np.asarray(all_points, dtype=float).reshape(-1, 2)
    global_features = [len(points)]
    areas_kept = np.asarray([math.expm1(v[0]) for v in vectors])
    global_features += [int((areas_kept >= level).sum()) for level in (20, 50, 100, 200, 400)]
    global_features += [float(binary.mean()), float(diff[roi].mean()/255),
                        float(image[roi].mean()/255), float(image[roi].std()/255)]
    return vectors, points, np.asarray(global_features, dtype=float)


def _ridge(x, y, alpha, np):
    z = np.column_stack((np.ones(len(x)), x))
    penalty = np.eye(z.shape[1])*alpha
    penalty[0, 0] = 0
    return np.linalg.solve(z.T@z+penalty, z.T@y)


def _heads(gt, index, np):
    return np.asarray(gt[index-1].loc, dtype=float).reshape(-1, 2)


def train_pixel(data_dir: str | Path, gray_dir: str | Path, output: str | Path) -> dict:
    np, ndi, loadmat, linear_sum_assignment, minimize, cdist, expit = _deps()
    data, gray = Path(data_dir), Path(gray_dir)
    mat = loadmat(data / "mall_gt.mat", squeeze_me=True, struct_as_record=False)
    heads = np.ravel(mat["frame"])
    counts = np.ravel(mat["count"]).astype(float)
    roi = np.asarray(loadmat(data / "perspective_roi.mat", squeeze_me=True,
                             struct_as_record=False)["roi"].mask, dtype=bool)
    background = np.median(np.stack([_read_pgm(_frame_path(gray, i), np)
                                     for i in range(1, 101, 2)]), axis=0).astype(np.uint8)
    if background.shape != (480, 640) or roi.shape != background.shape:
        raise ValueError("Mall image dimensions differ from 640x480")
    frame_features, candidate_features, candidate_labels = [], [], []
    positive_features, position_offsets = [], []
    for index in range(101, 601):
        image = _read_pgm(_frame_path(gray, index), np)
        vectors, points, global_vector = _candidates(image, background, roi, np, ndi)
        frame_features.append(global_vector)
        if index > 500 or not len(points):
            continue
        truth = _heads(heads, index, np)
        assignment = np.zeros(len(points), dtype=float)
        distances = cdist(points, truth)
        candidate_idx, person_idx = linear_sum_assignment(distances)
        for ci, pi in zip(candidate_idx, person_idx):
            if distances[ci, pi] <= 25:
                assignment[ci] = 1
                positive_features.append(vectors[ci])
                position_offsets.append(truth[pi]-points[ci])
        candidate_features.append(vectors)
        candidate_labels.append(assignment)
    frame_features = np.asarray(frame_features)
    count_train = frame_features[:400]
    count_val = frame_features[400:]
    mean, scale = count_train.mean(axis=0), count_train.std(axis=0)
    scale[scale < 1e-9] = 1
    xt = (count_train-mean)/scale
    xv = (count_val-mean)/scale
    best = None
    for alpha in (0.1, 1, 10, 100, 1000):
        coefficients = _ridge(xt, counts[100:500], alpha, np)
        pred = np.clip(coefficients[0]+xv@coefficients[1:], 0, None)
        mae = float(np.mean(np.abs(pred-counts[500:600])))
        if best is None or mae < best[0]:
            best = (mae, alpha, coefficients)
    x = np.concatenate(candidate_features)
    y = np.concatenate(candidate_labels)
    cmean, cscale = x.mean(axis=0), x.std(axis=0)
    cscale[cscale < 1e-9] = 1
    xn = (x-cmean)/cscale
    z = np.column_stack((np.ones(len(xn)), xn))
    pos_weight = min(10.0, (len(y)-sum(y))/max(sum(y), 1))
    weights = np.where(y == 1, pos_weight, 1.0)
    def objective(beta):
        raw = z@beta
        prob = expit(raw)
        loss = np.sum(weights*(np.logaddexp(0, raw)-y*raw))/len(y) + .005*np.sum(beta[1:]**2)
        gradient = z.T@(weights*(prob-y))/len(y)
        gradient[1:] += .01*beta[1:]
        return float(loss), gradient
    fitted = minimize(objective, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B",
                      options={"maxiter": 150})
    if not fitted.success:
        raise RuntimeError(f"Head candidate classifier failed: {fitted.message}")
    offsets = np.asarray(position_offsets)
    offset_coefficients = np.column_stack([_ridge((np.asarray(positive_features)-cmean)/cscale,
                                                   offsets[:, col], 10, np) for col in (0, 1)])
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, background=background, roi=roi.astype(np.uint8),
             count_mean=mean, count_scale=scale, count_coefficients=best[2],
             candidate_mean=cmean, candidate_scale=cscale,
             classifier_coefficients=fitted.x, offset_coefficients=offset_coefficients)
    report = {"status": "mall_grayscale_pixel_baseline",
              "train_frames": [101, 500], "validation_frames": [501, 600],
              "image_feature_count_validation_mae": best[0],
              "count_ridge_alpha": best[1],
              "candidate_training_examples": len(y),
              "candidate_positive_examples": int(sum(y)),
              "pixels_used_at_inference": True,
              "ground_truth_used_at_inference": False,
              "needs_camera_specific_retraining": True}
    out.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _predict_one(image, model, np, ndi, expit):
    vectors, points, global_vector = _candidates(image, model["background"],
                                                   model["roi"].astype(bool), np, ndi)
    count_vector = (global_vector-model["count_mean"])/model["count_scale"]
    predicted_count = max(0, int(round(float(model["count_coefficients"][0]
                                       + count_vector@model["count_coefficients"][1:]))))
    if not len(vectors) or predicted_count == 0:
        return np.empty((0, 2)), predicted_count
    normalized = (vectors-model["candidate_mean"])/model["candidate_scale"]
    with_bias = np.column_stack((np.ones(len(normalized)), normalized))
    scores = expit(with_bias@model["classifier_coefficients"])
    adjusted = points + with_bias@model["offset_coefficients"]
    order = np.argsort(scores)[::-1]
    selected = []
    for i in order:
        point = adjusted[i]
        if not (0 <= point[0] < image.shape[1] and 0 <= point[1] < image.shape[0]):
            continue
        if any(np.linalg.norm(point-adjusted[j]) < 10 for j in selected):
            continue
        selected.append(int(i))
        if len(selected) >= predicted_count:
            break
    return adjusted[selected], predicted_count


def run_pixel(gray_dir: str | Path, model_path: str | Path, site_path: str | Path,
              output_dir: str | Path, start_frame: int = 801, end_frame: int = 900,
              frame_interval_s: float = 1.0, rho_high: float = 3.0) -> dict:
    np, ndi, _, linear_sum_assignment, _, cdist, expit = _deps()
    if start_frame < 1 or end_frame < start_frame or frame_interval_s <= 0:
        raise ValueError("Invalid frame range or frame interval")
    with np.load(model_path) as loaded:
        model = {name: loaded[name] for name in loaded.files}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tracks_path = out / "pixel_predicted_tracks.csv"
    prev_points = None
    prev_ids = []
    next_id = 1
    predicted_counts = []
    with tracks_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["time_s", "track_id", "u_px", "v_px", "confidence", "tracking_quality"])
        for index in range(start_frame, end_frame+1):
            image = _read_pgm(_frame_path(Path(gray_dir), index), np)
            points, count = _predict_one(image, model, np, ndi, expit)
            predicted_counts.append(count)
            ids = [None] * len(points)
            qualities = ["new"] * len(points)
            if prev_points is not None and len(prev_points) and len(points):
                distances = cdist(prev_points, points)
                old_idx, new_idx = linear_sum_assignment(distances)
                for old, new in zip(old_idx, new_idx):
                    if distances[old, new] <= 60:
                        ids[new] = prev_ids[old]
                        qualities[new] = "ok" if distances[old, new] <= 35 else "uncertain"
            time_s = round((index-start_frame)*frame_interval_s, 4)
            for j, point in enumerate(points):
                if ids[j] is None:
                    ids[j] = f"p{next_id}"
                    next_id += 1
                writer.writerow([time_s, ids[j], float(point[0]), float(point[1]), .5, qualities[j]])
            if not len(points):
                writer.writerow([time_s, "", "", "", "", ""])
            prev_points, prev_ids = points, ids
    features_path = out / "pixel_features.jsonl"
    features = run_tracks(tracks_path, site_path, features_path, rho_high=rho_high,
                          session_id=f"MALL_PIXELS_{start_frame}_{end_frame}",
                          date="unknown_mall_recording_date")
    report = {"status": "pixel_only_inference_synthetic_mapping",
              "input_frames": end_frame-start_frame+1,
              "predicted_count_mean": sum(predicted_counts)/len(predicted_counts),
              "feature_windows": len(features),
              "gt_used_at_inference": False,
              "tracks": str(tracks_path), "features": str(features_path)}
    (out / "pixel_run_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def evaluate_pixel(tracks_path: str | Path, data_dir: str | Path, start_frame: int,
                   end_frame: int, output: str | Path, frame_interval_s: float = 1.0) -> dict:
    np, _, loadmat, linear_sum_assignment, _, cdist, _ = _deps()
    mat = loadmat(Path(data_dir) / "mall_gt.mat", squeeze_me=True, struct_as_record=False)
    heads = np.ravel(mat["frame"])
    counts = np.ravel(mat["count"])
    predicted = {}
    with Path(tracks_path).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["track_id"]:
                u = row.get("head_u_px") or row["u_px"]
                v = row.get("head_v_px") or row["v_px"]
                predicted.setdefault(round(float(row["time_s"]), 4), []).append((float(u), float(v)))
    count_errors, matched, predicted_total, truth_total = [], 0, 0, 0
    for index in range(start_frame, end_frame+1):
        t = round((index-start_frame)*frame_interval_s, 4)
        points = np.asarray(predicted.get(t, []), dtype=float).reshape(-1, 2)
        truth = _heads(heads, index, np)
        predicted_total += len(points)
        truth_total += len(truth)
        count_errors.append(abs(len(points)-int(counts[index-1])))
        if len(points) and len(truth):
            distances = cdist(points, truth)
            p_idx, t_idx = linear_sum_assignment(distances)
            matched += sum(distances[p, q] <= 20 for p, q in zip(p_idx, t_idx))
    report = {"status": "held_out_mall_detection_evaluation",
              "test_frames": [start_frame, end_frame],
              "count_mae": sum(count_errors)/len(count_errors),
              "head_precision_20px": matched/predicted_total if predicted_total else None,
              "head_recall_20px": matched/truth_total if truth_total else None,
              "matched_heads": int(matched), "predicted_heads": predicted_total,
              "truth_heads": truth_total,
              "metric_ground_positions_valid": False}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
