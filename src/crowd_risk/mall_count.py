"""Supervised Mall count baseline from the dataset's supplied 30-D image features.

This model cannot process raw RGB or Hong Kong images without reproducing the
original feature extractor. It predicts only the total count, not tracks.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path


def train_mall_count(data_dir: str | Path, output_dir: str | Path) -> dict:
    try:
        import numpy as np
        from scipy.io import loadmat
    except ImportError as exc:
        raise RuntimeError("Mall count baseline requires numpy and scipy") from exc
    root, out = Path(data_dir), Path(output_dir)
    x = np.asarray(loadmat(root / "mall_feat.mat")["x"], dtype=float)
    y = np.ravel(loadmat(root / "mall_gt.mat")["count"]).astype(float)
    if x.shape != (2000, 30) or y.shape != (2000,) or not np.isfinite(x).all():
        raise ValueError("Expected finite 2000x30 Mall image features and 2000 counts")
    # Temporal gaps keep adjacent source frames out of neighboring splits.
    train_idx = np.arange(0, 780)
    val_idx = np.arange(800, 1180)
    test_idx = np.arange(1200, 2000)
    mean = x[train_idx].mean(axis=0)
    scale = x[train_idx].std(axis=0)
    scale[scale < 1e-12] = 1.0
    normalized = (x-mean)/scale
    alphas = (0.1, 1.0, 10.0, 100.0, 1000.0)
    best = None
    for alpha in alphas:
        z = np.column_stack((np.ones(len(train_idx)), normalized[train_idx]))
        penalty = np.eye(z.shape[1]) * alpha
        penalty[0, 0] = 0
        coefficients = np.linalg.solve(z.T @ z + penalty, z.T @ y[train_idx])
        val_pred = np.clip(coefficients[0] + normalized[val_idx] @ coefficients[1:], 0, None)
        mae = float(np.mean(np.abs(val_pred-y[val_idx])))
        if best is None or mae < best[0]:
            best = (mae, alpha, coefficients)
    _, alpha, coefficients = best
    predictions = np.clip(coefficients[0] + normalized @ coefficients[1:], 0, None)
    test_pred = predictions[test_idx]
    report = {
        "status": "mall_precomputed_image_feature_count_baseline_only",
        "input": "mall_feat.mat supplied 30-D image features, not raw RGB",
        "target": "mall_gt.mat official per-frame count",
        "train_frames_1_based": [1, 780], "validation_frames_1_based": [801, 1180],
        "final_test_frames_1_based": [1201, 2000],
        "selected_ridge_alpha": alpha,
        "validation_mae": best[0],
        "final_test_mae": float(np.mean(np.abs(test_pred-y[test_idx]))),
        "final_test_rounded_count_mae": float(np.mean(np.abs(np.rint(test_pred)-y[test_idx]))),
        "final_test_rmse": float(np.sqrt(np.mean((test_pred-y[test_idx])**2))),
        "can_predict_person_positions_or_speed": False,
        "can_process_hong_kong_raw_images": False,
    }
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "mall_count_ridge.npz", mean=mean, scale=scale,
             coefficients=coefficients, alpha=alpha)
    with (out / "mall_count_predictions.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["frame_index", "split", "true_count", "predicted_count", "rounded_predicted_count"])
        for i, pred in enumerate(predictions):
            split = ("train" if i in train_idx else "validation" if i in val_idx
                     else "final_test" if i in test_idx else "gap")
            writer.writerow([i+1, split, int(y[i]), round(float(pred), 4), round(float(pred))])
    (out / "mall_count_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
