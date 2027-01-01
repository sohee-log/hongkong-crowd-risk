"""STEP 2: three calibrated cumulative XGBoost classifiers for grades 0-3."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from .features import FEATURES, read_jsonl

HISTORY_FIELDS = (
    "density_m2", "local_max_density_m2", "density_change_m2_s",
    "mean_speed_mps", "high_density_duration_s", "direction_up_share",
    "direction_down_share", "direction_cross_share", "nearest_distance_p10_m",
    "speed_std_mps",
)
GEOMETRY_FIELDS = ("effective_width_m", "surface_length_m", "slope_deg",
                   "usable_area_m2", "has_downstream_zone",
                   "upstream_to_current_width_ratio", "downstream_to_current_width_ratio")
FEATURE_NAMES = ([f"current_{name}" for name in FEATURES]
                 + [f"history_mean_{name}" for name in HISTORY_FIELDS]
                 + [f"history_max_{name}" for name in HISTORY_FIELDS]
                 + [f"history_delta_{name}" for name in HISTORY_FIELDS]
                 + list(GEOMETRY_FIELDS))


def _deps():
    try:
        import numpy as np
        import xgboost as xgb
        from sklearn.isotonic import IsotonicRegression
        from sklearn.metrics import confusion_matrix, brier_score_loss
    except ImportError as exc:
        raise RuntimeError("Install the project with pip install -e '.[ml]' first") from exc
    return np, xgb, IsotonicRegression, confusion_matrix, brier_score_loss


def design_matrix(rows: list[dict]) -> list[dict]:
    """Create a per-zone 60s history without crossing site/session boundaries."""
    groups = defaultdict(list)
    for row in rows:
        key = (row["site_id"], row.get("session_id"), row.get("date"), row["zone_id"])
        groups[key].append(row)
    output = []
    for items in groups.values():
        items.sort(key=lambda r: r["window_end_s"])
        times = [r["window_end_s"] for r in items]
        if len(times) != len(set(times)):
            raise ValueError("Duplicate feature windows for one site/session/zone")
        for row in items:
            t = row["window_end_s"]
            past = [p for p in items if t - 60 <= p["window_end_s"] <= t]
            vector = {}
            for name in FEATURES:
                vector[f"current_{name}"] = row["features"].get(name)
            for name in HISTORY_FIELDS:
                vals = [float(p["features"][name]) for p in past
                        if p["features"].get(name) is not None]
                vector[f"history_mean_{name}"] = sum(vals) / len(vals) if vals else None
                vector[f"history_max_{name}"] = max(vals) if vals else None
                vector[f"history_delta_{name}"] = vals[-1] - vals[0] if len(vals) >= 2 else None
            for name in GEOMETRY_FIELDS:
                vector[name] = row["geometry"].get(name)
            history_times = [p["window_end_s"] for p in past]
            history_complete = (history_times[0] <= t - 60 + 1.5
                                and all(b - a <= 7.5 for a, b in zip(history_times, history_times[1:]))
                                and all(p["feature_quality"] == "ok" for p in past))
            output.append({"source": row, "vector": vector,
                           "history_complete": history_complete})
    return sorted(output, key=lambda r: (r["source"]["site_id"],
                                         str(r["source"].get("session_id")),
                                         r["source"]["window_end_s"], r["source"]["zone_id"]))


def _key(row: dict) -> tuple:
    return (row["site_id"], row.get("session_id"), row["zone_id"],
            round(float(row["window_end_s"]), 4))


def load_labels(path: str | Path) -> dict[tuple, dict]:
    labels = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        needed = {"site_id", "session_id", "date", "zone_id", "window_end_s",
                  "grade", "review_status", "reviewer_count", "evidence_ref"}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError(f"Labels require {sorted(needed)}")
        for row in reader:
            if row["review_status"] != "consensus" or int(row["reviewer_count"]) < 2:
                continue
            if not row["date"] or not row["evidence_ref"]:
                raise ValueError("Consensus label requires date and evidence_ref")
            grade = int(row["grade"])
            if grade not in (0, 1, 2, 3):
                raise ValueError("grade must be 0, 1, 2, or 3")
            key = _key(row)
            if key in labels:
                raise ValueError(f"Duplicate label: {key}")
            labels[key] = {"grade": grade, "date": row["date"],
                           "evidence_ref": row["evidence_ref"]}
    return labels


def _split_groups(samples: list[dict], seed: int = 42) -> tuple[list[int], list[int], list[int]]:
    # All windows from the same site/day go into one split.
    import random
    group_map = defaultdict(list)
    for i, sample in enumerate(samples):
        row = sample["source"]
        group_map[(row["site_id"], sample["label"]["date"])].append(i)
    groups = sorted(group_map)
    if len(groups) < 5:
        raise ValueError("Need at least 5 independent site/day groups for train/calibration/test")
    random.Random(seed).shuffle(groups)
    n_test = max(1, round(len(groups) * 0.2))
    n_cal = max(1, round(len(groups) * 0.2))
    test, cal, train = groups[:n_test], groups[n_test:n_test+n_cal], groups[n_test+n_cal:]
    return tuple(i for g in train for i in group_map[g]), tuple(i for g in cal for i in group_map[g]), tuple(i for g in test for i in group_map[g])


def _project_cumulative(values: list[float]) -> list[float]:
    """Pool adjacent violations, yielding q1 >= q2 >= q3."""
    blocks = [[min(max(float(v), 0.0), 1.0), 1] for v in values]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] < blocks[i+1][0]:
            a, b = blocks[i], blocks[i+1]
            blocks[i:i+2] = [[(a[0]*a[1]+b[0]*b[1])/(a[1]+b[1]), a[1]+b[1]]]
            i = max(0, i-1)
        else:
            i += 1
    result = []
    for value, count in blocks:
        result.extend([value] * count)
    return result


def _grade_probabilities(q: list[float]) -> list[float]:
    q1, q2, q3 = _project_cumulative(q)
    return [1-q1, q1-q2, q2-q3, q3]


def _choose_cutoff(probabilities: list[float], truth: list[bool], beta: float) -> float:
    """Tune one cumulative boundary on calibration data; recall gets beta>1 weight."""
    best_cutoff, best_score = 0.5, -1.0
    for cutoff in [i / 100 for i in range(5, 96)]:
        tp = sum(p >= cutoff and y for p, y in zip(probabilities, truth))
        fp = sum(p >= cutoff and not y for p, y in zip(probabilities, truth))
        fn = sum(p < cutoff and y for p, y in zip(probabilities, truth))
        score = (1 + beta*beta) * tp / ((1 + beta*beta)*tp + beta*beta*fn + fp) if tp else 0
        if score > best_score + 1e-12:
            best_cutoff, best_score = cutoff, score
    return best_cutoff


def _decide_grade(cumulative: list[float], cutoffs: dict[str, float]) -> int:
    q = _project_cumulative(cumulative)
    return max((grade for grade in (1, 2, 3) if q[grade-1] >= cutoffs[str(grade)]),
               default=0)


def _matrix(items: list[dict], np):
    return np.asarray([[float(item["vector"][name]) for name in FEATURE_NAMES]
                       for item in items], dtype=float)


def _complete(item: dict) -> bool:
    return (item["source"]["feature_quality"] == "ok" and item["history_complete"]
            and all(isinstance(item["vector"].get(name), (int, float))
                    and math.isfinite(float(item["vector"][name])) for name in FEATURE_NAMES))


def train(feature_files: list[str | Path], labels_path: str | Path,
          model_dir: str | Path, seed: int = 42) -> dict:
    rows = [row for path in feature_files for row in read_jsonl(path)]
    labels = load_labels(labels_path)
    samples = []
    for item in design_matrix(rows):
        row = item["source"]
        label = labels.get(_key(row))
        if label and _complete(item):
            if row.get("demo_only") is not False:
                raise ValueError("Cannot train risk model on synthetic geometry/features")
            item["label"] = label
            samples.append(item)
    if not samples:
        raise ValueError("No complete human-labelled real-world windows")
    definitions = {json.dumps(s["source"].get("feature_config"), sort_keys=True)
                   for s in samples}
    if len(definitions) != 1:
        raise ValueError("All training windows must use the same STEP 1 feature configuration")
    feature_config = samples[0]["source"]["feature_config"]
    if feature_config.get("rho_high_m2") is None:
        raise ValueError("rho_high_m2 must be documented before STEP 2 training")
    train_idx, cal_idx, test_idx = _split_groups(samples, seed)
    np, xgb, IsotonicRegression, confusion_matrix, brier_score_loss = _deps()
    x, y = _matrix(samples, np), np.asarray([s["label"]["grade"] for s in samples])
    for threshold in (1, 2, 3):
        binary = (y >= threshold).astype(int)
        if any(len(set(binary[list(idx)])) < 2 for idx in (train_idx, cal_idx, test_idx)):
            raise ValueError(f"Both classes for Y>={threshold} required in each split")
    out = Path(model_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Model directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    models, calibrators = {}, {}
    cal_probabilities = []
    for threshold in (1, 2, 3):
        binary = (y >= threshold).astype(int)
        model = xgb.XGBClassifier(n_estimators=160, max_depth=3, learning_rate=0.05,
                                  subsample=0.85, colsample_bytree=0.9, objective="binary:logistic",
                                  eval_metric="logloss", random_state=seed, n_jobs=2)
        model.fit(x[list(train_idx)], binary[list(train_idx)])
        raw_cal = model.predict_proba(x[list(cal_idx)])[:, 1]
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(raw_cal, binary[list(cal_idx)])
        model.save_model(out / f"ordinal_ge_{threshold}.json")
        models[threshold] = model
        calibrators[str(threshold)] = {"x": calibrator.X_thresholds_.tolist(),
                                       "y": calibrator.y_thresholds_.tolist()}
        cal_probabilities.append(calibrator.transform(raw_cal).tolist())
    projected_cal = [_project_cumulative([cal_probabilities[k][j] for k in range(3)])
                     for j in range(len(cal_idx))]
    cutoffs = {str(k): _choose_cutoff([q[k-1] for q in projected_cal],
                                     [bool(value >= k) for value in y[list(cal_idx)]],
                                     beta=1 if k == 1 else 2)
               for k in (1, 2, 3)}
    predictions = []
    brier = {}
    for threshold, model in models.items():
        raw = model.predict_proba(x[list(test_idx)])[:, 1]
        cal = calibrators[str(threshold)]
        adjusted = np.interp(raw, cal["x"], cal["y"])
        predictions.append(adjusted)
        brier[f"ge_{threshold}"] = float(brier_score_loss((y[list(test_idx)] >= threshold).astype(int), adjusted))
    estimated = [_decide_grade([predictions[k][j] for k in range(3)], cutoffs)
                 for j in range(len(test_idx))]
    truth = y[list(test_idx)].tolist()
    high = [i for i, v in enumerate(truth) if v >= 2]
    report = {
        "status": "research_only_not_operationally_validated",
        "train_windows": len(train_idx), "calibration_windows": len(cal_idx),
        "test_windows": len(test_idx), "groups": len(set((s['source']['site_id'], s['label']['date']) for s in samples)),
        "confusion_matrix_rows_true_cols_pred": confusion_matrix(truth, estimated, labels=[0,1,2,3]).tolist(),
        "grade_ge_2_underclassification_rate": (sum(estimated[i] < 2 for i in high)/len(high) if high else None),
        "grade_ge_2_false_alarm_rate": (sum(estimated[i] >= 2 for i, v in enumerate(truth) if v < 2)
                                          / max(1, sum(v < 2 for v in truth))),
        "decision_cutoffs_chosen_on_calibration": cutoffs,
        "brier_score": brier,
        "missing_window_rate_before_training": 1 - len(samples)/max(len(labels), 1),
    }
    metadata = {"status": report["status"], "feature_names": FEATURE_NAMES,
                "calibrators": calibrators, "decision_cutoffs": cutoffs,
                "feature_config": feature_config,
                "seed": seed, "report": report,
                "label_source": "multi_reviewer_consensus", "risk_model_trained": True,
                "operational_valid": False}
    (out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def predict(feature_files: list[str | Path], model_dir: str | Path,
            output: str | Path) -> list[dict]:
    np, xgb, *_ = _deps()
    folder = Path(model_dir)
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if meta["feature_names"] != FEATURE_NAMES or not meta.get("risk_model_trained"):
        raise ValueError("Invalid or incompatible model bundle")
    models = {}
    for threshold in (1, 2, 3):
        model = xgb.XGBClassifier()
        model.load_model(folder / f"ordinal_ge_{threshold}.json")
        models[threshold] = model
    rows = design_matrix([row for path in feature_files for row in read_jsonl(path)])
    output_rows = []
    for item in rows:
        row = item["source"]
        result = {"site_id": row["site_id"], "session_id": row.get("session_id"),
                  "zone_id": row["zone_id"], "window_end_s": row["window_end_s"],
                  "features": row["features"], "feature_quality": row["feature_quality"],
                  "model_status": meta["status"], "grade": None, "grade_probabilities": None,
                  "influential_features": [], "reason": None}
        if row.get("demo_only") or not _complete(item) or row.get("feature_config") != meta["feature_config"]:
            result["reason"] = ("synthetic_site" if row.get("demo_only")
                                else "feature_definition_mismatch" if row.get("feature_config") != meta["feature_config"]
                                else "missing_or_unverified_features")
        else:
            x = _matrix([item], np)
            cumulative, contributions = [], []
            for threshold in (1, 2, 3):
                model = models[threshold]
                raw = float(model.predict_proba(x)[0, 1])
                cal = meta["calibrators"][str(threshold)]
                cumulative.append(float(np.interp(raw, cal["x"], cal["y"])))
                contribution = model.get_booster().predict(xgb.DMatrix(x),
                                                            pred_contribs=True)[0][:-1]
                contributions.append(contribution)
            probs = _grade_probabilities(cumulative)
            grade = _decide_grade(cumulative, meta["decision_cutoffs"])
            boundary = max(0, min(grade-1, 2))
            top = np.argsort(np.abs(contributions[boundary]))[-4:][::-1]
            result.update(grade=grade, grade_probabilities=probs,
                          influential_features=[{"name": FEATURE_NAMES[i],
                                                 "raw_model_contribution": float(contributions[boundary][i])}
                                                for i in top])
        output_rows.append(result)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with Path(output).open("w", encoding="utf-8") as fh:
        for row in output_rows:
            fh.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return output_rows
