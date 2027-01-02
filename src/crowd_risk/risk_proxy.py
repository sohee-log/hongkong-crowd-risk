"""Unlabelled reference quantiles + explicit interaction rules.

The output is a relative research signal, never a validated safety risk grade.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .features import read_jsonl, write_jsonl


FIELDS = ("n_total", "density_m2", "local_max_density_m2", "density_change_m2_s",
          "mean_speed_mps", "high_density_duration_s", "nearest_distance_p10_m",
          "speed_std_mps", "opposing_flow_share")


def _value(row: dict, field: str) -> float | None:
    features = row["features"]
    if field == "opposing_flow_share":
        up, down = features.get("direction_up_share"), features.get("direction_down_share")
        return min(up, down) if up is not None and down is not None else None
    return features.get(field)


def _quantile(values: list[float], q: float) -> float:
    values = sorted(values)
    position = (len(values) - 1) * q
    lo = int(position)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (position-lo)


def fit_reference(feature_files: list[str | Path], output: str | Path,
                  reference_end_s: float | None = None) -> dict:
    rows = [r for path in feature_files for r in read_jsonl(path)]
    if not rows:
        raise ValueError("No feature windows")
    if reference_end_s is None:
        reference_end_s = _quantile([float(r["window_end_s"]) for r in rows], 0.5)
    reference = [r for r in rows if r["window_end_s"] <= reference_end_s]
    if len(reference) < 50:
        raise ValueError("Need at least 50 reference zone-windows")
    definitions = {json.dumps(r.get("feature_config"), sort_keys=True) for r in reference}
    if len(definitions) != 1:
        raise ValueError("Reference feature definitions disagree")
    limits_by_zone = {}
    reference_windows_by_zone = {}
    insufficient_by_zone = {}
    for zone in sorted({r["zone_id"] for r in reference}):
        zone_rows = [r for r in reference if r["zone_id"] == zone]
        reference_windows_by_zone[zone] = len(zone_rows)
        limits_by_zone[zone] = {}
        insufficient_by_zone[zone] = []
        for field in FIELDS:
            values = [float(value) for r in zone_rows
                      if (value := _value(r, field)) is not None and math.isfinite(float(value))]
            if len(values) < 20:
                insufficient_by_zone[zone].append(field)
                continue
            limits_by_zone[zone][field] = {
                "p20": _quantile(values, .2), "p80": _quantile(values, .8),
                "p95": _quantile(values, .95), "n": len(values)}
    model = {
        "status": "unlabelled_relative_research_proxy",
        "reference_zone_windows": len(reference),
        "reference_windows_by_zone": reference_windows_by_zone,
        "reference_end_s": reference_end_s,
        "feature_config": reference[0]["feature_config"],
        "limits_by_zone": limits_by_zone,
        "insufficient_by_zone": insufficient_by_zone,
        "uninformative_by_zone": {zone: (["opposing_flow_share_at_ceiling"]
                                   if limits.get("opposing_flow_share", {}).get("p95", 0) >= .5 else [])
                                  for zone, limits in limits_by_zone.items()},
        "rule_version": "interaction_rules_v2_zone_reference",
        "operational_valid": False,
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(model, ensure_ascii=False, indent=2), encoding="utf-8")
    return model


def _evaluate(row: dict, model: dict) -> dict:
    f = row["features"]
    result = {"site_id": row["site_id"], "zone_id": row["zone_id"],
              "session_id": row.get("session_id"), "window_end_s": row["window_end_s"],
              "research_grade": None, "signals": [], "context": [], "rule_checks": {}, "reasons": [],
              "feature_quality": row["feature_quality"],
              "metric_status": row.get("metric_status"),
              "status": model["status"], "operational_valid": False}
    if row.get("feature_config") != model["feature_config"]:
        result["reasons"] = ["feature_definition_mismatch"]
        return result
    t = model["limits_by_zone"].get(row["zone_id"])
    if t is None:
        result["reasons"] = ["no_zone_reference"]
        return result
    unavailable = [name for name in FIELDS if name not in t]
    if unavailable:
        result["reasons"] = ["insufficient_zone_reference:" + ",".join(unavailable)]
        return result
    required = [name for name in FIELDS if name != "opposing_flow_share"] + [
        "direction_up_share", "direction_down_share", "direction_cross_share"]
    missing = [name for name in required if f.get(name) is None]
    if missing:
        result["reasons"] = ["missing:" + ",".join(missing)]
        return result
    high_total = f["n_total"] >= t["n_total"]["p80"]
    high_density = f["density_m2"] >= t["density_m2"]["p80"]
    high_local = f["local_max_density_m2"] >= t["local_max_density_m2"]["p80"]
    crowded = high_density and (high_local or high_total)
    severe = (f["density_m2"] >= t["density_m2"]["p95"]
              and f["local_max_density_m2"] >= t["local_max_density_m2"]["p95"])
    buildup = (f["density_change_m2_s"] > 0
               and f["density_change_m2_s"] >= t["density_change_m2_s"]["p80"])
    slow = f["mean_speed_mps"] <= t["mean_speed_mps"]["p20"]
    close = f["nearest_distance_p10_m"] <= t["nearest_distance_p10_m"]["p20"]
    sustained = (f["high_density_duration_s"] > 0
                 and f["high_density_duration_s"] >= t["high_density_duration_s"]["p80"])
    opposing_share = min(f["direction_up_share"], f["direction_down_share"])
    counterflow = (t["opposing_flow_share"]["p95"] < .5
                   and opposing_share >= 0.2
                   and opposing_share > t["opposing_flow_share"]["p95"])
    uneven_speed = f["speed_std_mps"] >= t["speed_std_mps"]["p80"]
    geometry = row["geometry"]
    bottleneck = geometry["upstream_to_current_width_ratio"] >= 1.2
    slope = geometry["slope_deg"] > 0
    signals = {"crowded": crowded, "severe_local_crowding": severe,
               "density_rising": buildup, "slow_flow": slow, "close_spacing": close,
               "high_density_persists": sustained, "opposing_flow": counterflow,
               "speed_dispersion": uneven_speed}
    active = [name for name, value in signals.items() if value]
    disturbance_count = sum((buildup, slow, close, sustained, counterflow, uneven_speed))
    grade1 = crowded or (buildup and high_local)
    grade2 = ((crowded and disturbance_count >= 2
               and (bottleneck or disturbance_count >= 3)) or (severe and bottleneck))
    grade3 = (severe and bottleneck and sustained
              and sum((slow, close, buildup, counterflow, uneven_speed)) >= 2)
    grade = 0
    if grade1:
        grade = 1
    if grade2:
        grade = 2
    if grade3:
        grade = 3
    result["research_grade"] = grade
    result["signals"] = active
    result["context"] = [name for name, value in (("bottleneck", bottleneck),
                                                  ("slope_present", slope)) if value]
    result["rule_checks"] = {
        "grade_1": {"met": grade1, "crowded": crowded,
                    "local_plus_rising": buildup and high_local},
        "grade_2": {"met": grade2, "crowded": crowded,
                    "disturbance_count": disturbance_count,
                    "bottleneck": bottleneck, "severe": severe},
        "grade_3": {"met": grade3, "severe": severe, "bottleneck": bottleneck,
                    "sustained": sustained,
                    "additional_count": sum((slow, close, buildup, counterflow, uneven_speed))},
    }
    result["reasons"] = (["relative_quantiles_and_joint_conditions_not_safety_thresholds"]
                         + (["tracking_quality_partial"] if row["feature_quality"] != "ok" else []))
    return result


def score(feature_files: list[str | Path], reference_path: str | Path,
          output: str | Path, rules: str = "v3",
          policy_path: str | Path | None = None) -> dict:
    model = json.loads(Path(reference_path).read_text(encoding="utf-8"))
    if model.get("status") != "unlabelled_relative_research_proxy":
        raise ValueError("Invalid reference model")
    features = [r for path in feature_files for r in read_jsonl(path)]
    if rules == "v3":
        from .risk_grade import evaluate_rows, load_policy
        rows = evaluate_rows(features, model, load_policy(policy_path))
    elif rules == "v2":
        rows = [_evaluate(r, model) for r in features]
    else:
        raise ValueError("rules must be v2 or v3")
    write_jsonl(output, rows)
    counts = {str(i): sum(r["research_grade"] == i for r in rows) for i in range(4)}
    return {"output": str(output), "rules": rules, "research_grade_counts": counts,
            "ungraded": sum(r["research_grade"] is None for r in rows),
            "status": model["status"], "operational_valid": False}
