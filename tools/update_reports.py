"""Copy compact, shareable experiment reports from ignored outputs/."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from collections import Counter

from audit_outputs import audit

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "mall_pixel_demo"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
shutil.copyfile(OUTPUT / "pixel_evaluation.json", REPORTS / "pixel_evaluation.json")
shutil.copyfile(ROOT / "models" / "mall_pixel_baseline.json", REPORTS / "pixel_training.json")
rows = [json.loads(line) for line in (OUTPUT / "research_grades.jsonl").read_text(encoding="utf-8").splitlines()]
summary = {
    "status": "unlabelled_relative_research_proxy",
    "operational_valid": False,
    "windows": len(rows),
    "grades": {str(k): sum(r["research_grade"] == k for r in rows) for k in range(4)},
    "ungraded": sum(r["research_grade"] is None for r in rows),
    "quality_partial": sum(r["feature_quality"] == "partial" for r in rows),
    "grade3_examples": [{"zone_id": r["zone_id"], "time_s": r["window_end_s"],
                         "signals": r["signals"]} for r in rows if r["research_grade"] == 3],
}
(REPORTS / "proxy_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
tv = ROOT / "outputs" / "mall_torchvision_conf01"
if (tv / "research_grades.jsonl").is_file():
    shutil.copyfile(tv / "evaluation.json", REPORTS / "torchvision_evaluation.json")
    ev = json.loads((tv / "evaluation.json").read_text(encoding="utf-8"))
    run = json.loads((tv / "torchvision_report.json").read_text(encoding="utf-8"))
    reference = json.loads((tv / "risk_reference.json").read_text(encoding="utf-8"))
    grades = [json.loads(line) for line in (tv / "research_grades.jsonl").read_text(encoding="utf-8").splitlines()]
    features = [json.loads(line) for line in (tv / "torchvision_features.jsonl").read_text(encoding="utf-8").splitlines()]
    current_audit = audit()
    tv_summary = {"model": run["model"], "frames": run["input_frames"], "confidence": 0.1,
                  "count_mae": ev["count_mae"],
                  "head_precision_20px": ev["head_precision_20px"],
                  "head_recall_20px": ev["head_recall_20px"],
                  "feature_windows": len(features),
                  "feature_quality": dict(Counter(r["feature_quality"] for r in features)),
                  "research_grade_counts": dict(Counter(str(r["research_grade"]) if r["research_grade"] is not None else "null"
                                                         for r in grades)),
                  "reference_end_s": reference["reference_end_s"],
                  "reference_windows_by_zone": reference["reference_windows_by_zone"],
                  "rule_version": grades[0].get("rule_version", reference["rule_version"]),
                  "operational_valid": False}
    (REPORTS / "torchvision_summary.json").write_text(json.dumps(tv_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (REPORTS / "dashboard_audit_after.json").write_text(json.dumps(current_audit, ensure_ascii=False, indent=2), encoding="utf-8")
print("Updated reports/ from outputs/")
