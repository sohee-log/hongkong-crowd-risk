"""평가 담당용: v2와 v3 등급을 '정답 좌표'와 '모델 예측'에서 각각 내어 비교한다.

사용 예 (저장소 루트에서)
  python tools/compare_grades.py --tracks outputs/mall_torchvision_conf01/torchvision_tracks.csv --min-confidence 0.1

주의: Mall에는 위험 정답이 없다. 여기서 '정답 등급'은 사람이 찍은 머리 좌표로 계산한 등급이며 안전 정답이 아니다.
"""
from __future__ import annotations  # 타입 표기용 설정

import argparse  # 명령줄 옵션을 읽는 도구
import copy  # 원본을 건드리지 않고 복사하는 도구
import csv  # CSV를 읽고 쓰는 도구
import json  # 결과를 JSON으로 저장하는 도구
import sys  # 파이썬 경로를 조정하는 도구
from pathlib import Path  # 파일 경로 도구

ROOT = Path(__file__).resolve().parents[1]  # 저장소 루트 폴더
sys.path.insert(0, str(ROOT / "src"))  # src 안의 crowd_risk를 불러올 수 있게 한다

from crowd_risk.features import read_jsonl, run_tracks, write_jsonl  # 피처 계산·저장 함수
from crowd_risk.mall import prepare_mall  # Mall 정답 좌표를 Track 형식으로 바꾸는 함수
from crowd_risk.risk_grade import density_grade, evaluate_rows, load_policy  # 새 등급 로직
from crowd_risk.risk_proxy import _evaluate, fit_reference  # 기존 등급 로직과 기준 분포

SITE = ROOT / "configs" / "mall_virtual_alley.json"  # 가상 골목 설정


def rewrite(source: Path, target: Path, start: int = 0, count: int | None = None) -> None:
    """정답은 필요한 프레임만 자르고, 예측은 머리 좌표로 통일한 CSV를 만든다."""
    with source.open(encoding="utf-8", newline="") as fh:  # 원본 CSV 열기
        rows = list(csv.DictReader(fh))  # 한 줄씩 딕셔너리로 읽기
    with target.open("w", encoding="utf-8", newline="") as fh:  # 새 CSV 열기
        writer = csv.writer(fh)  # CSV 쓰기 도구
        writer.writerow(["time_s", "track_id", "u_px", "v_px", "confidence", "tracking_quality"])  # 머리글
        for row in rows:  # 한 사람씩
            time_s = float(row["time_s"]) - start  # 잘라낸 구간의 시작을 0초로 맞춤
            if time_s < 0 or (count is not None and time_s >= count):  # 비교 구간 밖이면
                continue  # 건너뜀
            u = row.get("head_u_px") or row["u_px"]  # 머리 가로 좌표가 있으면 사용
            v = row.get("head_v_px") or row["v_px"]  # 머리 세로 좌표가 있으면 사용
            writer.writerow([time_s, row["track_id"], u, v, row["confidence"], row["tracking_quality"]])  # 저장


def scaled(rows: list[dict], factor: float) -> list[dict]:
    """같은 장면에 사람이 factor배 있었다고 가정한 가상 실험용 데이터를 만든다."""
    result = copy.deepcopy(rows)  # 원본 보존
    for row in result:  # 구간마다
        for name in ("density_m2", "local_max_density_m2", "density_change_m2_s", "n_total"):  # 인원에 비례하는 값만
            if row["features"][name] is not None:  # 값이 있으면
                row["features"][name] *= factor  # factor배
    return result  # 늘린 데이터 반환


def grade(rows: list[dict], rules: str, folder: Path, policy: dict) -> list[int | None]:
    """기준 분포를 적합하고 등급 목록을 반환한다."""
    path = folder / "_temp_features.jsonl"  # 임시 피처 파일
    write_jsonl(path, rows)  # 기준 분포 함수가 파일을 요구하므로 저장
    model = fit_reference([path], folder / "_temp_reference.json")  # 구역별 p20/p80/p95 적합
    if rules == "v2":  # 기존 로직이면
        return [_evaluate(row, model)["research_grade"] for row in rows]  # 구간마다 따로 판단
    return [r["research_grade"] for r in evaluate_rows(rows, model, policy)]  # 새 로직은 시간 순서까지 사용


def kappa(pairs: list[tuple[int, int]]) -> float | None:
    """우연히 맞을 확률을 뺀 일치도(Cohen's kappa). 1=완전 일치, 0=우연 수준."""
    n = len(pairs)  # 비교한 개수
    if not n:  # 비교할 것이 없으면
        return None  # 계산 불가
    observed = sum(a == b for a, b in pairs) / n  # 실제 일치율
    expected = sum((sum(a == g for a, _ in pairs) / n) * (sum(b == g for _, b in pairs) / n) for g in range(4))  # 우연 일치율
    return (observed - expected) / (1 - expected) if expected < 1 else None  # 모두 한 등급이면 정의되지 않음


def changes(rows: list[dict], grades: list[int | None]) -> int:
    """구역별로 바로 앞 구간과 등급이 달라진 횟수. 클수록 많이 깜빡인다."""
    total = 0  # 변화 횟수
    for zone in {row["zone_id"] for row in rows}:  # 구역마다
        line = [g for row, g in zip(rows, grades) if row["zone_id"] == zone and g is not None]  # 시간순 등급
        total += sum(a != b for a, b in zip(line, line[1:]))  # 이웃끼리 다르면 +1
    return total  # 합계 반환


def compare(truth: list[dict], pred: list[dict], rules: str, folder: Path, policy: dict) -> dict:
    """정답 좌표 등급과 예측 등급을 비교한 지표를 만든다."""
    a, b = grade(truth, rules, folder, policy), grade(pred, rules, folder, policy)  # 정답 등급, 예측 등급
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]  # 둘 다 등급이 있는 구간
    return {"rules": rules, "compared": len(pairs),  # 규칙 이름과 비교 개수
            "agreement": sum(x == y for x, y in pairs) / len(pairs),  # 등급 일치율
            "kappa": kappa(pairs),  # 우연을 뺀 일치도
            "under": sum(y < x for x, y in pairs) / len(pairs),  # 과소분류: 실제보다 낮게 낸 비율
            "over": sum(y > x for x, y in pairs) / len(pairs),  # 과대분류: 실제보다 높게 낸 비율
            "ungraded_pred": sum(y is None for y in b),  # 예측에서 등급을 못 낸 수
            "changes_truth": changes(truth, a), "changes_pred": changes(pred, b),  # 깜빡임 횟수
            "truth_counts": {str(g): sum(x == g for x in a) for g in (0, 1, 2, 3, None)},  # 정답 등급 분포
            "pred_counts": {str(g): sum(y == g for y in b) for g in (0, 1, 2, 3, None)}}  # 예측 등급 분포


def sensitivity(rows: list[dict], folder: Path, policy: dict) -> dict:
    """기준값을 하나씩만 바꿨을 때 등급이 바뀐 구간의 비율."""
    base = grade(rows, "v3", folder, policy)  # 원래 기준의 등급
    low, mid, high = policy["grade_density_m2"]  # 밀도 경계 3개
    trials = {"밀도 경계 모두 -0.5": {"grade_density_m2": [low-.5, mid-.5, high-.5]},  # 더 엄격하게
              "밀도 경계 모두 +0.5": {"grade_density_m2": [low+.5, mid+.5, high+.5]},  # 더 느슨하게
              "신호 반영 밀도 2.0→1.5": {"signal_gate_density_m2": 1.5},  # 신호를 더 일찍 반영
              "신호 반영 밀도 2.0→2.5": {"signal_gate_density_m2": 2.5},  # 신호를 더 늦게 반영
              "필요 신호 수 -1": {"signals_needed_bottleneck": policy["signals_needed_bottleneck"] - 1,
                              "signals_needed_open": policy["signals_needed_open"] - 1},  # 가산을 쉽게
              "필요 신호 수 +1": {"signals_needed_bottleneck": policy["signals_needed_bottleneck"] + 1,
                              "signals_needed_open": policy["signals_needed_open"] + 1}}  # 가산을 어렵게
    return {name: sum(x != y for x, y in zip(base, grade(rows, "v3", folder, {**policy, **change}))) / len(rows)
            for name, change in trials.items()}  # 바뀐 비율


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)  # 옵션 설명
    parser.add_argument("--tracks", type=Path, required=True, help="모델 예측 Track CSV")  # 비교할 예측
    parser.add_argument("--data", type=Path, default=ROOT.parent / "원본데이터" / "Mall_Dataset" / "mall_dataset")  # Mall 위치
    parser.add_argument("--start", type=int, default=801)  # 첫 사진 번호
    parser.add_argument("--end", type=int, default=1200)  # 마지막 사진 번호
    parser.add_argument("--min-confidence", type=float, default=0.25)  # 검출 신뢰도 하한
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "grade_comparison")  # 결과 폴더
    args = parser.parse_args()  # 옵션 읽기
    args.out.mkdir(parents=True, exist_ok=True)  # 결과 폴더 만들기
    prepare_mall(args.data, SITE, args.out / "truth", limit_frames=args.end)  # 정답 좌표 → Track
    rewrite(args.out / "truth" / "mall_gt_assisted_tracks.csv", args.out / "truth.csv",
            args.start - 1, args.end - args.start + 1)  # 비교 구간만 자르기
    rewrite(args.tracks, args.out / "pred.csv")  # 예측도 머리 좌표로 통일
    truth = run_tracks(args.out / "truth.csv", SITE, args.out / "truth.jsonl", rho_high=3.0)  # 정답 피처
    pred = run_tracks(args.out / "pred.csv", SITE, args.out / "pred.jsonl", rho_high=3.0,
                      min_confidence=args.min_confidence)  # 예측 피처
    key = lambda row: (row["window_end_s"], row["zone_id"])  # 짝을 맞출 기준: 시각+구역
    if [key(r) for r in truth] != [key(r) for r in pred]:  # 두 목록의 짝이 다르면
        raise ValueError("Truth and prediction windows do not match; check --start/--end")  # 중단
    policy = load_policy()  # 기준값 읽기
    true_n = [r["features"]["n_zone"] for r in truth]  # 구역별 정답 인원
    errors = [p["features"]["n_zone"] - t for p, t in zip(pred, true_n)]  # 구역별 인원 오차
    ratio = sum(map(abs, errors)) / sum(true_n)  # 정답 대비 오차 비율
    levels = policy["grade_density_m2"]  # 밀도 경계
    report = {"note": "위험 정답이 아니라 정답 좌표로 계산한 등급과의 비교. 면적은 가상값.",
              "windows": len(truth), "zone_count_mae": sum(map(abs, errors)) / len(errors),  # 구역 인원 MAE
              "zone_count_rmse": (sum(e * e for e in errors) / len(errors)) ** .5,  # 구역 인원 RMSE
              "zone_count_error_ratio": ratio, "by_scale": {}}  # 오차 비율과 배율별 결과
    for factor in (1, 2, 3):  # 실제 인원, 가상 2배, 가상 3배
        t, p = scaled(truth, factor), scaled(pred, factor)  # 정답과 예측을 같은 배율로 늘림
        density = [r["features"]["density_m2"] for r in t]  # 정답 밀도
        stable = sum(density_grade(d * (1 - ratio), levels) == density_grade(d * (1 + ratio), levels)
                     for d in density) / len(density)  # 인원 오차만큼 흔들어도 기본 등급이 그대로인 비율
        report["by_scale"][f"x{factor}"] = {"max_density": max(density), "stable_under_count_error": stable,
                                             "v2": compare(t, p, "v2", args.out, policy),
                                             "v3": compare(t, p, "v3", args.out, policy),
                                             "sensitivity_v3": sensitivity(t, args.out, policy)}  # 한 배율의 결과
    (args.out / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")  # 저장
    print(f"구역 인원 MAE {report['zone_count_mae']:.2f}명, RMSE {report['zone_count_rmse']:.2f}명, 오차 비율 {ratio:.0%}")  # 요약
    for name, item in report["by_scale"].items():  # 배율마다
        print(f"\n[{name}] 최대 밀도 {item['max_density']:.2f}명/㎡ · 인원 오차에도 등급 유지 {item['stable_under_count_error']:.0%}")  # 상황
        for rules in ("v2", "v3"):  # 두 규칙 나란히
            r = item[rules]  # 결과 꺼내기
            k = "정의 안 됨" if r["kappa"] is None else f"{r['kappa']:.2f}"  # 카파 표시
            print(f"  {rules}: 일치 {r['agreement']:.0%} 카파 {k} 과소 {r['under']:.0%} 과대 {r['over']:.0%}"
                  f" 미산출 {r['ungraded_pred']} 변화 {r['changes_truth']}/{r['changes_pred']}"
                  f"\n      정답 {r['truth_counts']}\n      예측 {r['pred_counts']}")  # 지표 한 줄
        print("  v3 기준값 민감도:", {k: f"{v:.0%}" for k, v in item["sensitivity_v3"].items()})  # 기준값을 흔든 결과


if __name__ == "__main__":  # 직접 실행했을 때만
    main()  # 시작
