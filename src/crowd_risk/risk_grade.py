"""위험등급 로직 v3: 절대 밀도로 기본 등급을 정하고, 흐름 신호로 한 단계만 올린다.

전체 흐름
  1) 기본 등급 : 밀도가 3 / 4 / 5명/㎡ 이상이면 1 / 2 / 3등급
  2) 신호 가산 : 밀도 2명/㎡ 이상이고 나쁜 신호가 여러 개 겹치면 +1등급 (최대 3)
  3) 결측 처리 : 속도·방향이 없어도 밀도만으로 등급을 낸다
  4) 깜빡임 방지: 올릴 때는 바로, 내릴 때는 2구간 연속 낮아야 내린다

출력은 연구용 상대 신호이며 검증된 안전 판정이 아니다.
"""
from __future__ import annotations  # 타입 표기를 최신 문법으로 쓰기 위한 설정

import json  # JSON 설정 파일을 읽는 도구
from collections import defaultdict  # 없는 키를 빈 목록으로 시작하는 딕셔너리
from pathlib import Path  # 파일 경로를 다루는 도구

RULE_VERSION = "absolute_density_rules_v3"  # 결과 파일에 남길 규칙 이름
DEFAULT_POLICY = Path(__file__).resolve().parents[2] / "configs" / "grade_policy.json"  # 기본 기준값 파일


def load_policy(path: str | Path | None = None) -> dict:
    """기준값 파일을 읽고, 경계값이 말이 되는지 검사한다."""
    policy = json.loads(Path(path or DEFAULT_POLICY).read_text(encoding="utf-8"))  # 파일 → 딕셔너리
    levels = policy["grade_density_m2"]  # 1·2·3등급이 시작되는 밀도 3개
    if len(levels) != 3 or not 0 < levels[0] < levels[1] < levels[2]:  # 3개가 오름차순인지 확인
        raise ValueError("grade_density_m2 must be three increasing positive values")  # 아니면 중단
    if not 0 < policy["signal_gate_density_m2"] <= levels[0]:  # 신호를 볼 최소 밀도는 1등급 경계 이하
        raise ValueError("signal_gate_density_m2 must be positive and at most the grade-1 density")  # 아니면 중단
    return policy  # 검사를 통과한 기준값 반환


def density_grade(density: float, levels: list[float]) -> int:
    """넘은 경계의 개수가 곧 등급이다. 예: 4.2명/㎡ → 3과 4를 넘음 → 2등급."""
    return sum(density >= level for level in levels)  # True는 1로 더해진다


def find_signals(features: dict, limits: dict) -> dict[str, bool]:
    """이 구역의 평소 범위(p20/p80/p95)와 비교해 나쁜 신호를 찾는다. 값이 없으면 꺼진 것으로 둔다."""
    def over(name: str, q: str) -> bool:  # 값이 평소의 상위 기준(q) 이상인가
        value = features.get(name)  # 현재 값
        return value is not None and name in limits and value >= limits[name][q]  # 결측·기준 없음이면 False

    def under(name: str) -> bool:  # 값이 평소의 하위 20% 이하인가
        value = features.get(name)  # 현재 값
        return value is not None and name in limits and value <= limits[name]["p20"]  # 낮을수록 나쁜 지표용

    change = features.get("density_change_m2_s")  # 밀도가 초당 얼마나 변했나
    up, down = features.get("direction_up_share"), features.get("direction_down_share")  # 오르는·내려오는 비율
    opposing = min(up, down) if up is not None and down is not None else 0.0  # 둘 중 작은 쪽 = 맞부딪히는 정도
    usual = limits.get("opposing_flow_share", {}).get("p95", 0.5)  # 평소 역방향 비율의 상위 5% 지점
    return {
        "density_rising": change is not None and change > 0 and over("density_change_m2_s", "p80"),  # 축적
        "slow_flow": under("mean_speed_mps"),  # 정체
        "close_spacing": under("nearest_distance_p10_m"),  # 사람 간격이 좁음
        "opposing_flow": usual < 0.5 and opposing >= 0.2 and opposing > usual,  # 역방향 흐름(v2 조건 유지)
        "speed_dispersion": over("speed_std_mps", "p80"),  # 속도가 제각각
    }


def raw_grade(row: dict, limits: dict, policy: dict, dense_streak: int) -> dict:
    """한 구역·한 구간의 등급을 계산한다(깜빡임 방지 전)."""
    density = row["features"]["density_m2"]  # 구역 인원 ÷ 구역 면적
    base = density_grade(density, policy["grade_density_m2"])  # 1단계: 기본 등급
    reasons = []  # 등급이 나온 이유를 모을 목록
    local = row["features"].get("local_max_density_m2")  # 구역 안 가장 붐비는 1㎡의 인원
    measured = row.get("metric_status") == "calibrated_ground_mapping"  # 면적·좌표를 실측했는가
    if measured and local is not None and local >= policy["local_danger_density_m2"] and base < 2:  # 구석만 위험한 경우
        base = 2  # 구역 평균에 가려지지 않게 최소 2등급
        reasons.append("local_danger_floor")  # 이유 기록
    signals = find_signals(row["features"], limits)  # 2단계: 흐름 신호 5개 확인
    signals["high_density_persists"] = dense_streak >= policy["sustained_windows"]  # 2명/㎡ 이상이 연속됐는가
    count = sum(signals.values())  # 켜진 신호 개수
    bottleneck = row["geometry"]["upstream_to_current_width_ratio"] >= 1.2  # 앞 구역보다 1.2배 이상 좁아지는가
    needed = policy["signals_needed_bottleneck"] if bottleneck else policy["signals_needed_open"]  # 필요한 신호 수
    gate = density >= policy["signal_gate_density_m2"]  # 신호를 반영할 만큼 붐비는가
    raised = gate and count >= needed  # 두 조건을 모두 만족하면 가산
    grade = min(3, base + int(raised))  # 한 단계만 올리고 3을 넘지 않게 한다
    return {"grade": grade, "base": base, "raised": raised, "signals": signals, "count": count,
            "needed": needed, "gate": gate, "bottleneck": bottleneck, "reasons": reasons}  # 중간값까지 모두 반환


def evaluate_rows(rows: list[dict], model: dict, policy: dict) -> list[dict]:
    """모든 구간의 등급을 계산한다. 결과 순서는 입력 순서와 같다."""
    groups = defaultdict(list)  # 장소·촬영·구역별로 묶을 그릇
    for index, row in enumerate(rows):  # 입력을 하나씩 보며
        groups[(row["site_id"], row.get("session_id"), row["zone_id"])].append((index, row))  # 같은 구역끼리 모은다
    results = [None] * len(rows)  # 입력과 같은 길이의 빈 결과
    for items in groups.values():  # 구역 하나씩 처리
        items.sort(key=lambda item: item[1]["window_end_s"])  # 시간순으로 정렬
        streak, previous = 0, None  # 연속 고밀도 구간 수, 직전 구간(시각, 등급)
        for index, row in items:  # 시간순으로 한 구간씩
            time_s = row["window_end_s"]  # 이 구간이 끝난 시각
            config = row.get("feature_config") or {}  # 피처 계산 설정
            result = {"site_id": row["site_id"], "zone_id": row["zone_id"],  # 어디의
                      "session_id": row.get("session_id"), "window_end_s": time_s,  # 언제 결과인지
                      "research_grade": None, "signals": [], "context": [], "rule_checks": {},  # v2와 같은 출력 칸
                      "reasons": [], "feature_quality": row["feature_quality"],  # 이유와 입력 품질
                      "metric_status": row.get("metric_status"), "status": model["status"],  # 실측 여부와 연구용 표시
                      "rule_version": RULE_VERSION, "policy_id": policy["policy_id"],  # 어떤 규칙·기준을 썼는지
                      "operational_valid": False}  # 실제 운영 판단에는 쓸 수 없음
            results[index] = result  # 원래 순서 자리에 넣는다
            if config != model["feature_config"]:  # 기준 분포와 피처 정의가 다르면
                result["reasons"] = ["feature_definition_mismatch"]  # 비교가 불가능하므로 등급을 내지 않는다
                streak, previous = 0, None  # 연속 기록도 끊는다
                continue  # 다음 구간으로
            if previous and time_s - previous[0] > 1.5 * config.get("stride_s", 5):  # 중간 구간이 비었으면
                streak, previous = 0, None  # 이어진 상황으로 보지 않는다
            dense = row["features"]["density_m2"] >= policy["signal_gate_density_m2"]  # 지금 2명/㎡ 이상인가
            streak = streak + 1 if dense else 0  # 이어지면 +1, 끊기면 0
            limits = model["limits_by_zone"].get(row["zone_id"], {})  # 이 구역의 평소 범위(없으면 빈 값)
            raw = raw_grade(row, limits, policy, streak)  # 방지 전 등급
            grade = max(raw["grade"], previous[1]) if previous else raw["grade"]  # 직전이 더 높았으면 한 구간 유지
            held = grade > raw["grade"]  # 유지 때문에 높아졌는가
            previous = (time_s, raw["grade"])  # 다음 구간을 위해 '방지 전' 등급을 기억
            missing = [name for name in ("mean_speed_mps", "speed_std_mps", "nearest_distance_p10_m",
                                         "direction_up_share", "density_change_m2_s")
                       if row["features"].get(name) is None]  # 비어 있는 신호 재료
            result["research_grade"] = grade  # 최종 등급
            result["raw_grade"] = raw["grade"]  # 방지 전 등급도 남긴다
            result["base_grade"] = raw["base"]  # 밀도만으로 정한 등급도 남긴다
            result["signals"] = [name for name, on in raw["signals"].items() if on]  # 켜진 신호 이름
            result["context"] = [name for name, on in (("bottleneck", raw["bottleneck"]),
                                                       ("slope_present", row["geometry"]["slope_deg"] > 0)) if on]  # 지형 정보
            result["reasons"] = (raw["reasons"]
                                 + (["raised_by_signals"] if raw["raised"] else [])  # 신호로 올라감
                                 + (["held_from_previous_window"] if held else [])  # 직전 등급 유지
                                 + (["no_zone_reference"] if not limits else [])  # 평소 범위가 없어 신호를 못 봄
                                 + (["missing:" + ",".join(missing)] if missing else [])  # 빠진 재료
                                 + (["area_not_measured"] if row.get("metric_status")
                                    != "calibrated_ground_mapping" else [])  # 면적이 가상값
                                 + (["tracking_quality_partial"] if row["feature_quality"] != "ok" else []))  # 추적 불완전
            density = row["features"]["density_m2"]  # 설명 문장에 쓸 밀도
            for level, cut in enumerate(policy["grade_density_m2"], start=1):  # 1·2·3등급 각각
                result["rule_checks"][f"grade_{level}"] = {  # 대시보드에 보여 줄 근거
                    "met": grade >= level,  # 이 등급 이상인가
                    "detail": f"밀도 {density:.2f}/{cut:g}명 · 신호 {raw['count']}/{raw['needed']}"
                              f"{' (+1)' if raw['raised'] else ''}{' · 직전 유지' if held else ''}"}  # 읽을 수 있는 설명
    return results  # 전체 결과 반환
