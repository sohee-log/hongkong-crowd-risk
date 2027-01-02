"""v3 등급 로직 테스트: 답을 미리 아는 상황을 넣고 기대한 등급이 나오는지 확인한다."""
import unittest  # 파이썬 기본 테스트 도구

from crowd_risk.risk_grade import density_grade, evaluate_rows, load_policy  # 검사할 함수
from crowd_risk.risk_proxy import FIELDS, _evaluate  # 비교용 기존 로직

CONFIG = {"rho_high_m2": 3, "window_s": 10, "stride_s": 5, "max_gap_s": 2}  # 피처 설정
LIMITS = {name: {"p20": 0.2, "p80": 50, "p95": 60} for name in FIELDS}  # 평소 범위(신호가 안 켜지는 값)
LIMITS["opposing_flow_share"] = {"p20": 0, "p80": 0.1, "p95": 0.15}  # 평소 역방향 비율
MODEL = {"status": "unlabelled_relative_research_proxy", "feature_config": CONFIG,
         "limits_by_zone": {"Z": LIMITS}}  # 가짜 기준 분포


def window(t, density, width_ratio=1.0, measured=False, **changes):
    """한 구간의 입력을 만든다. changes로 원하는 값만 바꾼다."""
    features = {"n_total": 10, "density_m2": density, "local_max_density_m2": density,
                "density_change_m2_s": 0, "mean_speed_mps": 1.0, "high_density_duration_s": 0,
                "nearest_distance_p10_m": 1.0, "speed_std_mps": 0.1, "direction_up_share": 1.0,
                "direction_down_share": 0.0, "direction_cross_share": 0.0}  # 평온한 기본값
    features.update(changes)  # 바꿀 값 덮어쓰기
    return {"site_id": "s", "session_id": "a", "zone_id": "Z", "window_end_s": t, "feature_quality": "ok",
            "metric_status": "calibrated_ground_mapping" if measured else "synthetic_assumed_not_measured",
            "feature_config": CONFIG, "features": features,
            "geometry": {"upstream_to_current_width_ratio": width_ratio, "slope_deg": 8}}  # 입력 한 줄


def grades(rows):
    """최종 등급만 뽑는다."""
    return [r["research_grade"] for r in evaluate_rows(rows, MODEL, load_policy())]  # 등급 목록


BAD = {"mean_speed_mps": 0.1, "nearest_distance_p10_m": 0.1}  # 신호 2개(정체, 좁은 간격)


class GradeV3Tests(unittest.TestCase):
    def test_density_boundaries_are_inclusive(self):  # 경계값은 위 등급에 포함
        self.assertEqual([density_grade(d, [3, 4, 5]) for d in (2.99, 3, 4, 5, 9)], [0, 1, 2, 3, 3])

    def test_danger_without_bottleneck_reaches_grade3(self):  # 병목이 아니어도 6명/㎡면 3등급
        row = window(10, 6.0)
        self.assertEqual(grades([row]), [3])
        self.assertEqual(_evaluate(row, MODEL)["research_grade"], 0)  # v2는 0등급이었다

    def test_missing_motion_still_gets_density_grade(self):  # 추적이 실패해도 등급이 나온다
        row = window(10, 6.0, mean_speed_mps=None, speed_std_mps=None, direction_up_share=None,
                     direction_down_share=None, direction_cross_share=None)
        result = evaluate_rows([row], MODEL, load_policy())[0]
        self.assertEqual(result["research_grade"], 3)
        self.assertTrue(any(r.startswith("missing:") for r in result["reasons"]))  # 빠진 사실은 남긴다
        self.assertIsNone(_evaluate(row, MODEL)["research_grade"])  # v2는 미산출이었다

    def test_signals_raise_one_level_only_when_crowded(self):  # 신호는 붐빌 때만, 한 단계만
        self.assertEqual(grades([window(10, 1.9, 1.8, **BAD)]), [0])  # 2명/㎡ 미만: 무시
        self.assertEqual(grades([window(10, 2.0, 1.8, **BAD)]), [1])  # 병목 + 신호 2개: +1
        self.assertEqual(grades([window(10, 2.0, 1.0, **BAD)]), [0])  # 병목이 아니면 신호 3개 필요
        self.assertEqual(grades([window(10, 4.0, 1.8, **BAD)]), [3])  # 2등급 → 3등급

    def test_opposing_flow_counts_as_signal(self):  # 역방향 흐름이 세 번째 신호가 된다
        row = window(10, 2.0, 1.0, **BAD, direction_up_share=0.6, direction_down_share=0.4)
        self.assertEqual(grades([row]), [1])

    def test_rises_immediately_and_falls_after_two_windows(self):  # 올릴 때 즉시, 내릴 때 2구간
        self.assertEqual(grades([window(t, d) for t, d in
                                 ((10, 1), (15, 4.5), (20, 1), (25, 1))]), [0, 2, 2, 0])

    def test_hold_does_not_cross_a_time_gap(self):  # 중간 구간이 비면 이어 붙이지 않는다
        self.assertEqual(grades([window(10, 4.5), window(40, 1)]), [2, 0])

    def test_sustained_density_needs_three_windows(self):  # 2명/㎡ 이상 3구간 연속이면 지속 신호
        rows = evaluate_rows([window(t, 2.5) for t in (10, 15, 20)], MODEL, load_policy())
        self.assertEqual(["high_density_persists" in r["signals"] for r in rows], [False, False, True])

    def test_local_floor_only_on_measured_ground(self):  # 국부 5명은 실측 좌표일 때만 최소 2등급
        self.assertEqual(grades([window(10, 1.5, measured=True, local_max_density_m2=5)]), [2])
        self.assertEqual(grades([window(10, 1.5, measured=False, local_max_density_m2=5)]), [0])

    def test_output_order_and_mismatch(self):  # 입력 순서를 지키고, 정의가 다르면 미산출
        other = window(5, 6.0)
        other["feature_config"] = {**CONFIG, "window_s": 20}
        self.assertEqual(grades([window(20, 5), window(10, 1), other]), [3, 0, None])


if __name__ == "__main__":
    unittest.main()
