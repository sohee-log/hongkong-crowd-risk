import csv
import json
import tempfile
import unittest
from pathlib import Path

from crowd_risk.demo import make_demo
from crowd_risk.csrnet import project_density_cells
from crowd_risk.evaluation import evaluate_counts, evaluate_tracks
from crowd_risk.features import _duration, _local_max_density, _track_motion, read_jsonl, run_tracks
from crowd_risk.geometry import load_site
from crowd_risk.stage2 import (_choose_cutoff, _decide_grade, _grade_probabilities,
                               _project_cumulative, design_matrix, train)
from crowd_risk.risk_proxy import _evaluate, fit_reference


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "configs" / "virtual_alley.json"


class GeometryTests(unittest.TestCase):
    def test_virtual_mapping_and_half_open_zones(self):
        site = load_site(SITE)
        self.assertEqual(site.to_ground(200, 1200), (0, 0))
        self.assertEqual(site.zone_at(0, 4).zone_id, "B_NARROW")
        self.assertEqual(site.zone_at(0, 8).zone_id, "C_OUTLET")
        self.assertIsNone(site.zone_at(0, 12))
        self.assertAlmostEqual(sum(z.area_m2 for z in site.zones), 28.4)

    def test_mall_position_proxy_maps_to_synthetic_alley(self):
        site = load_site(ROOT / "configs" / "mall_virtual_alley.json")
        self.assertTrue(site.demo_only)
        x, y = site.to_ground(320, 240)
        self.assertEqual(x, 0)
        self.assertAlmostEqual(y, 12*.5/(1+.25*.5))
        self.assertEqual(site.zone_at(x, y).zone_id, "B_NARROW")
        self.assertAlmostEqual(site.to_ground(0, 400)[0], -1.5)
        self.assertAlmostEqual(site.to_ground(0, 240)[0], -0.8)
        self.assertAlmostEqual(site.to_ground(0, 50)[0], -1.25)
        self.assertGreater(site.to_ground(320, 60)[1]-site.to_ground(320, 120)[1],
                           site.to_ground(320, 360)[1]-site.to_ground(320, 420)[1])

    def test_real_template_cannot_extract_without_verification(self):
        site = load_site(ROOT / "configs" / "real_site_TEMPLATE.json")
        self.assertFalse(site.mapping_verified)
        self.assertFalse(site.geometry_verified)

    def test_local_density_searches_full_one_square_metre(self):
        zone = load_site(SITE).zones[1]
        self.assertEqual(_local_max_density([(-0.7, 5.1), (0.1, 5.5), (0.7, 7.2)], zone), 2)

    def test_density_projection_preserves_mass(self):
        density = [[0.0] * 4 for _ in range(12)]
        density[5][1] = 2.5
        density[9][2] = 1.5
        report = project_density_cells(density, 400, 1200, load_site(SITE))
        self.assertAlmostEqual(report["raw_total_count"], 4)
        self.assertAlmostEqual(report["zone_counts"]["B_NARROW"], 2.5)
        self.assertAlmostEqual(report["zone_counts"]["A_INLET"], 1.5)
        self.assertAlmostEqual(report["unassigned_count"], 0)


class FeatureTests(unittest.TestCase):
    def test_motion_excludes_zone_boundary_pair(self):
        zone = load_site(SITE).zones[1]
        frames = {0.0: {"a": {"x": 0, "y": 3.9, "zone_id": "A_INLET", "tracking_quality": "ok"}},
                  1.0: {"a": {"x": 0, "y": 4.1, "zone_id": "B_NARROW", "tracking_quality": "ok"}}}
        speeds, directions, invalid = _track_motion(frames, 0, 1, zone, 2)
        self.assertEqual((speeds, directions, invalid), ([], [], 0))

    def test_controlled_motion_all_nine_features(self):
        with tempfile.TemporaryDirectory() as temp:
            tracks = Path(temp) / "tracks.csv"
            with tracks.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["time_s", "track_id", "u_px", "v_px", "confidence"])
                for t in range(21):
                    writer.writerow([t, "a", 170, 1200-(4.5+0.1*t)*100, 0.99])
                    writer.writerow([t, "b", 230, 1200-(4.7+0.1*t)*100, 0.99])
            rows = run_tracks(tracks, SITE, Path(temp)/"out.jsonl", rho_high=2.0)
            b = [r for r in rows if r["zone_id"] == "B_NARROW" and r["window_end_s"] == 20][0]
            f = b["features"]
            self.assertEqual(b["feature_quality"], "ok")
            self.assertEqual(f["n_total"], 2)
            self.assertEqual(f["n_zone"], 2)
            self.assertAlmostEqual(f["density_m2"], 2/6.4)
            self.assertEqual(f["local_max_density_m2"], 2)
            self.assertAlmostEqual(f["density_change_m2_s"], 0)
            self.assertAlmostEqual(f["mean_speed_mps"], 0.1)
            self.assertEqual(f["high_density_duration_s"], 20)
            self.assertEqual(f["direction_up_share"], 1)
            self.assertAlmostEqual(f["nearest_distance_p10_m"], (0.6**2+0.2**2)**0.5)
            self.assertAlmostEqual(f["speed_std_mps"], 0)
            self.assertAlmostEqual(b["geometry"]["upstream_to_current_width_ratio"], 3/1.6)
            self.assertAlmostEqual(b["geometry"]["downstream_to_current_width_ratio"], 2.5/1.6)

    def test_duration_resets_after_gap_and_falling_density(self):
        self.assertEqual(_duration([(0, 4), (1, 4), (2, 4)], 3, 2), 2)
        self.assertEqual(_duration([(0, 4), (4, 4)], 3, 2), 0)
        self.assertEqual(_duration([(0, 4), (1, 2)], 3, 2), 0)
        self.assertIsNone(_duration([(0, 4)], None, 2))

    def test_demo_counts_and_missing_state(self):
        with tempfile.TemporaryDirectory() as temp:
            info = make_demo(SITE, temp)
            rows = read_jsonl(info["features"])
            self.assertEqual(len(rows), 57)
            self.assertTrue(all(r["demo_only"] for r in rows))
            self.assertTrue(any(r["feature_quality"] == "ok" for r in rows))
            self.assertTrue(any(r["feature_quality"] == "partial" for r in rows))
            grouped = {}
            for r in rows:
                grouped.setdefault(r["window_end_s"], []).append(r)
                f = r["features"]
                self.assertAlmostEqual(f["density_m2"], f["n_zone"] / r["geometry"]["usable_area_m2"])
                if f["direction_up_share"] is not None:
                    self.assertAlmostEqual(sum(f[f"direction_{d}_share"] for d in ("up", "down", "cross")), 1)
            for same_time in grouped.values():
                self.assertEqual(sum(r["features"]["n_zone"] for r in same_time),
                                 same_time[0]["features"]["n_total"])

    def test_count_evaluation_with_manual_truth(self):
        with tempfile.TemporaryDirectory() as temp:
            info = make_demo(SITE, temp)
            rows = read_jsonl(info["features"])
            truth = Path(temp) / "truth.csv"
            with truth.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["site_id", "session_id", "zone_id", "window_end_s", "n_zone"])
                for r in rows:
                    writer.writerow([r["site_id"], r["session_id"], r["zone_id"],
                                     r["window_end_s"], r["features"]["n_zone"]])
            report = evaluate_counts(info["features"], truth, Path(temp) / "evaluation.json")
            self.assertEqual(report["count_mae"], 0)
            self.assertEqual(report["matched_windows"], 57)

    def test_track_evaluation_on_identical_manual_annotations(self):
        with tempfile.TemporaryDirectory() as temp:
            info = make_demo(SITE, temp)
            report = evaluate_tracks(info["tracks"], info["tracks"], SITE,
                                     Path(temp)/"track_eval.json", rho_high=3.0)
            self.assertEqual(report["count_mae_per_frame"], 0)
            self.assertEqual(report["ground_position_mae_m"], 0)
            self.assertEqual(report["matched_id_switches"], 0)
            self.assertEqual(report["matched_speed_mae_mps"], 0)
            self.assertEqual(report["feature_errors"]["nearest_distance_p10_m"]["mae"], 0)


class Stage2Tests(unittest.TestCase):
    def test_reference_is_fitted_per_zone(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "features.jsonl"
            rows = []
            for t in range(30):
                for zone, base in (("A", 1.0), ("B", 10.0)):
                    values = {"n_total": 20, "density_m2": base + t/100,
                              "local_max_density_m2": 4, "density_change_m2_s": .01,
                              "mean_speed_mps": .2, "high_density_duration_s": 5,
                              "nearest_distance_p10_m": .3, "speed_std_mps": .1,
                              "direction_up_share": .5, "direction_down_share": .5,
                              "direction_cross_share": 0}
                    rows.append({"zone_id": zone, "window_end_s": t,
                                 "feature_config": {"rho_high_m2": 3}, "features": values})
            source.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            reference = fit_reference([source], Path(temp) / "reference.json", reference_end_s=29)
            self.assertLess(reference["limits_by_zone"]["A"]["density_m2"]["p80"],
                            reference["limits_by_zone"]["B"]["density_m2"]["p20"])
            self.assertEqual(reference["reference_windows_by_zone"], {"A": 30, "B": 30})

    def test_unlabelled_rule_requires_joint_signals_for_grade3(self):
        limits = {name: {"p20": 0.2, "p80": 0.8, "p95": 0.95}
                  for name in ("n_total", "density_m2", "local_max_density_m2",
                               "density_change_m2_s", "mean_speed_mps",
                               "high_density_duration_s", "nearest_distance_p10_m",
                               "speed_std_mps", "opposing_flow_share")}
        model = {"status": "unlabelled_relative_research_proxy", "feature_config": {"rho_high_m2": 3},
                 "limits_by_zone": {"B": limits}}
        row = {"site_id": "demo", "zone_id": "B", "window_end_s": 60,
               "session_id": "s", "feature_quality": "partial",
               "feature_config": {"rho_high_m2": 3},
               "geometry": {"upstream_to_current_width_ratio": 1.8, "slope_deg": 8},
               "features": {"n_total": 1, "density_m2": 1, "local_max_density_m2": 1,
                            "density_change_m2_s": 1, "mean_speed_mps": .1,
                            "high_density_duration_s": 1, "nearest_distance_p10_m": .1,
                            "speed_std_mps": 1, "direction_up_share": .5,
                            "direction_down_share": .5, "direction_cross_share": 0}}
        result = _evaluate(row, model)
        self.assertEqual(result["research_grade"], 3)
        self.assertNotIn("opposing_flow", result["signals"])
        self.assertIn("bottleneck", result["context"])
        self.assertNotIn("bottleneck", result["signals"])
        self.assertTrue(result["rule_checks"]["grade_3"]["met"])
        self.assertFalse(result["operational_valid"])
        row["features"]["high_density_duration_s"] = 0
        self.assertEqual(_evaluate(row, model)["research_grade"], 2)

    def test_probability_projection_is_ordered_and_sums_to_one(self):
        q = _project_cumulative([0.2, 0.9, 0.5])
        self.assertGreaterEqual(q[0], q[1])
        self.assertGreaterEqual(q[1], q[2])
        p = _grade_probabilities([0.2, 0.9, 0.5])
        self.assertAlmostEqual(sum(p), 1)
        self.assertTrue(all(v >= 0 for v in p))

    def test_decision_cutoffs_are_applied_to_ordered_probabilities(self):
        cutoff = _choose_cutoff([0.1, 0.2, 0.8, 0.9], [False, False, True, True], 2)
        self.assertGreater(cutoff, 0.2)
        self.assertLessEqual(cutoff, 0.8)
        self.assertEqual(_decide_grade([0.7, 0.65, 0.1], {"1": .5, "2": .6, "3": .5}), 2)

    def test_no_risk_training_on_demo(self):
        with tempfile.TemporaryDirectory() as temp:
            info = make_demo(SITE, temp)
            labels = Path(temp) / "labels.csv"
            with labels.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["site_id", "session_id", "date", "zone_id", "window_end_s",
                                 "grade", "review_status", "reviewer_count", "evidence_ref"])
                for r in read_jsonl(info["features"]):
                    writer.writerow([r["site_id"], r["session_id"], "2099-01-01",
                                     r["zone_id"], r["window_end_s"], 0,
                                     "consensus", 2, "TEST_ONLY"])
            with self.assertRaisesRegex(ValueError, "synthetic geometry"):
                train([info["features"]], labels, Path(temp) / "models")

    def test_60s_history_does_not_cross_session(self):
        with tempfile.TemporaryDirectory() as temp:
            info = make_demo(SITE, temp)
            source = read_jsonl(info["features"])
            first = next(r for r in source if r["zone_id"] == "B_NARROW" and r["feature_quality"] == "ok")
            other = json.loads(json.dumps(first))
            other["session_id"] = "OTHER_SESSION"
            other["features"]["density_m2"] = 100
            matrix = design_matrix([first, other])
            matching = [v for v in matrix if v["source"]["session_id"] == first["session_id"]][0]
            self.assertEqual(matching["vector"]["history_mean_density_m2"],
                             first["features"]["density_m2"])


if __name__ == "__main__":
    unittest.main()
