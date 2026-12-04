"""Formula, interval, leakage, and evaluation tests."""

from datetime import datetime, timezone
import json
import math
import tempfile
import unittest

import pandas as pd

from analytics.congestion import CongestionAnalyzer, CongestionScoreConfig
from analytics.prediction import CongestionPredictor
from evaluation.metrics import (
    average_turnaround_time,
    berth_occupancy_ratio,
    crawl_success_rate,
    evaluate_all,
    load_verified_labels,
    regex_extraction_precision,
    vectorization_speedup,
    wait_time_rmse,
)


class CongestionAnalyticsTests(unittest.TestCase):
    def test_empty_dataset_returns_empty_or_unavailable_results(self) -> None:
        analyzer = CongestionAnalyzer([])
        self.assertTrue(analyzer.calculate_arrival_delay().empty)
        self.assertIsNone(analyzer.calculate_average_turnaround_time())
        self.assertTrue(analyzer.rolling_time_series().empty)
        self.assertIsNone(analyzer.calculate_congestion())

    def test_arrival_delay_and_average_turnaround_formulas(self) -> None:
        data = [
            {
                "scheduled_arrival": "2026-12-01 08:00",
                "actual_arrival": "2026-12-01 10:00",
                "scheduled_departure": "2026-12-01 16:00",
                "actual_departure": "2026-12-01 20:00",
            },
            {
                "scheduled_arrival": "2026-12-01 09:00",
                "actual_arrival": "2026-12-01 09:30",
                "scheduled_departure": "2026-12-01 15:00",
                "actual_departure": "2026-12-01 16:00",
            },
        ]
        analyzer = CongestionAnalyzer(data)
        self.assertEqual(analyzer.calculate_arrival_delay().tolist(), [2.0, 0.5])
        self.assertEqual(analyzer.calculate_turnaround().tolist(), [10.0, 6.5])
        self.assertEqual(analyzer.calculate_average_turnaround_time(), 8.25)

    def test_bor_merges_overlapping_intervals_per_berth_and_clips_window(self) -> None:
        data = [
            {
                "port": "JNPT", "berth": "B1",
                "actual_arrival": "2026-12-01 00:00",
                "actual_berth_start": "2026-12-01 00:00",
                "actual_departure": "2026-12-01 04:00",
            },
            {
                "port": "JNPT", "berth": "B1",
                "actual_arrival": "2026-12-01 02:00",
                "actual_berth_start": "2026-12-01 02:00",
                "actual_departure": "2026-12-01 06:00",
            },
            {
                "port": "JNPT", "berth": "B2",
                "actual_arrival": "2026-11-30 23:00",
                "actual_berth_start": "2026-11-30 23:00",
                "actual_departure": "2026-12-01 05:00",
            },
        ]
        analyzer = CongestionAnalyzer(
            data,
            berth_capacities={"JNPT": 2},
            reporting_window=("2026-12-01 00:00", "2026-12-01 10:00"),
        )
        result = analyzer.calculate_berth_occupancy()
        port = result["by_port"]["JNPT"]
        self.assertEqual(port["occupied_berth_hours"], 11.0)
        self.assertEqual(port["available_berth_hours"], 20.0)
        self.assertAlmostEqual(port["ratio_percent"], 55.0)
        self.assertAlmostEqual(result["overall"], 55.0)

    def test_multiple_ports_have_manual_per_port_and_overall_bor(self) -> None:
        records = [
            {
                "port": "A", "berth": "A1",
                "actual_arrival": "2026-01-01T00:00:00Z",
                "actual_berth_start": "2026-01-01T00:00:00Z",
                "actual_departure": "2026-01-01T04:00:00Z",
            },
            {
                "port": "B", "berth": "B1",
                "actual_arrival": "2026-01-01T00:00:00Z",
                "actual_berth_start": "2026-01-01T00:00:00Z",
                "actual_departure": "2026-01-01T02:00:00Z",
            },
        ]
        analyzer = CongestionAnalyzer(
            records,
            berth_capacities={"A": 2, "B": 1},
            reporting_window=("2026-01-01", "2026-01-01T08:00:00Z"),
        )
        result = analyzer.calculate_berth_occupancy()
        self.assertEqual(result["by_port"]["A"]["ratio_percent"], 25.0)
        self.assertEqual(result["by_port"]["B"]["ratio_percent"], 25.0)
        self.assertEqual(result["overall"], 25.0)

    def test_same_berth_name_at_two_terminals_is_two_occupied_berths(self) -> None:
        records = [
            {"port": "P", "terminal_name": terminal, "berth": "B1",
             "actual_berth_start": "2026-12-01T00:00:00Z",
             "actual_berth_end": "2026-12-01T04:00:00Z"}
            for terminal in ("North", "South")
        ]
        result = CongestionAnalyzer(
            records, berth_capacities={"P": 2},
            reporting_window=("2026-12-01T00:00:00Z", "2026-12-01T04:00:00Z"),
        ).calculate_berth_occupancy()
        self.assertEqual(result["overall"], 100.0)
        self.assertEqual(result["by_port"]["P"]["berths_observed"], 2)
        self.assertEqual(result["by_port"]["P"]["occupied_berth_hours"], 8.0)

    def test_invalid_timestamps_and_negative_durations_are_not_dropped_silently(self) -> None:
        analyzer = CongestionAnalyzer([{
            "scheduled_arrival": "not-a-date",
            "actual_arrival": "2026-01-01T00:00:00Z",
            "actual_departure": "2025-12-31T23:00:00Z",
        }])
        self.assertTrue(math.isnan(analyzer.calculate_arrival_delay().iloc[0]))
        self.assertIsNone(analyzer.calculate_average_turnaround_time())

    def test_bor_is_unavailable_without_capacity_or_explicit_window(self) -> None:
        analyzer = CongestionAnalyzer([{"port": "JNPT", "berth": "B1"}])
        self.assertIsNone(analyzer.calculate_berth_occupancy()["overall"])
        analyzer = CongestionAnalyzer(
            [{"port": "JNPT", "berth": "B1"}],
            berth_capacities={"JNPT": 2},
        )
        self.assertIn(
            "explicit reporting window",
            analyzer.calculate_berth_occupancy()["reason"],
        )

    def test_bor_does_not_treat_port_arrival_as_berth_occupancy(self) -> None:
        analyzer = CongestionAnalyzer(
            [{
                "port": "JNPT", "berth": "B1",
                "actual_arrival": "2026-01-01T00:00:00Z",
                "actual_departure": "2026-01-01T04:00:00Z",
            }],
            berth_capacities={"JNPT": 1},
            reporting_window=("2026-01-01T00:00:00Z", "2026-01-01T08:00:00Z"),
        )
        result = analyzer.calculate_berth_occupancy()
        self.assertIsNone(result["overall"])
        self.assertIn(
            "actual start", result["by_port"]["JNPT"]["reason"]
        )

    def test_congestion_score_uses_wait_bor_and_arrival_intensity(self) -> None:
        records = [
            {
                "port": "P",
                "berth": "B1",
                "actual_arrival": "2026-12-01 00:00",
                "actual_berth_start": "2026-12-01 00:00",
                "actual_departure": "2026-12-01 06:00",
                "waiting_time_hours": 6.0,
            },
            {
                "port": "P",
                "berth": "B2",
                "actual_arrival": "2026-12-01 06:00",
                "actual_berth_start": "2026-12-01 06:00",
                "actual_departure": "2026-12-01 12:00",
                "waiting_time_hours": 6.0,
            },
        ]
        window = ("2026-12-01 00:00", "2026-12-02 00:00")
        config = CongestionScoreConfig(
            weights={
                "waiting_time": 0.4,
                "berth_occupancy": 0.4,
                "arrival_intensity": 0.2,
            },
            max_waiting_hours=12,
            max_arrivals_per_day=4,
        )
        analyzer = CongestionAnalyzer(
            records,
            berth_capacities={"P": 2},
            reporting_window=window,
            score_config=config,
        )
        score = analyzer.calculate_congestion()
        # Wait=50, BOR=25, intensity=50, weighted score=40.
        self.assertEqual(score, 40.0)
        self.assertEqual(analyzer.congestion_assessment["severity"], "MODERATE")

    def test_score_is_unavailable_when_wait_data_is_missing(self) -> None:
        analyzer = CongestionAnalyzer(
            [{
                "port": "P", "berth": "B1",
                "actual_arrival": "2026-12-01 00:00",
                "actual_departure": "2026-12-01 01:00",
            }],
            berth_capacities={"P": 1},
            reporting_window=("2026-12-01", "2026-12-02"),
        )
        self.assertIsNone(analyzer.calculate_congestion())
        self.assertIn("waiting_time", analyzer.congestion_assessment["reason"])

    def test_waiting_time_uses_berth_start_not_arrival_delay(self) -> None:
        analyzer = CongestionAnalyzer([{
            "scheduled_arrival": "2026-12-01 08:00",
            "actual_arrival": "2026-12-01 12:00",
            "berth_start": "2026-12-01 15:00",
            "waiting_time_hours": None,
        }])
        # The vessel arrived four hours late but waited three hours for a berth.
        self.assertEqual(analyzer.calculate_waiting_time().iloc[0], 3.0)

    def test_rolling_time_series_is_sorted_and_grouped(self) -> None:
        analyzer = CongestionAnalyzer([
            {
                "port": "P", "scheduled_arrival": "2026-12-01 00:00",
                "actual_arrival": "2026-12-01 02:00",
            },
            {
                "port": "P", "scheduled_arrival": "2026-12-02 00:00",
                "actual_arrival": "2026-12-02 04:00",
            },
        ])
        rolling = analyzer.rolling_time_series(window="2D")
        self.assertEqual(rolling["rolling_mean"].tolist(), [2.0, 3.0])
        self.assertTrue(rolling["actual_arrival"].is_monotonic_increasing)


class PredictionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.records = [
            {
                "port": "P", "scheduled_arrival": "2026-12-01 00:00",
                "actual_departure": "2026-12-01 06:00", "waiting_time_hours": 2.0,
            },
            {
                "port": "P", "scheduled_arrival": "2026-12-02 00:00",
                "actual_departure": "2026-12-03 01:00", "waiting_time_hours": 8.0,
            },
            {
                "port": "P", "scheduled_arrival": "2026-12-04 00:00",
                "actual_departure": "2026-12-05 01:00", "waiting_time_hours": 100.0,
            },
        ]
        self.predictor = CongestionPredictor(self.records)

    def test_rolling_prediction_excludes_current_and_future_labels(self) -> None:
        result = self.predictor.predict_waiting_time(
            "2026-12-03 01:00", port="P", lookback=None
        )
        # The second label becomes available exactly at as-of, so strict < excludes it.
        self.assertEqual(result["predicted_wait_hours"], 2.0)
        self.assertEqual(result["training_observations"], 1)

    def test_historical_average_delay_is_marked_descriptive_not_forecast(self) -> None:
        result = self.predictor.historical_average_arrival_delay_baseline()
        self.assertFalse(result["is_forecast"])
        self.assertEqual(result["method"], "historical_average_arrival_delay")

    def test_chronological_evaluation_uses_only_training_rows(self) -> None:
        records = self.records + [
            {
                "port": "P", "scheduled_arrival": "2026-12-06 00:00",
                "actual_departure": "2026-12-07 01:00", "waiting_time_hours": 12.0,
            }
        ]
        result = CongestionPredictor(records).evaluate_chronological(
            test_fraction=0.5, lookback=None
        )
        self.assertEqual(result["train_rows"], 2)
        self.assertEqual(result["test_rows"], 2)
        first_prediction = result["predictions"].iloc[0]
        self.assertEqual(first_prediction["training_observations"], 2)
        self.assertTrue(
            pd.Timestamp(result["split_timestamp"])
            > pd.Timestamp("2026-12-02", tz="UTC")
        )


class EvaluationMetricTests(unittest.TestCase):
    def test_crawl_success_rate(self) -> None:
        self.assertEqual(crawl_success_rate(8, 10).value, 80.0)
        self.assertFalse(crawl_success_rate(None, None).available)

    def test_regex_precision_requires_manually_verified_labels(self) -> None:
        extracted = {
            "imo": "IMO 9876543",
            "mmsi": "123456789",
            "draft": 12.5,
            "eta": datetime(2026, 12, 1, 8, tzinfo=timezone.utc),
        }
        truth = {
            "imo": "9876543",
            "mmsi": "123456789",
            "draft": "12.5 m",
            "eta": "2026-12-01T08:00:00Z",
        }
        self.assertFalse(regex_extraction_precision(extracted, truth).available)
        result = regex_extraction_precision(
            extracted, truth, ground_truth_verified=True
        )
        self.assertEqual(result.value, 100.0)
        false_positive = regex_extraction_precision(
            {"eta": "2026-12-01 08:00"},
            {"eta": None},
            ground_truth_verified=True,
        )
        self.assertEqual(false_positive.value, 0.0)

    def test_row_precision_uses_all_raw_rows_and_json_verified_labels(self) -> None:
        extracted = [
            {"imo": "IMO 9876543", "eta": "2026-12-01T08:00:00Z"},
            {"imo": "IMO 9876543", "eta": None},
        ]
        verified = [
            {"imo": "9876543", "eta": "2026-12-01T08:00:00+00:00"},
            {"imo": "9876543", "eta": "2026-12-01T09:00:00Z"},
        ]
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as file:
            json.dump(verified, file)
            file.flush()
            labels = load_verified_labels(file.name)
        result = regex_extraction_precision(
            extracted, labels, ground_truth_verified=True
        )
        self.assertEqual(result.value, 50.0)
        self.assertEqual(result.details["total_raw_rows"], 2)

    def test_turnaround_metric_and_bor_metric(self) -> None:
        records = [
            {
                "port": "P", "berth": "B1",
                "actual_arrival": "2026-12-01 00:00",
                "actual_berth_start": "2026-12-01 00:00",
                "actual_departure": "2026-12-01 04:00",
            }
        ]
        self.assertEqual(average_turnaround_time(records).value, 4.0)
        bor = berth_occupancy_ratio(
            records,
            ("2026-12-01 00:00", "2026-12-01 08:00"),
            {"P": 2},
        )
        self.assertEqual(bor.value, 25.0)
        self.assertFalse(berth_occupancy_ratio(records, None, {"P": 2}).available)

    def test_wait_rmse_and_median_vectorization_benchmark(self) -> None:
        self.assertAlmostEqual(
            wait_time_rmse([1.0, 2.0], [2.0, 4.0]).value,
            math.sqrt(2.5),
        )
        self.assertFalse(wait_time_rmse(None, None).available)
        benchmark = vectorization_speedup(size=1_000, repeats=3)
        self.assertTrue(benchmark.available)
        self.assertGreater(benchmark.value, 0)
        self.assertEqual(benchmark.details["repeats"], 3)
        self.assertGreater(benchmark.details["loop_median_seconds"], 0)
        self.assertGreater(benchmark.details["numpy_median_seconds"], 0)

    def test_evaluate_all_reports_missing_data_as_unavailable(self) -> None:
        results = evaluate_all(benchmark_size=100, benchmark_repeats=3)
        self.assertEqual(len(results), 6)
        self.assertFalse(results["crawl_success_rate"].available)
        self.assertFalse(results["regex_extraction_precision"].available)
        self.assertFalse(results["average_turnaround_time"].available)
        self.assertFalse(results["berth_occupancy_ratio"].available)
        self.assertFalse(results["wait_time_rmse"].available)
        self.assertTrue(results["vectorization_speedup"].available)


if __name__ == "__main__":
    unittest.main()
