"""Dashboard data and Streamlit integration checks."""

import unittest
import json
import os
import tempfile
from io import BytesIO
from unittest.mock import patch

import pandas as pd
from pathlib import Path

from streamlit.testing.v1 import AppTest

from dashboard.data_service import (
    generate_synthetic_data,
    filter_records_by_port,
    load_included_data,
    prepare_dataframe,
    reporting_window,
)
from dashboard.presentation import activity_charts, distinct_vessels, live_records, vessel_table
from evaluation.metrics import MetricResult
from storage.file_manager import SnapshotFileManager
from live_engine.config import load_config
from live_engine.live_collector import LiveCollector

from dashboard.live_metrics import (
    source_availability_message,
    summarize_live_observations,
)


class DashboardDataTests(unittest.TestCase):
    def test_live_observation_indicators_and_strict_overdue_cutoff(self) -> None:
        now = "2026-12-04T12:00:00Z"
        records = [
            {"terminal_name": "NSFT", "berth": "CB01", "imo": None,
             "mmsi": "123456789", "draft": "8 m",
             "scheduled_arrival": "2026-12-04T08:00:00Z", "actual_arrival": None,
             "actual_berth_start": "2026-12-04T09:00:00Z",
             "expected_completion": "2026-12-04T10:00:00Z"},
            {"terminal_name": "NSFT", "berth": "CB02", "imo": "IMO 9876543",
             "mmsi": None, "draft": None, "scheduled_arrival": None,
             "actual_arrival": "2026-12-04T10:00:00Z",
             "actual_berth_start": now, "expected_completion": now},
            {"terminal_name": "NSICT", "berth": "CB01", "imo": None,
             "mmsi": None, "draft": "9 m", "scheduled_arrival": None,
             "actual_arrival": None, "actual_berth_start": None,
             "expected_completion": "2026-12-04T13:00:00Z"},
            {"terminal_name": None, "berth": None, "imo": "", "mmsi": None,
             "draft": None, "scheduled_arrival": "bad-time", "actual_arrival": None,
             "actual_berth_start": "bad-time", "expected_completion": None},
        ]
        result = summarize_live_observations(records, now=now)
        self.assertEqual(result["total_observations"], 4)
        self.assertEqual(result["by_terminal"], {"NSFT": 2, "NSICT": 1})
        self.assertEqual(result["by_berth"], {"CB01": 2, "CB02": 1})
        self.assertEqual(result["actual_berth_start_count"], 2)
        self.assertEqual(result["expected_completion_count"], 3)
        self.assertEqual(result["past_expected_completion_count"], 1)
        self.assertEqual(result["field_completeness"]["imo"]["available"], 1)
        self.assertEqual(result["field_completeness"]["actual_arrival"]["available"], 1)
        self.assertEqual(int(result["actual_berth_start_timeline"].sum()), 2)
        self.assertEqual(int(result["expected_completion_timeline"].sum()), 3)

    def test_live_unavailability_messages_distinguish_source_states(self) -> None:
        self.assertEqual(source_availability_message(
            configured=False, status="idle", observation_count=0,
        ), "Not configured")
        self.assertEqual(source_availability_message(
            configured=True, status="error", observation_count=0,
        ), "Source unavailable")
        self.assertEqual(source_availability_message(
            configured=True, status="success", observation_count=3, field_count=0,
        ), "Not provided by source")
        self.assertIsNone(source_availability_message(
            configured=True, status="success", observation_count=3, field_count=2,
        ))

    def test_empty_live_summary_is_unavailable_not_zero_completeness(self) -> None:
        result = summarize_live_observations([])
        self.assertEqual(result["total_observations"], 0)
        self.assertIsNone(result["field_completeness"]["imo"]["percentage"])
        self.assertTrue(result["actual_berth_start_timeline"].empty)
        self.assertTrue(result["expected_completion_timeline"].empty)

    def test_included_data_loads_and_prepares_analytics(self) -> None:
        records = load_included_data()
        frame = prepare_dataframe(records)
        self.assertEqual(len(records), 5)
        self.assertIn("arrival_delay_hours", frame)
        self.assertIn("turnaround_time_hours", frame)
        self.assertEqual(set(frame["port"]), {"Chennai", "JNPT"})
        self.assertIsNotNone(reporting_window(records))

    def test_selected_port_filter_keeps_only_that_ports_rows(self) -> None:
        records = load_included_data()
        self.assertEqual({row["port"] for row in filter_records_by_port(records, "JNPT")}, {"JNPT"})
        self.assertEqual(len(filter_records_by_port(records, None)), len(records))

    def test_synthetic_data_contains_prediction_and_berth_fields(self) -> None:
        records = generate_synthetic_data(count=12, seed=7)
        self.assertEqual(len(records), 12)
        self.assertTrue(all(row["waiting_time_hours"] >= 0 for row in records))
        self.assertTrue(all(row["actual_berth_start"] for row in records))
        self.assertTrue(all(isinstance(row["draft"], str) for row in records))
        self.assertEqual(set(row["port"] for row in records), {"JNPT", "Chennai"})

    def test_streamlit_app_runs_with_included_dataset(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        self.assertIn(
            "Maritime Port Congestion Predictor",
            [element.value for element in app.title],
        )
        self.assertEqual([tab.label for tab in app.tabs], [
            "Overview", "Vessels", "Analytics", "Evaluation", "Admin",
        ])
        self.assertEqual(len(app.sidebar.selectbox), 2)
        self.assertTrue({"Evaluation Tools", "Analysis settings", "Collection & Scheduler",
                         "Source registry and diagnostics", "Storage & Recovery", "Data Tools"}.issubset(
                             {element.label for element in app.expander}))
        self.assertTrue(all(not element.proto.expanded for element in app.expander))



class DashboardPresentationTests(unittest.TestCase):
    def test_hides_empty_fields_but_preserves_partial_values_and_storage(self):
        frame = pd.DataFrame({
            "vessel_name": ["Alpha", "Beta", "Gamma"], "port": ["JNPT"] * 3,
            "imo": [None, "", " N/A "], "mmsi": [None, "123456789", None],
            "draft": [None, "—", "unknown"],
            "actual_arrival": [None, "bad time", "2026-12-01T10:00:00+05:30"],
            "actual_departure": [None, "bad time", None],
            "source_url": ["https://example.invalid"] * 3,
        })
        original = frame.copy(deep=True)
        table = vessel_table(frame)
        self.assertEqual(list(table.columns), ["Vessel name", "Port", "MMSI", "Actual arrival"])
        self.assertTrue(pd.isna(table.iloc[0]["MMSI"]))
        self.assertEqual(table.iloc[2]["Actual arrival"], "01 Dec 2026, 04:30")
        pd.testing.assert_frame_equal(frame, original)

    def test_distinct_vessels_require_complete_consistent_identifiers(self):
        self.assertIsNone(distinct_vessels(pd.DataFrame({"vessel_name": ["A", "A"]})))
        self.assertIsNone(distinct_vessels(pd.DataFrame({"imo": ["1234567", None]})))
        self.assertIsNone(distinct_vessels(pd.DataFrame({"mmsi": ["bad", "123456789"]})))
        self.assertEqual(distinct_vessels(pd.DataFrame({"imo": ["IMO 1234567", "1234567", "7654321"]})), 2)

    def test_charts_require_multiple_categories_or_days(self):
        self.assertEqual(activity_charts(pd.DataFrame()), [])
        single = pd.DataFrame({"terminal_name": ["A", "A"], "actual_berth_start": ["2026-12-01"] * 2})
        self.assertEqual(len(activity_charts(single)), 1)
        self.assertEqual(activity_charts(single)[0][0], "Vessel observations by terminal")
        single.loc[1, "terminal_name"] = "B"
        single.loc[1, "actual_berth_start"] = "2026-12-02"
        charts = activity_charts(single)
        self.assertEqual(len(charts), 2)
        self.assertEqual(int(charts[1][1]["Recorded starts"].sum()), 2)

    def test_live_records_exclude_unknown_demo_ais_and_dashboard_copies(self):
        snapshots = [{"source": source, "records": [{"vessel_name": str(source)}]}
                     for source in ("legacy", None, {"kind": "sample"}, {"kind": "ais"},
                                    {"kind": "dashboard_export", "dataset": "Live"}, {"kind": "live"})]
        self.assertEqual(len(live_records(snapshots)), 1)
        self.assertEqual(live_records(snapshots)[0]["vessel_name"], "{'kind': 'live'}")


class DashboardIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.previous_manager = SnapshotFileManager._instance
        SnapshotFileManager._instance = None
        self.environment = patch.dict(os.environ, {
            "MARITIME_STORAGE_DIR": self.temporary.name,
            "MARITIME_LOG_DIR": str(Path(self.temporary.name) / "logs"),
        })
        self.environment.start()
        self.manager = SnapshotFileManager(self.temporary.name)
        self.app_path = str(Path(__file__).resolve().parents[1] / "app.py")

    def tearDown(self):
        self.environment.stop()
        SnapshotFileManager._instance = self.previous_manager
        self.temporary.cleanup()

    def app(self):
        app = AppTest.from_file(self.app_path, default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        return app

    def add_live(self):
        rows = [
            {"vessel_name": "Live Alpha", "port": "JNPT", "terminal_name": "North", "berth": "N1",
             "imo": None, "actual_berth_start": "2026-12-01T08:00:00Z",
             "expected_completion": "2026-12-02T09:00:00Z", "actual_departure": None},
            {"vessel_name": "Live Beta", "port": "Chennai", "terminal_name": None, "berth": None,
             "imo": "1234567", "actual_berth_start": "2026-12-02T08:00:00Z",
             "expected_completion": None, "actual_departure": None},
        ]
        self.manager.save_snapshot(rows, source={"kind": "live"})
        return rows

    @staticmethod
    def button(app, label):
        return next(item for item in app.button if item.label == label)

    @staticmethod
    def checkbox(app, label):
        return next(item for item in app.checkbox if item.label == label)

    @staticmethod
    def evaluation(app):
        return next(item.value for item in app.dataframe if "Metric" in item.value.columns)

    def test_empty_live_startup_keeps_all_advanced_controls_accessible(self):
        app = self.app()
        status = " ".join(item.value for item in app.caption)
        self.assertIn("JNPT: Configured", status)
        self.assertIn("Chennai: Disabled", status)
        self.assertIn("Paradip: Configured", status)
        self.assertEqual(app.selectbox(key="dataset").value, "Sample")
        app.selectbox(key="dataset").select("Live").run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("No live observations" in item.value for item in app.info))
        self.assertEqual([(item.label, item.value) for item in app.metric if item.label == "Stored vessel observations"],
                         [("Stored vessel observations", "0")])
        self.assertEqual({item.label for item in app.metric}, {
            "Stored vessel observations", "Complete vessel calls",
            "Average Turnaround Time", "Waiting-Time Prediction RMSE",
        })
        self.assertEqual(len(self.evaluation(app)), 6)
        self.assertTrue(self.button(app, "Save historical snapshot").disabled)
        self.assertIsNotNone(app.button(key="start_live_scheduler"))
        self.assertEqual(len(app.get("arrow_vega_lite_chart")), 0)

    def test_live_default_and_dataset_switching_are_separate(self):
        self.add_live()
        app = self.app()
        self.assertEqual(app.selectbox(key="dataset").value, "Live")
        self.assertEqual(set(app.dataframe[0].value["Vessel name"]), {"Live Alpha", "Live Beta"})
        self.assertNotIn("Actual departure", app.dataframe[0].value)
        self.assertEqual(app.dataframe[0].value.iloc[1]["Terminal"], "—")
        self.assertEqual(next(item.value for item in app.metric if item.label == "Complete vessel calls"), "Unavailable")
        for dataset, expected_count in (("Sample", 5), ("Synthetic", 40), ("Live", 2)):
            app.selectbox(key="dataset").select(dataset).run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.dataframe[0].value), expected_count)
            self.assertLessEqual(len(app.get("arrow_vega_lite_chart")), 2)
            warnings = " ".join(item.value for item in app.warning)
            self.assertEqual("DEMONSTRATION DATA" in warnings, dataset != "Live")
            if dataset != "Live":
                self.assertFalse(app.dataframe[0].value["Vessel name"].str.startswith("Live ").any())
        # Only main-page KPI cards: collection state in advanced panels may be unavailable.
        self.assertFalse(any(item.value == "Unavailable" for item in app.metric
                             if item.label in {"Stored vessel observations", "Recorded berth starts", "Expected completions"}))

    def test_port_selection_includes_paradip_and_does_not_fall_back_to_demo(self):
        self.add_live()
        app = self.app()
        for port in ("JNPT", "Chennai"):
            app.selectbox(key="dashboard_selected_port").select(port).run()
            self.assertEqual(set(app.dataframe[0].value["Port"]), {port})
        app.selectbox(key="dashboard_selected_port").select("Paradip").run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.selectbox(key="dataset").value, "Live")
        self.assertTrue(any("No live observations" in item.value for item in app.info))

    def test_paradip_official_excerpt_snapshot_renders_live_fields_and_metrics(self):
        from scrapers.paradip_scraper import ParadipScraper

        fixtures = Path(__file__).parent / "fixtures"
        rows = [row for date in ("28-11-26", "01-12-26", "03-12-26")
                for row in ParadipScraper().parse_report_pdf(
                    (fixtures / f"paradip-{date}.txt").read_text(),
                    f"https://www.paradipport.gov.in/uploads/2026/{'11' if date.startswith('28') else '12'}/dtr{date[:2]}{date[3:5]}.pdf")]
        self.manager.save_snapshot(rows, source={"kind": "live", "port": "Paradip"})
        app = self.app()
        app.selectbox(key="dashboard_selected_port").select("Paradip").run()
        self.assertEqual(len(app.exception), 0)
        table = app.dataframe[0].value
        self.assertEqual(len(table), 3)
        self.assertEqual(set(table["Port"]), {"Paradip"})
        for field in ("Actual arrival", "Actual berth start", "Draft (m)",
                      "Scheduled departure (ETD)", "Actual departure"):
            self.assertIn(field, table.columns)
        self.assertNotIn("MMSI", table.columns)
        metrics = self.evaluation(app).set_index("Metric")
        self.assertNotEqual(metrics.loc["Average Turnaround Time", "Value"], "Unavailable")
        self.assertNotEqual(metrics.loc["Waiting-Time Prediction RMSE", "Value"], "Unavailable")
        self.assertEqual(metrics.loc["Berth Occupancy Ratio", "Value"], "Unavailable")

    def test_search_and_filters_keep_rows_with_missing_terminal_by_default(self):
        self.add_live()
        app = self.app()
        self.assertEqual(len(app.dataframe[0].value), 2)
        app.selectbox(key="terminal_filter").select("Not recorded").run()
        self.assertEqual(app.dataframe[0].value.iloc[0]["Vessel name"], "Live Beta")
        app.selectbox(key="terminal_filter").select("All").run()
        app.text_input(key="vessel_search").set_value("alpha").run()
        self.assertEqual(app.dataframe[0].value.iloc[0]["Vessel name"], "Live Alpha")
        app.selectbox(key="dataset").select("Sample").run()
        self.assertEqual(app.text_input(key="vessel_search").value, "")
        self.assertEqual(len(app.dataframe[0].value), 5)

    def test_evaluation_preserves_visible_formulas_missing_evidence_and_benchmark(self):
        self.add_live()
        app = self.app()
        table = self.evaluation(app).set_index("Metric")
        self.assertEqual(set(table.index), {"Crawl Success Rate", "Regex Extraction Precision", "Average Turnaround Time",
                                           "Berth Occupancy Ratio", "Waiting-Time Prediction RMSE", "NumPy Vectorization Speedup"})
        self.assertTrue(table["Formula"].str.len().gt(10).all())
        self.assertTrue(table["Evidence type"].str.len().gt(10).all())
        self.assertEqual(table.loc["Average Turnaround Time", "Value"], "Unavailable")
        self.assertTrue(table.loc["Average Turnaround Time", "Missing data / explanation"])
        with patch("evaluation.metrics.vectorization_speedup", return_value=MetricResult(3, True, unit="×")) as benchmark:
            app = self.app()
            app.button(key="run_benchmark").click().run()
            benchmark.assert_called_once()
        self.assertIn("3.00", self.evaluation(app).set_index("Metric").loc["NumPy Vectorization Speedup", "Value"])

    def test_verified_extraction_upload_is_evaluated(self):
        payload = BytesIO(json.dumps({"extracted": [{"imo": "1234567", "eta": "2026-12-01T08:00:00Z"}],
                                     "verified": [{"imo": "1234567", "eta": "2026-12-01T08:00:00Z"}],
                                     "manually_verified": True}).encode())
        with patch("streamlit.file_uploader", return_value=payload):
            app = self.app()
        self.assertIn("Regex Extraction Precision", self.evaluation(app)["Metric"].tolist())
        precision = self.evaluation(app).set_index("Metric").loc["Regex Extraction Precision"]
        self.assertEqual(precision["Value"], "100.00 %")
        self.assertEqual(precision["Sample size / evidence"], "1 verified rows · 1 matching IMO/ETA rows")
        admin = next(tab for tab in app.tabs if tab.label == "Admin")
        self.assertTrue(any("Result: 100.00 %" == item.value for item in admin.caption))
        self.assertTrue(any("independent dataset" in item.value for item in admin.caption))

    def test_scheduler_selection_start_interval_and_stop(self):
        app = self.app()
        app.multiselect(key="active_collection_ports").set_value(["jnpt"]).run()
        app.button(key="save_active_ports").click().run()
        self.assertEqual(LiveCollector(load_config()).read_active_ports(), ["jnpt"])
        app.number_input(key="live_scrape_interval").set_value(90).run()
        with patch("subprocess.Popen") as process:
            app.button(key="start_live_scheduler").click().run()
            process.assert_called_once()
            self.assertEqual(process.call_args.kwargs["env"]["MARITIME_SCRAPE_INTERVAL_SECONDS"], "90")
        settings = Path(self.temporary.name) / "data/live_control/scheduler_settings.json"
        self.assertEqual(json.loads(settings.read_text())["interval_seconds"], 90)
        with patch("live_engine.scheduler.SchedulerService.status", return_value={"running": True, "interval_seconds": 90}), \
             patch("live_engine.scheduler.SchedulerService.request_stop", return_value=True) as stop:
            app.run()
            self.assertTrue(app.button(key="start_live_scheduler").disabled)
            app.button(key="stop_live_scheduler").click().run()
            stop.assert_called_once()
        self.assertEqual(len(app.exception), 0)

    def test_cloud_manual_collection_keeps_scheduler_off_and_shows_source_errors(self):
        attempted = []

        def collect(collector, port):
            attempted.append(port)
            state = {"port": port, "status": "error" if port == "JNPT" else "success",
                     "source_url": collector.config.sources[port.casefold()].endpoint,
                     "message": "robots.txt request failed" if port == "JNPT" else None,
                     "attempted_requests": 1, "successful_requests": 0 if port == "JNPT" else 1}
            collector._write_status(port, state)
            return state

        with patch.dict(os.environ, {"MARITIME_DEPLOYMENT": "cloud"}):
            app = self.app()
            self.assertTrue(app.button(key="start_live_scheduler").disabled)
            self.assertFalse(app.button(key="collect_live_data").disabled)
            with patch("live_engine.live_collector.LiveCollector.collect_port", collect), \
                 patch("subprocess.Popen") as process:
                app.button(key="collect_live_data").click().run()
                process.assert_not_called()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(attempted, ["JNPT", "Paradip"])
            self.assertTrue(any("JNPT collection failed: robots.txt request failed" in item.value
                                for item in app.error))
            self.assertTrue(any("may disappear when the app restarts" in item.value
                                for item in app.caption))
            self.assertEqual(self.manager.read_history(), [])

    def test_snapshot_save_exports_recovery_and_live_copy_provenance(self):
        self.add_live()
        app = self.app()
        app.selectbox(key="dashboard_selected_port").select("JNPT").run()
        self.button(app, "Save historical snapshot").click().run()
        snapshots = self.manager.read_history()
        saved = [row for row in snapshots if row["source"].get("kind") == "dashboard_export"]
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["source"]["dataset"], "Live")
        self.assertEqual([row["port"] for row in saved[0]["records"]], ["JNPT"])
        self.assertEqual(saved[0]["processed_format"], "parquet")
        app.run()
        self.assertEqual(len(app.dataframe[0].value), 1)
        self.assertEqual(len(app.get("download_button")), 4)
        self.button(app, "Recover last successful snapshot").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("Recovered" in item.value for item in app.success))

    def test_demo_generation_and_reload_controls(self):
        app = self.app()
        app.number_input(key="synthetic_count").set_value(10).run()
        self.button(app, "Generate synthetic test data").click().run()
        self.assertEqual(app.selectbox(key="dataset").value, "Synthetic")
        self.assertEqual(len(app.dataframe[0].value), 10)
        self.button(app, "Load included JSON dataset").click().run()
        self.assertEqual(app.selectbox(key="dataset").value, "Sample")
        self.assertEqual(len(app.dataframe[0].value), 5)

    def test_storage_failure_keeps_controls_and_explains_missing_live_data(self):
        from exceptions import StorageError
        with patch.object(SnapshotFileManager, "read_history", side_effect=StorageError("unreadable")):
            app = self.app()
        self.assertTrue(any("Historical storage" in item.value for item in app.warning))
        self.assertIsNotNone(app.button(key="start_live_scheduler"))

    def test_sidebar_chennai_unavailable_and_no_collection_on_reruns(self):
        with patch("live_engine.live_collector.LiveCollector.collect_port") as collect, \
             patch("subprocess.Popen") as process:
            app = self.app()
            app.selectbox(key="dataset").select("Live").run()
            app.selectbox(key="dashboard_selected_port").select("Chennai").run()
            self.assertTrue(app.button(key="collect_live_data").disabled)
            self.assertTrue(any("Chennai live collection unavailable" in item.value for item in app.sidebar.caption))
            app.run()
            collect.assert_not_called()
            process.assert_not_called()
        self.assertEqual([tab.label for tab in app.tabs], ["Overview", "Vessels", "Analytics", "Evaluation", "Admin"])

    def test_one_click_collects_selected_port_once_despite_reruns(self):
        with patch("live_engine.live_collector.LiveCollector.collect_port", return_value={"port": "JNPT", "status": "success"}) as collect:
            app = self.app()
            app.selectbox(key="dashboard_selected_port").select("JNPT").run()
            app.button(key="collect_live_data").click().run()
            app.run()
            app.text_input(key="vessel_search").set_value("test").run()
            collect.assert_called_once_with("JNPT")
        self.assertEqual(len(app.exception), 0)

    def test_freshness_uses_success_time_not_new_snapshot_or_render_time(self):
        self.add_live()  # A new snapshot alone must not establish collection freshness.
        collector = LiveCollector(load_config())
        collector._write_status("JNPT", {"status": "success", "last_success_at": "2000-01-01T00:00:00Z"})
        app = self.app()
        app.selectbox(key="dashboard_selected_port").select("JNPT").run()
        self.assertTrue(any("JNPT · Stale" in item.value for item in app.warning))
        collector._write_status("JNPT", {"status": "success", "last_success_at": pd.Timestamp.now(tz="UTC").isoformat(), "records_collected": 0})
        app.run()
        self.assertTrue(any("JNPT · Fresh" in item.value for item in app.success))
        app.selectbox(key="dashboard_selected_port").select("Paradip").run()
        self.assertTrue(any("Freshness unknown" in item.value for item in app.info))

    def test_status_filter_and_missing_call_charts_are_honest(self):
        self.add_live()
        app = self.app()
        self.assertTrue(app.dataframe[0].value["Status"].str.contains("At berth").all())
        app.selectbox(key="status_filter").select("Departed").run()
        self.assertTrue(any("No observations match" in item.value for item in app.caption))
        self.assertTrue(any("eligible calls need valid actual port arrival" in item.value for item in app.info))
        self.assertFalse(any("chart_timeline" in str(item.proto) for item in app.get("plotly_chart")))

    def test_kpis_and_evaluation_share_backend_evidence(self):
        from evaluation.metrics import average_turnaround_time, wait_time_rmse
        from analytics.prediction import CongestionPredictor
        app = self.app()
        app.selectbox(key="dataset").select("Synthetic").run()
        records = app.session_state.synthetic_records
        att = average_turnaround_time(records)
        holdout = CongestionPredictor(records).evaluate_chronological(prediction_time_column="scheduled_arrival")
        scored = holdout["predictions"].dropna(subset=["predicted_wait_hours", "actual_wait_hours"])
        rmse = wait_time_rmse(scored["predicted_wait_hours"], scored["actual_wait_hours"])
        cards = {item.label: item.value for item in app.metric}
        self.assertEqual(cards["Average Turnaround Time"], f"{att.value:.2f} h")
        self.assertEqual(cards["Complete vessel calls"], str(att.details["valid_turnaround_records"]))
        self.assertEqual(cards["Waiting-Time Prediction RMSE"], f"{rmse.value:.2f} h")
        table = self.evaluation(app).set_index("Metric")
        self.assertEqual(table.loc["Waiting-Time Prediction RMSE", "Sample size / evidence"], f"{len(scored)} scored predictions")
        self.assertEqual(table.loc["NumPy Vectorization Speedup", "Status"], "Unavailable")
        self.assertTrue(any("40 complete vessel calls" in item.value for item in app.caption))

    def test_all_admin_actions_are_in_admin_tab(self):
        app = self.app()
        admin = next(tab for tab in app.tabs if tab.label == "Admin")
        for key in ("start_live_scheduler", "stop_live_scheduler", "save_active_ports", "run_benchmark"):
            self.assertIsNotNone(admin.button(key=key))
        for label in ("Save historical snapshot", "Recover last successful snapshot", "Generate synthetic test data", "Load included JSON dataset"):
            self.assertTrue(any(item.label == label for item in admin.button))
        self.assertEqual(len(admin.get("download_button")), 4)
        self.assertEqual(app.sidebar.button(key="collect_live_data").label, "Collect Live Data")

    def test_four_analytics_charts_and_empty_states(self):
        app = self.app()
        app.selectbox(key="dataset").select("Synthetic").run()
        analytics = next(tab for tab in app.tabs if tab.label == "Analytics")
        self.assertEqual(len(analytics.get("plotly_chart")), 4)
        self.assertTrue(any("40 eligible vessel calls" in item.value for item in analytics.caption))
        app.selectbox(key="dataset").select("Live").run()
        analytics = next(tab for tab in app.tabs if tab.label == "Analytics")
        self.assertEqual(len(analytics.get("plotly_chart")), 0)
        self.assertEqual(len(analytics.info), 4)
        self.assertEqual(len(app.tabs), 5)

    def test_ais_is_absent_even_from_admin_diagnostics(self):
        self.manager.save_snapshot([{"vessel_name": "AIS Only"}], source={"kind": "ais", "provider": "Hidden provider"})
        app = self.app()
        self.checkbox(app, "Show technical diagnostics").check().run()
        displayed = " ".join([item.value for item in app.markdown] +
                             [item.value for item in app.caption] +
                             [item.value for item in app.json] +
                             [item.label for item in app.expander])
        self.assertNotIn("ais", displayed.casefold())
        storage = next(item for item in app.expander if item.label == "Storage & Recovery")
        self.assertTrue(storage.dataframe[0].value.empty)
        self.assertEqual(self.manager.read_history()[0]["source"]["kind"], "ais")
        evaluation = next(tab for tab in app.tabs if tab.label == "Evaluation")
        self.assertIn("Regex Extraction Precision", self.evaluation(app)["Metric"].tolist())
        self.assertTrue(any("Regex Extraction Precision" in item.value for item in evaluation.markdown))

    def test_precision_csv_result_and_missing_evidence(self):
        from dashboard.verification_upload import CSV_COLUMNS
        contents = ",".join(CSV_COLUMNS) + "\n" + (
            "1234567,2026-01-01T08:00:00Z,1234567,2026-01-01T08:00:00Z,true\n"
            "1234567,2026-01-01T08:00:00Z,7654321,2026-01-01T08:00:00Z,true\n")
        payload = BytesIO(contents.encode())
        payload.name = "labels.csv"
        with patch("streamlit.file_uploader", return_value=payload):
            app = self.app()
        precision = self.evaluation(app).set_index("Metric").loc["Regex Extraction Precision"]
        self.assertEqual(precision["Value"], "50.00 %")
        self.assertEqual(precision["Sample size / evidence"], "2 verified rows · 1 matching IMO/ETA rows")
        app.run()  # Removing the file must also remove the previous result.
        precision = self.evaluation(app).set_index("Metric").loc["Regex Extraction Precision"]
        self.assertEqual(precision["Value"], "Unavailable")
        self.assertIn("Manually verified", precision["Missing data / explanation"])

    def test_invalid_upload_has_admin_error_and_unavailable_metric(self):
        payload = BytesIO(b"extracted_imo,manually_verified\n1234567,true\n")
        payload.name = "missing.csv"
        with patch("streamlit.file_uploader", return_value=payload):
            app = self.app()
        admin = next(tab for tab in app.tabs if tab.label == "Admin")
        self.assertTrue(any("Missing CSV columns" in item.value for item in admin.error))
        precision = self.evaluation(app).set_index("Metric").loc["Regex Extraction Precision"]
        self.assertEqual(precision["Value"], "Unavailable")
        self.assertIn("verified_eta", precision["Missing data / explanation"])
        self.assertEqual(len(app.tabs), 5)

    def test_fictional_template_cannot_produce_verified_precision(self):
        from dashboard.verification_upload import CSV_TEMPLATE
        payload = BytesIO(CSV_TEMPLATE.encode())
        payload.name = "fictional_verification_template.csv"
        with patch("streamlit.file_uploader", return_value=payload):
            app = self.app()
        precision = self.evaluation(app).set_index("Metric").loc["Regex Extraction Precision"]
        self.assertEqual(precision["Value"], "Unavailable")
        admin = next(tab for tab in app.tabs if tab.label == "Admin")
        downloads = admin.get("download_button")
        self.assertTrue(any(item.proto.label == "Download fictional verification CSV template" for item in downloads))
        self.assertTrue(any("FICTIONAL EXAMPLE" in item.value for item in admin.caption))


class RedesignPresentationTests(unittest.TestCase):
    def test_status_requires_actual_events_and_consistent_chronology(self):
        from dashboard.presentation import vessel_statuses
        arrival = "2026-12-01T08:00:00Z"
        start = "2026-12-01T10:00:00Z"
        end = "2026-12-01T12:00:00Z"
        frame = pd.DataFrame([
            {"scheduled_departure": end, "expected_completion": end},
            {"actual_arrival": arrival},
            {"actual_arrival": arrival, "berthing_status": "Waiting"},
            {"actual_berth_start": start},
            {"actual_departure": end},
            {"actual_berth_start": start, "actual_berth_end": end},
            {"actual_departure": end, "field_observation_types": {"actual_departure": "estimated"}},
            {"actual_arrival": end, "actual_berth_start": start},
            {"actual_departure": "bad time", "berthing_status": "Departed"},
            {"actual_berth_start": start, "field_observation_types": {"actual_berth_start": "scheduled"}},
        ])
        original = frame.copy(deep=True)
        self.assertEqual(vessel_statuses(frame).tolist(), ["Unknown", "Unknown", "Waiting", "At berth", "Departed", "Unknown", "Unknown", "Unknown", "Unknown", "Unknown"])
        pd.testing.assert_frame_equal(frame, original)
        self.assertTrue(vessel_statuses(pd.DataFrame()).empty)

    def test_status_does_not_join_different_calls_by_name(self):
        from dashboard.presentation import vessel_statuses
        frame = pd.DataFrame([
            {"vessel_name": "Alpha", "actual_berth_start": "2026-12-02"},
            {"vessel_name": "Alpha", "actual_departure": "2026-12-01"},
        ])
        self.assertEqual(vessel_statuses(frame).tolist(), ["At berth", "Departed"])

    def test_freshness_boundaries_unknown_and_future(self):
        from dashboard.presentation import freshness
        now = "2026-12-02T00:00:00Z"
        self.assertEqual(freshness("2026-12-01T00:00:00Z", 24, now), "Fresh")
        self.assertEqual(freshness("2026-12-01T00:00:00Z", 23, now), "Stale")
        for value in (None, "bad date", "2026-12-03T00:00:00Z"):
            self.assertEqual(freshness(value, 24, now), "Freshness unknown")

    def test_charts_reject_estimated_events_and_missing_pairs(self):
        from dashboard.ui_charts import berth_start_activity, waiting_distribution, terminal_turnaround, terminal_activity
        for build in (berth_start_activity, waiting_distribution, terminal_turnaround, terminal_activity):
            self.assertIsNone(build(pd.DataFrame()))
        frame = pd.DataFrame([{"vessel_name": "Alpha", "port": "JNPT",
                               "actual_berth_start": "2026-12-01T08:00:00Z",
                               "expected_completion": "2026-12-01T10:00:00Z",
                               "actual_departure": "2026-12-01T10:00:00Z"}])
        self.assertIsNotNone(berth_start_activity(frame))
        self.assertIsNone(waiting_distribution(frame))
        self.assertIsNone(terminal_turnaround(frame))
        frame["field_observation_types"] = [{"actual_berth_start": "estimated"}]
        self.assertIsNone(berth_start_activity(frame))

    def test_map_distinguishes_unavailable_port_configuration(self):
        from dashboard.ui_charts import port_map
        config = load_config(environ={})
        figure = port_map(config.sources)
        disabled = next(trace for trace in figure.data if trace.name == "Disabled / unavailable")
        self.assertIn("Chennai", disabled.text)
        self.assertEqual(disabled.marker.symbol, "x")

    def test_ais_diagnostics_redact_tokens_and_url_credentials(self):
        from dashboard.presentation import safe_diagnostics
        value = {"api_token": "hidden", "message": "failed secret-token https://user:pass@provider.test/api?key=private",
                 "sources": [{"source_url": "https://provider.test/api?token=secret-token"}]}
        cleaned = json.dumps(safe_diagnostics(value, "secret-token"))
        for secret in ("hidden", "secret-token", "user:pass", "private"):
            self.assertNotIn(secret, cleaned)
        self.assertIn("provider.test/api", cleaned)


if __name__ == "__main__":
    unittest.main()
