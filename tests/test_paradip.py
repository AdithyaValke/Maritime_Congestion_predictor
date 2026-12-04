"""Official-excerpt tests for the verified Paradip daily traffic report."""

from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

from analytics.congestion import CongestionAnalyzer
from dashboard.call_records import derive_paradip_calls
from dashboard.data_service import filter_records_by_port, prepare_dataframe
from dashboard.presentation import live_records, vessel_table
from exceptions import ScrapingError
from evaluation.metrics import average_turnaround_time, berth_occupancy_ratio
from live_engine.config import LiveConfig, PortSource
from live_engine.live_collector import LiveCollector
from analytics.prediction import CongestionPredictor
from scrapers.paradip_scraper import ParadipScraper
from storage.file_manager import SnapshotFileManager

FIXTURES = Path(__file__).parent / "fixtures"
URL = "https://www.paradipport.gov.in/uploads/2026/12/dtr0312.pdf"


class ParadipParserTests(unittest.TestCase):
    def test_three_official_excerpts_map_events_and_report_dates(self):
        for date in ("28-11-26", "01-12-26", "03-12-26"):
            with self.subTest(date=date):
                rows = ParadipScraper().parse_report_pdf(
                    (FIXTURES / f"paradip-{date}.txt").read_text(), URL
                )
                working = next(row for row in rows if row.get("actual_arrival"))
                self.assertTrue(working["ready_time"])
                self.assertTrue(working["actual_berth_start"])
                self.assertTrue(working["actual_departure"])
                self.assertTrue(working["scheduled_departure"])
                self.assertLess(pd.Timestamp(working["actual_arrival"]), pd.Timestamp(working["ready_time"]))
                self.assertLess(pd.Timestamp(working["ready_time"]), pd.Timestamp(working["actual_berth_start"]))
                self.assertEqual(working["field_observation_types"]["scheduled_departure"], "scheduled")
                self.assertEqual(working["field_observation_types"]["actual_departure"], "actual")
                self.assertEqual(working["source_url"], URL)
                self.assertIn(date[:5].replace("-", "-"), pd.Timestamp(working["report_timestamp"]).strftime("%d-%m"))

    def test_future_movements_and_unqualified_etd_never_become_departures(self):
        rows = ParadipScraper().parse_report_pdf(
            (FIXTURES / "paradip-03-12-26.txt").read_text(), URL
        )
        self.assertFalse(any(row.get("actual_departure") for row in rows
                             if row.get("vessel_name") == "MV. DA JI"))
        self.assertTrue(all(not row.get("actual_departure") or
                            pd.Timestamp(row["actual_departure"]) <= pd.Timestamp(row["report_timestamp"])
                            for row in rows))

    def test_year_boundary_and_invalid_layout(self):
        scraper = ParadipScraper()
        reference = pd.Timestamp("2027-01-01T00:30:00+05:30").to_pydatetime()
        self.assertEqual(scraper._dated_time("31-12", "23:30", reference).year, 2026)
        with self.assertRaisesRegex(ScrapingError, "Unsupported"):
            scraper.parse_report_pdf("not a report", URL)

    def test_source_access_failure_does_not_attempt_pdf(self):
        scraper = ParadipScraper()
        with patch.object(scraper, "fetch_page", side_effect=ScrapingError("robots denied")), \
             patch.object(scraper, "_request") as request:
            with self.assertRaisesRegex(ScrapingError, "robots denied"):
                scraper.scrape("https://paradipport.gov.in/traffic/")
            request.assert_not_called()

    def test_known_daily_report_skips_repeat_download(self):
        archive = ('<table><tr><td>Daily Traffic Report for 03/12/26</td>'
                   '<td><a href="https://www.paradipport.gov.in/uploads/2026/12/dtr0312.pdf">PDF</a></td></tr></table>')
        scraper = ParadipScraper(known_report_urls={URL})
        with patch.object(scraper, "fetch_page", return_value=archive), \
             patch.object(scraper, "_request") as request:
            self.assertEqual(scraper.scrape("https://paradipport.gov.in/traffic/"), [])
            request.assert_not_called()

    def test_archive_pdf_fetch_checks_date_and_robots(self):
        archive = ('<table><tr><td>Daily Traffic Report for 03/12/26</td>'
                   f'<td><a href="{URL}">PDF</a></td></tr></table>')
        official_text = (FIXTURES / "paradip-03-12-26.txt").read_text()
        page = SimpleNamespace(extract_text=lambda **_: official_text)
        scraper = ParadipScraper()
        with patch.object(scraper, "fetch_page", return_value=archive), \
             patch.object(scraper, "_check_robots") as robots, \
             patch.object(scraper, "_request", return_value=SimpleNamespace(content=b"%PDF fixture")), \
             patch("scrapers.paradip_scraper.PdfReader", return_value=SimpleNamespace(pages=[page])):
            rows = scraper.scrape("https://paradipport.gov.in/traffic/")
        self.assertTrue(rows)
        self.assertEqual(scraper.report_url, URL)
        robots.assert_called_once_with(URL)

    def test_malformed_working_row_is_rejected_without_losing_valid_row(self):
        text = (FIXTURES / "paradip-03-12-26.txt").read_text()
        working = text.split("A. WORKING VESSELS AS ON\n", 1)[1].split("B. VESSELS", 1)[0]
        damaged = working.replace("30-11    30-11      30-11", "99-99    30-11      30-11", 1)
        text = text.replace("B. VESSELS WAITING", damaged + "B. VESSELS WAITING", 1)
        scraper = ParadipScraper()
        rows = scraper.parse_report_pdf(text, URL)
        self.assertEqual(len(rows), 1)
        self.assertEqual(scraper.parse_metrics, {"rows_seen": 2, "valid_records": 1, "rejected_records": 1})


class ParadipCallTests(unittest.TestCase):
    def test_repeat_snapshots_merge_by_name_and_actual_arrival(self):
        source = ParadipScraper().parse_report_pdf(
            (FIXTURES / "paradip-03-12-26.txt").read_text(), URL
        )[0]
        copy = dict(source, source_url="https://www.paradipport.gov.in/another.pdf")
        calls = derive_paradip_calls([source, copy])
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(calls[0]["source_urls"]), 2)
        self.assertEqual(CongestionAnalyzer(calls).calculate_average_turnaround_time(),
                         (pd.Timestamp(source["actual_departure"]) - pd.Timestamp(source["actual_arrival"])).total_seconds()/3600)
        self.assertGreater(CongestionAnalyzer(calls).calculate_waiting_time().iloc[0], 0)

    def test_name_alone_never_joins_calls_or_ambiguous_departure(self):
        source = ParadipScraper().parse_report_pdf(
            (FIXTURES / "paradip-03-12-26.txt").read_text(), URL
        )[0]
        first = dict(source, actual_departure=None)
        second = dict(first, actual_arrival="2026-11-29T10:18:00+00:00")
        departure = {"port": "Paradip", "source_name": "Paradip Daily Traffic Report",
                     "vessel_name": source["vessel_name"], "berth": source["berth"],
                     "actual_departure": "2026-12-02T09:12:00+00:00"}
        calls = derive_paradip_calls([first, second, departure])
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(call.get("actual_departure") is None for call in calls))

    def test_shifting_call_does_not_claim_one_berth_interval(self):
        source = ParadipScraper().parse_report_pdf(
            (FIXTURES / "paradip-03-12-26.txt").read_text(), URL
        )[0]
        calls = derive_paradip_calls([source, dict(source, berth="CB-2")])
        self.assertEqual(len(calls), 1)
        self.assertIsNone(calls[0]["berth"])


class ParadipCollectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.previous = SnapshotFileManager._instance
        SnapshotFileManager._instance = None
        config = LiveConfig(sources={
            "jnpt": PortSource("JNPT", "JNPT", "https://example.invalid/jnpt"),
            "paradip": PortSource("Paradip", "PPA", "https://paradipport.gov.in/traffic/"),
        }, storage_dir=Path(self.temp.name))
        self.collector = LiveCollector(config)
        self.collector.save_active_ports(["jnpt", "paradip"])

    def tearDown(self):
        SnapshotFileManager._instance = self.previous
        self.temp.cleanup()

    def test_failed_jnpt_does_not_block_paradip_and_history_is_deduplicated(self):
        rows = ParadipScraper().parse_report_pdf(
            (FIXTURES / "paradip-03-12-26.txt").read_text(), URL
        )
        class FakeScraper:
            def __init__(self, terminal, **kwargs):
                self.terminal = terminal
                self.request_metrics = {"attempted_requests": 1, "successful_requests": 1,
                                        "failed_requests": 0, "crawl_success_rate": 1.0}
                self.parse_metrics = {"rows_seen": len(rows), "valid_records": len(rows), "rejected_records": 0}
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def scrape(self):
                if self.terminal.port_name == "JNPT":
                    raise ScrapingError("JNPT unavailable")
                return [dict(row) for row in rows]
        with patch.dict("live_engine.live_collector.SCRAPER_TYPES",
                        {"jnpt": FakeScraper, "paradip": FakeScraper}):
            first = self.collector.collect_all()
            second = self.collector.collect_port("Paradip")
        self.assertEqual(first["jnpt"]["status"], "error")
        self.assertEqual(first["paradip"]["status"], "success")
        self.assertEqual(first["paradip"]["records_collected"], len(rows))
        self.assertEqual(second["records_collected"], 0)
        self.assertEqual(len(self.collector.storage.read_history()), 1)

    def test_stale_status_reconciles_with_current_config_and_selection(self):
        path = self.collector._status_path("Paradip")
        path.write_text('{"port":"Paradip","status":"not_configured","source_url":null}',
                        encoding="utf-8")
        state = self.collector.read_status()["paradip"]
        self.assertEqual(state["status"], "idle")
        self.assertEqual(state["source_url"], "https://paradipport.gov.in/traffic/")
        self.assertEqual(self.collector.save_active_ports(["paradip"]), ["paradip"])
        self.assertEqual(self.collector.read_active_ports(), ["paradip"])

    def test_official_excerpt_snapshot_loads_into_paradip_dashboard_and_metrics(self):
        rows = [row for date in ("28-11-26", "01-12-26", "03-12-26")
                for row in ParadipScraper().parse_report_pdf(
                    (FIXTURES / f"paradip-{date}.txt").read_text(), URL)]
        self.collector.storage.save_snapshot(rows, source={"kind": "live", "port": "Paradip", "url": URL})
        self.collector.storage.save_snapshot(
            [{"port": "Paradip", "vessel_name": "DEMO ONLY"}], source={"kind": "sample"})
        live = live_records(self.collector.storage.read_history())
        selected = filter_records_by_port(live, "Paradip")
        self.assertEqual(len(selected), 3)
        self.assertEqual(filter_records_by_port(live, "JNPT"), [])
        self.assertFalse(any(row.get("vessel_name") == "DEMO ONLY" for row in live))
        columns = vessel_table(prepare_dataframe(selected)).columns
        for label in ("Actual arrival", "Actual berth start", "Draft (m)",
                      "Scheduled departure (ETD)", "Actual departure"):
            self.assertIn(label, columns)
        self.assertNotIn("MMSI", columns)
        calls = derive_paradip_calls(selected)
        self.assertTrue(average_turnaround_time(calls).available)
        self.assertIsNotNone(CongestionPredictor(calls).evaluate_chronological(
            prediction_time_column="actual_arrival")["wait_rmse"])
        self.assertFalse(berth_occupancy_ratio(calls, None, {}).available)
