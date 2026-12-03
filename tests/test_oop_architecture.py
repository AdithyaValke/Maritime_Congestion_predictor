"""Basic checks for the model, scraper and storage architecture."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import requests

from exceptions import DataValidationError, ScrapingError
from models.port_terminal import PortTerminal
from models.vessel import Vessel
from scrapers.port_scraper import BasePortScraper, ChennaiScraper, JNPTScraper
from storage.file_manager import SnapshotFileManager


class VesselTests(unittest.TestCase):
    def test_existing_json_record_round_trips(self) -> None:
        data_path = Path(__file__).resolve().parents[1] / "data" / "vessel_data.json"
        records = json.loads(data_path.read_text(encoding="utf-8"))
        vessel = Vessel.from_dict(records[0])
        result = vessel.to_dict()
        self.assertEqual(result["imo"], records[0]["imo"])
        self.assertEqual(result["draft"], records[0]["draft"])
        self.assertEqual(result["scheduled_arrival"], records[0]["scheduled_arrival"])

    def test_identifiers_and_draft_are_validated(self) -> None:
        with self.assertRaises(DataValidationError):
            Vessel(imo="IMO 9876542")
        with self.assertRaises(DataValidationError):
            Vessel(mmsi="12345")
        with self.assertRaises(DataValidationError):
            Vessel(draft="0 m")
        self.assertEqual(Vessel(draft="10 ft").draft, 3.048)
        self.assertEqual(Vessel(draft="12,5 m").draft, 12.5)

    def test_missing_values_normalize_to_none(self) -> None:
        vessel = Vessel(imo="Not Found", mmsi=None, draft="")
        self.assertIsNone(vessel.imo)
        self.assertIsNone(vessel.mmsi)
        self.assertIsNone(vessel.draft)

    def test_public_properties_preserve_validated_mutability(self) -> None:
        vessel = Vessel()
        vessel.imo = "IMO 9876543"
        vessel.draft = "13 m"
        self.assertEqual(vessel.imo, "9876543")
        self.assertEqual(vessel.draft, 13.0)
        with self.assertRaises(DataValidationError):
            vessel.mmsi = "bad"


class TerminalAndScraperTests(unittest.TestCase):
    def test_terminal_configuration(self) -> None:
        terminal = PortTerminal.from_dict({
            "port_name": "JNPT", "terminal_name": "Main", "berth_capacity": 4,
        })
        self.assertEqual(terminal.to_dict()["berth_capacity"], 4)
        with self.assertRaises(DataValidationError):
            PortTerminal("JNPT", "Main", 0)
        with self.assertRaises(DataValidationError):
            PortTerminal.from_dict({
                "port_name": None,
                "terminal_name": "Main",
                "berth_capacity": 4,
            })

    def test_abstract_base(self) -> None:
        with self.assertRaises(TypeError):
            BasePortScraper(PortTerminal("X", "Y", 1))  # type: ignore[abstract]

    @staticmethod
    def mock_response(status: int, text: str, content_type: str = "text/plain") -> Mock:
        response = Mock()
        response.status_code = status
        response.text = text
        response.headers = {"Content-Type": content_type}
        if status >= 400:
            response.raise_for_status.side_effect = requests.HTTPError(
                f"HTTP {status}", response=response
            )
        return response

    def scrape_with_mocked_http(
        self, scraper_type: type[JNPTScraper] | type[ChennaiScraper], fixture: str
    ) -> tuple[list[dict[str, object]], dict[str, int | float]]:
        fixture_path = Path(__file__).parent / "fixtures" / fixture
        html = fixture_path.read_text(encoding="utf-8")
        session = Mock(spec=requests.Session)
        session.headers = {}
        session.get.side_effect = [
            self.mock_response(200, "User-agent: *\nAllow: /"),
            self.mock_response(200, html, "text/html; charset=utf-8"),
        ]
        terminal = PortTerminal(
            "JNPT" if scraper_type is JNPTScraper else "Chennai",
            "Mock Terminal",
            4,
            "https://mock.invalid/schedule",
        )
        scraper = scraper_type(
            terminal=terminal,
            session=session,
            min_request_interval=0,
            backoff_factor=0,
        )
        try:
            records = scraper.scrape()
            return records, scraper.request_metrics
        finally:
            scraper.close()

    def test_jnpt_scrapes_mocked_http_and_normalizes_schema(self) -> None:
        records, metrics = self.scrape_with_mocked_http(
            JNPTScraper, "jnpt_schedule.html"
        )
        self.assertEqual(len(records), 2)
        first = records[0]
        self.assertEqual(first["vessel_name"], "Ocean Star")
        self.assertEqual(first["imo"], "IMO 9876543")
        self.assertEqual(first["port"], "JNPT")
        self.assertEqual(first["terminal_name"], "Mock Terminal")
        self.assertEqual(
            first["scheduled_arrival"], "2026-12-01T02:30:00+00:00"
        )
        self.assertTrue(first["scraped_at"].endswith("+00:00"))
        self.assertEqual(first["source_url"], "https://mock.invalid/schedule")
        self.assertIsNone(records[1]["scheduled_arrival"])
        self.assertEqual(metrics["attempted_requests"], 2)
        self.assertEqual(metrics["crawl_success_rate"], 1.0)

    def test_chennai_scrapes_mocked_http_and_normalizes_schema(self) -> None:
        records, metrics = self.scrape_with_mocked_http(
            ChennaiScraper, "chennai_schedule.html"
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["vessel_name"], "Blue Horizon")
        self.assertEqual(records[0]["port"], "Chennai")
        self.assertEqual(records[0]["berth"], "B3")
        self.assertEqual(metrics["successful_requests"], 2)

    def test_jnpa_daily_berthing_report_columns_map_to_actual_fields(self) -> None:
        fixture = (
            Path(__file__).parent / "fixtures" / "jnpa_daily_berthing.html"
        ).read_text(encoding="utf-8")
        scraper = JNPTScraper(
            terminal=PortTerminal("JNPT", "JNPA report", 4),
            source_timezone="Asia/Kolkata",
        )
        record = scraper.parse_vessels(fixture)[0]
        self.assertEqual(record["terminal_name"], "NSFT")
        self.assertEqual(record["berth"], "CB-01")
        self.assertEqual(record["actual_berth_start"], "2026-12-01T11:06:00+00:00")
        self.assertEqual(record["expected_completion"], "2026-12-02T03:45:00+00:00")
        self.assertIsNone(record["scheduled_arrival"])

    def test_robots_disallow_is_respected(self) -> None:
        session = Mock(spec=requests.Session)
        session.headers = {}
        session.get.return_value = self.mock_response(
            200, "User-agent: *\nDisallow: /"
        )
        scraper = JNPTScraper(
            terminal=PortTerminal(
                "JNPT", "Mock Terminal", 4, "https://mock.invalid/schedule"
            ),
            session=session,
            min_request_interval=0,
        )
        try:
            with self.assertRaises(ScrapingError):
                scraper.scrape()
            self.assertEqual(scraper.request_metrics["attempted_requests"], 1)
            session.get.assert_called_once()
        finally:
            scraper.close()

    def test_http_server_error_retries_with_request_metrics(self) -> None:
        fixture = (
            Path(__file__).parent / "fixtures" / "chennai_schedule.html"
        ).read_text(encoding="utf-8")
        session = Mock(spec=requests.Session)
        session.headers = {}
        session.get.side_effect = [
            self.mock_response(200, "User-agent: *\nAllow: /"),
            self.mock_response(503, "temporarily unavailable"),
            self.mock_response(200, fixture, "text/html"),
        ]
        scraper = ChennaiScraper(
            terminal=PortTerminal(
                "Chennai", "Mock Terminal", 3, "https://mock.invalid/schedule"
            ),
            session=session,
            max_retries=1,
            backoff_factor=0,
            min_request_interval=0,
        )
        try:
            records = scraper.scrape()
            self.assertEqual(len(records), 1)
            self.assertEqual(scraper.request_metrics["attempted_requests"], 3)
            self.assertEqual(scraper.request_metrics["successful_requests"], 2)
            self.assertEqual(scraper.request_metrics["failed_requests"], 1)
        finally:
            scraper.close()

    def test_forbidden_schedule_http_error_is_counted_and_not_retried(self) -> None:
        session = Mock(spec=requests.Session)
        session.headers = {}
        session.get.side_effect = [
            self.mock_response(200, "User-agent: *\nAllow: /"),
            self.mock_response(403, "Forbidden"),
        ]
        scraper = JNPTScraper(
            terminal=PortTerminal(
                "JNPT", "Mock Terminal", 4, "https://mock.invalid/schedule"
            ),
            session=session,
            max_retries=4,
            min_request_interval=0,
        )
        try:
            with self.assertRaises(ScrapingError):
                scraper.scrape()
            self.assertEqual(scraper.request_metrics["attempted_requests"], 2)
            self.assertEqual(scraper.request_metrics["successful_requests"], 1)
            self.assertEqual(scraper.request_metrics["failed_requests"], 1)
        finally:
            scraper.close()

    def test_connection_timeout_uses_bounded_retry_and_counts_failures(self) -> None:
        session = Mock(spec=requests.Session)
        session.headers = {}
        session.get.side_effect = [
            self.mock_response(200, "User-agent: *\nAllow: /"),
            requests.Timeout("first timeout"),
            requests.Timeout("second timeout"),
        ]
        scraper = JNPTScraper(
            terminal=PortTerminal(
                "JNPT", "Mock Terminal", 4, "https://mock.invalid/schedule"
            ),
            session=session,
            max_retries=1,
            backoff_factor=0,
            min_request_interval=0,
        )
        try:
            with self.assertRaises(ScrapingError):
                scraper.scrape()
            self.assertEqual(scraper.request_metrics["attempted_requests"], 3)
            self.assertEqual(scraper.request_metrics["failed_requests"], 2)
        finally:
            scraper.close()


class StorageTests(unittest.TestCase):
    def setUp(self) -> None:
        SnapshotFileManager._instance = None

    def tearDown(self) -> None:
        SnapshotFileManager._instance = None

    def test_singleton_atomic_snapshot_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            first = SnapshotFileManager(temp_dir)
            second = SnapshotFileManager(Path(temp_dir) / "ignored")
            self.assertIs(first, second)
            vessel = Vessel(
                "Ocean Star", "Chennai", "9876543", "123456789", "12.5 m", "B1"
            )
            saved = first.save_snapshot([vessel])
            self.assertTrue(saved.exists())
            envelope = json.loads(saved.read_text(encoding="utf-8"))
            self.assertEqual(len(envelope["records"]), 1)
            self.assertEqual(envelope["status"], "completed")
            self.assertEqual(len(first.read_history()), 1)


if __name__ == "__main__":
    unittest.main()
