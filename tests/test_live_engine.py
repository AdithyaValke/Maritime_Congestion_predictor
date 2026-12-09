"""Offline tests for independent live collection and scheduler controls."""

from __future__ import annotations

import tempfile
import json
import os
import subprocess
import sys
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

from exceptions import ScrapingError
from live_engine.config import LiveConfig, PortSource, load_config
from live_engine.live_collector import LiveCollector
from live_engine.scheduler import SchedulerService
from storage.file_manager import SnapshotFileManager


class FakeScraper:
    """Predictable scraper test double with the existing scraper surface."""

    def __init__(self, terminal, **_kwargs) -> None:
        self.terminal = terminal
        self.request_metrics = {
            "attempted_requests": 2,
            "successful_requests": 2,
            "failed_requests": 0,
            "crawl_success_rate": 1.0,
        }
        self.parse_metrics = {
            "rows_seen": 1,
            "valid_records": 1,
            "rejected_records": 0,
        }

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        return None

    def scrape(self):
        if self.terminal.port_name == "JNPT":
            raise ScrapingError("source temporarily unavailable")
        return [{
            "vessel_name": "TEST VESSEL",
            "port": "Chennai",
            "terminal_name": "Mock terminal",
            "imo": None,
            "mmsi": None,
            "berth": "B-1",
            "draft": None,
            "scheduled_arrival": "2026-12-03T08:00:00+05:30",
            "scheduled_departure": None,
            "actual_arrival": None,
            "actual_departure": None,
            "scraped_at": "2026-12-03T02:30:00+00:00",
            "source_url": "https://mock.invalid/chennai",
        }]


def make_config(root: Path) -> LiveConfig:
    return LiveConfig(
        sources={
            "jnpt": PortSource(
                "JNPT", "Mock JNPT", "https://mock.invalid/jnpt"
            ),
            "chennai": PortSource(
                "Chennai", "Mock Chennai", "https://mock.invalid/chennai"
            ),
        },
        interval_seconds=30,
        storage_dir=root,
        log_dir=root / "logs",
    )


class LiveConfigTests(unittest.TestCase):
    def test_cloud_secrets_configure_sources_and_temporary_storage(self) -> None:
        config = load_config(environ={}, secrets={"maritime": {
            "MARITIME_DEPLOYMENT": "cloud",
            "JNPT_SCHEDULE_URL": "https://www.jnport.gov.in/from-secret",
            "PARADIP_SCHEDULE_URL": "https://paradipport.gov.in/traffic/",
        }})
        self.assertTrue(config.cloud_mode)
        self.assertEqual(config.sources["jnpt"].endpoint,
                         "https://www.jnport.gov.in/from-secret")
        self.assertTrue(config.sources["paradip"].enabled)
        self.assertFalse(config.sources["chennai"].enabled)
        self.assertEqual(config.storage_dir, Path(tempfile.gettempdir()) / "maritime_congestion_predictor")
        self.assertEqual(config.log_dir, config.storage_dir / "logs")

    def test_environment_overrides_sectioned_secrets(self) -> None:
        config = load_config(environ={"JNPT_SCHEDULE_URL": "https://www.jnport.gov.in/from-env"},
                             secrets={"maritime": {"JNPT_SCHEDULE_URL": "https://www.jnport.gov.in/from-secret"}})
        self.assertEqual(config.sources["jnpt"].endpoint,
                         "https://www.jnport.gov.in/from-env")

    def test_config_reads_defaults_and_environment_overrides(self) -> None:
        config = load_config(environ={
            "MARITIME_SCRAPE_INTERVAL_SECONDS": "600",
            "CHENNAI_SCHEDULE_URL": "https://example.invalid/chennai",
            "AIS_API_URL": "https://ais.example.invalid/vessels",
            "AIS_API_TOKEN": "test-token",
        })
        self.assertEqual(config.interval_seconds, 600)
        self.assertTrue(config.sources["jnpt"].enabled)
        self.assertEqual(
            config.sources["chennai"].endpoint,
            "https://example.invalid/chennai",
        )
        self.assertEqual(config.ais_endpoint, "https://ais.example.invalid/vessels")
        self.assertEqual(config.ais_token, "test-token")

    def test_registry_includes_verified_paradip_source(self) -> None:
        config = load_config(environ={})
        self.assertEqual(config.sources["jnpt"].port_id, "jnpt")
        self.assertEqual(config.sources["chennai"].country, "India")
        self.assertIn("paradip", config.sources)
        self.assertTrue(config.sources["paradip"].configured)
        self.assertTrue(config.sources["paradip"].enabled)
        self.assertEqual(config.sources["paradip"].scraper_class, "ParadipScraper")

    def test_chennai_collection_is_disabled_until_official_source_is_verified(self) -> None:
        config = load_config(environ={})
        self.assertFalse(config.sources["chennai"].enabled)
        self.assertEqual(config.sources["chennai"].configuration_status,
                         "source_unverified")

    def test_scheduler_cli_process_starts_reports_status_and_stops(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = root / "sources.json"
            config_path.write_text(json.dumps({
                "interval_seconds": 30,
                "storage_dir": str(root),
                "log_dir": str(root / "logs"),
                "ports": {
                    "JNPT": {"url": ""},
                    "Chennai": {"url": ""},
                },
            }), encoding="utf-8")
            environment = {
                **os.environ,
                "MARITIME_SOURCE_CONFIG": str(config_path),
                "MARITIME_STORAGE_DIR": str(root),
                "MARITIME_LOG_DIR": str(root / "logs"),
            }
            project_root = Path(__file__).resolve().parents[1]
            process = subprocess.Popen(
                [sys.executable, "-m", "live_engine.scheduler"],
                cwd=project_root,
                env=environment,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                deadline = time.monotonic() + 5
                running = False
                while time.monotonic() < deadline:
                    status = subprocess.run(
                        [sys.executable, "-m", "live_engine.scheduler", "--status"],
                        cwd=project_root,
                        env=environment,
                        capture_output=True,
                        text=True,
                        timeout=5,
                        check=True,
                    )
                    running = json.loads(status.stdout)["running"]
                    if running:
                        break
                    time.sleep(0.05)
                self.assertTrue(running, "scheduler process did not acquire its lock")
                stopped = subprocess.run(
                    [sys.executable, "-m", "live_engine.scheduler", "--stop"],
                    cwd=project_root,
                    env=environment,
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=True,
                )
                self.assertIn("Stop requested", stopped.stdout)
                process.wait(timeout=5)
                self.assertEqual(process.returncode, 0)
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=5)

    def test_scheduler_persists_interval_across_restart(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = replace(make_config(root), interval_seconds=300)
            settings = root / "data" / "live_control" / "scheduler_settings.json"
            settings.parent.mkdir(parents=True)
            settings.write_text(json.dumps({"interval_seconds": 900}), encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                restarted = SchedulerService(config)
            self.assertEqual(restarted.config.interval_seconds, 900)

class LiveCollectorTests(unittest.TestCase):
    def setUp(self) -> None:
        SnapshotFileManager._instance = None
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.config = make_config(self.root)
        self.storage = SnapshotFileManager(base_dir=self.root)
        self.collector = LiveCollector(self.config, self.storage)

    def tearDown(self) -> None:
        SnapshotFileManager._instance = None
        self.temp_dir.cleanup()

    def test_failure_on_one_port_does_not_block_other_port_and_persists(self) -> None:
        with patch.dict(
            "live_engine.live_collector.SCRAPER_TYPES",
            {"jnpt": FakeScraper, "chennai": FakeScraper},
        ):
            results = self.collector.collect_all()
        self.assertEqual(results["jnpt"]["status"], "error")
        self.assertEqual(results["chennai"]["status"], "success")
        self.assertEqual(results["chennai"]["records_collected"], 1)
        history = self.storage.read_history()
        live_snapshots = [
            item for item in history
            if isinstance(item.get("source"), dict)
            and item["source"].get("kind") == "live"
        ]
        self.assertEqual(len(live_snapshots), 1)
        self.assertEqual(live_snapshots[0]["records"][0]["port"], "Chennai")
        checkpoint = self.storage.read_checkpoint()
        self.assertEqual(checkpoint["ports"]["jnpt"]["status"], "error")
        self.assertEqual(checkpoint["ports"]["chennai"]["status"], "success")

    def test_collection_uses_only_persisted_active_ports_and_keeps_history(self) -> None:
        self.collector.save_active_ports(["chennai"])
        scraper = MagicMock(side_effect=FakeScraper)
        with patch.dict("live_engine.live_collector.SCRAPER_TYPES", {
            "jnpt": scraper, "chennai": scraper,
        }):
            outcomes = self.collector.collect_all()
        self.assertNotIn("jnpt", outcomes)
        self.assertEqual(outcomes["chennai"]["status"], "success")
        self.collector.save_active_ports(["jnpt"])
        live = [snap for snap in self.storage.read_history()
                if isinstance(snap.get("source"), dict)
                and snap["source"].get("kind") == "live"]
        self.assertEqual(len(live), 1)
        self.assertEqual(live[0]["records"][0]["port"], "Chennai")

    def test_unselected_and_disabled_ports_are_not_collected(self) -> None:
        config = replace(self.config, sources={
            **self.config.sources,
            "paradip": PortSource(
                "Paradip", "Port", "https://example.invalid/paradip",
                enabled_for_collection=False,
            ),
        })
        collector = LiveCollector(config, self.storage)
        collector.save_active_ports(["chennai"])
        with patch("live_engine.live_collector.SCRAPER_TYPES", {
            "jnpt": MagicMock(), "chennai": MagicMock(side_effect=FakeScraper),
            "paradip": MagicMock(),
        }) as scraper_types:
            outcomes = collector.collect_all()
        self.assertEqual(set(outcomes), {"chennai", "ais"})
        self.assertNotIn("jnpt", outcomes)
        self.assertNotIn("paradip", outcomes)
        scraper_types["paradip"].assert_not_called()

    def test_chennai_parse_failure_does_not_interrupt_jnpt_collection(self) -> None:
        class ChennaiParseFailure(FakeScraper):
            def scrape(self):
                if self.terminal.port_name == "Chennai":
                    raise ScrapingError(
                        "Parsing failed for Chennai schedule: JavaScript application shell"
                    )
                return [{
                    "vessel_name": "LIVE JNPT TEST VESSEL",
                    "port": "JNPT",
                    "terminal_name": "Mock JNPT",
                    "berth": "B-1",
                }]

        with patch.dict(
            "live_engine.live_collector.SCRAPER_TYPES",
            {"jnpt": ChennaiParseFailure, "chennai": ChennaiParseFailure},
        ):
            results = self.collector.collect_all()
        self.assertEqual(results["jnpt"]["status"], "success")
        self.assertEqual(results["chennai"]["status"], "error")
        self.assertIn("Parsing failed for Chennai", results["chennai"]["message"])
        snapshots = [
            item for item in self.storage.read_history()
            if isinstance(item.get("source"), dict)
            and item["source"].get("kind") == "live"
        ]
        self.assertEqual(len(snapshots), 1)
        self.assertEqual(snapshots[0]["source"]["port"], "JNPT")

    def test_duplicate_business_observation_is_not_saved_twice(self) -> None:
        with patch.dict(
            "live_engine.live_collector.SCRAPER_TYPES",
            {"jnpt": FakeScraper, "chennai": FakeScraper},
        ):
            first = self.collector.collect_port("Chennai")
            second = self.collector.collect_port("Chennai")
        self.assertEqual(first["records_collected"], 1)
        self.assertEqual(second["records_collected"], 0)
        self.assertEqual(second["duplicates"], 1)
        snapshots = [
            item for item in self.storage.read_history()
            if isinstance(item.get("source"), dict)
            and item["source"].get("kind") == "live"
        ]
        self.assertEqual(len(snapshots), 1)

    def test_no_endpoint_is_reported_as_unconfigured(self) -> None:
        config = replace(self.config, sources={
            "chennai": PortSource("Chennai", "Port", None)
        })
        collector = LiveCollector(config, self.storage)
        result = collector.collect_port("Chennai")
        self.assertEqual(result["status"], "not_configured")
        self.assertEqual(result["records_collected"], 0)

    def test_per_port_status_recovers_from_checkpoint(self) -> None:
        self.storage.update_port_checkpoint("JNPT", {
            "status": "success",
            "last_success_at": "2026-12-03T01:00:00+00:00",
            "records_collected": 4,
        })
        recovered = self.collector.read_status()["jnpt"]
        self.assertTrue(recovered["status_recovered_from_checkpoint"])
        self.assertEqual(recovered["status"], "success")
        self.assertEqual(recovered["records_collected"], 4)

    def test_ais_collection_persists_separately_and_survives_port_failure(self) -> None:
        config = replace(
            self.config,
            ais_endpoint="https://ais.example.invalid/vessels",
            ais_token="mock-token",
        )
        collector = LiveCollector(config, self.storage)
        adapter = MagicMock()
        adapter.__enter__.return_value = adapter
        adapter.parse_metrics = {
            "rows_seen": 1, "valid_records": 1, "rejected_records": 0,
        }
        adapter.fetch.return_value = [{
            "vessel_name": "AIS Vessel", "port": "Port X",
            "imo": "IMO 9876543", "mmsi": "123456789", "draft": "10 m",
            "berth": None, "scheduled_arrival": None, "actual_arrival": None,
            "scheduled_departure": None, "actual_departure": None,
        }]
        with (
            patch.dict(
                "live_engine.live_collector.SCRAPER_TYPES",
                {"jnpt": FakeScraper, "chennai": FakeScraper},
            ),
            patch("live_engine.live_collector.AISDataAdapter", return_value=adapter) as factory,
        ):
            outcomes = collector.collect_all()
        self.assertEqual(outcomes["jnpt"]["status"], "error")
        self.assertEqual(outcomes["chennai"]["status"], "success")
        self.assertEqual(outcomes["ais"]["status"], "success")
        factory.assert_called_once_with(
            endpoint=config.ais_endpoint, token="mock-token", timeout=config.timeout_seconds,
            provider="generic",
        )
        ais_snapshots = [
            row for row in self.storage.read_history()
            if isinstance(row.get("source"), dict)
            and row["source"].get("kind") == "ais"
        ]
        self.assertEqual(len(ais_snapshots), 1)
        self.assertEqual(ais_snapshots[0]["records"][0]["imo"], "IMO 9876543")

    def test_ais_provider_failure_does_not_stop_port_schedule_collection(self) -> None:
        config = replace(self.config, ais_endpoint="https://ais.example.invalid/vessels")
        collector = LiveCollector(config, self.storage)
        adapter = MagicMock()
        adapter.__enter__.return_value = adapter
        adapter.parse_metrics = {
            "rows_seen": 0, "valid_records": 0, "rejected_records": 0,
        }
        adapter.fetch.side_effect = TimeoutError("provider timed out")
        with (
            patch.dict(
                "live_engine.live_collector.SCRAPER_TYPES",
                {"jnpt": FakeScraper, "chennai": FakeScraper},
            ),
            patch("live_engine.live_collector.AISDataAdapter", return_value=adapter),
        ):
            outcomes = collector.collect_all()
        self.assertEqual(outcomes["ais"]["status"], "error")
        self.assertEqual(outcomes["chennai"]["status"], "success")

    def test_crawl_counters_export_to_json_for_reporting(self) -> None:
        self.collector._write_status("JNPT", {
            "port": "JNPT", "status": "success",
            "attempted_requests": 4, "successful_requests": 3,
            "last_attempt_at": "2026-12-03T00:00:00Z",
            "last_success_at": "2026-12-03T00:00:01Z",
        })
        export_path = self.root / "reports" / "crawl.json"
        self.collector.export_crawl_metrics(export_path)
        payload = json.loads(export_path.read_text(encoding="utf-8"))
        jnpt = next(row for row in payload["ports"] if row["port"] == "JNPT")
        self.assertEqual(jnpt["successful_fetches"], 3)
        self.assertEqual(jnpt["total_http_attempts"], 4)
        self.assertEqual(jnpt["crawl_success_rate_percent"], 75.0)

    def test_ais_worker_runs_repeatedly_independent_of_port_workers(self) -> None:
        service = SchedulerService(replace(self.config, interval_seconds=0.02))
        calls: list[str] = []

        def collect_ais():
            calls.append("ais")
            return {"status": "success"}

        service.collector.collect_ais = collect_ais
        thread = __import__("threading").Thread(
            target=service._run_ais, daemon=True
        )
        thread.start()
        deadline = time.monotonic() + 1
        while len(calls) < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        service._stop_event.set()
        thread.join(timeout=1)
        self.assertFalse(thread.is_alive())
        self.assertGreaterEqual(len(calls), 2)

    def test_scheduler_single_instance_and_graceful_stop_request(self) -> None:
        service = SchedulerService(self.config)
        second = SchedulerService(self.config)
        try:
            self.assertTrue(service.acquire_singleton_lock())
            self.assertFalse(second.acquire_singleton_lock())
            self.assertTrue(service.status()["running"])
            self.assertTrue(service.request_stop())
            self.assertTrue(service.stop_file.exists())
        finally:
            if service._lock_file:
                import fcntl
                fcntl.flock(service._lock_file.fileno(), fcntl.LOCK_UN)
                service._lock_file.close()
                service._lock_file = None

    def test_scheduler_runtime_lists_only_persisted_active_ports(self) -> None:
        service = SchedulerService(self.config)
        service.collector.save_active_ports(["chennai"])
        self.assertTrue(service.acquire_singleton_lock())
        try:
            runtime = json.loads(service.runtime_path.read_text(encoding="utf-8"))
            self.assertEqual(runtime["enabled_ports"], ["chennai"])
        finally:
            if service._lock_file is not None:
                import fcntl
                fcntl.flock(service._lock_file.fileno(), fcntl.LOCK_UN)
                service._lock_file.close()
                service._lock_file = None

    def test_scheduler_starts_only_selected_port_worker(self) -> None:
        service = SchedulerService(self.config)
        service.collector.save_active_ports(["jnpt"])
        started = []

        class Worker:
            def __init__(self, *, target, args=(), name="", daemon=None):
                self.target, self.args, self.name = target, args, name
            def start(self):
                started.append((self.name, self.args))
            def join(self):
                return None

        with patch("live_engine.scheduler.configure_logging"), \
             patch("live_engine.scheduler.signal.signal"), \
             patch("live_engine.scheduler.Thread", Worker), \
             patch.object(service._stop_event, "wait", return_value=True):
            service.run()
        self.assertEqual(started, [("scrape-jnpt", ("JNPT",))])

    def test_port_worker_repeats_and_stops_without_overlapping(self) -> None:
        service = SchedulerService(replace(self.config, interval_seconds=0.02))
        calls = []

        def collect(port):
            calls.append(port)
            return {"status": "success"}

        service.collector.collect_port = collect
        thread = __import__("threading").Thread(
            target=service._run_port, args=("Chennai",), daemon=True
        )
        thread.start()
        deadline = time.monotonic() + 1
        while len(calls) < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        service._stop_event.set()
        thread.join(timeout=1)
        self.assertFalse(thread.is_alive())
        self.assertGreaterEqual(len(calls), 2)
        self.assertEqual(set(calls), {"Chennai"})


if __name__ == "__main__":
    unittest.main()

