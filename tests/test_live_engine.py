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
from unittest.mock import patch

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
    def test_config_reads_defaults_and_environment_overrides(self) -> None:
        config = load_config(environ={
            "MARITIME_SCRAPE_INTERVAL_SECONDS": "600",
            "CHENNAI_SCHEDULE_URL": "https://example.invalid/chennai",
        })
        self.assertEqual(config.interval_seconds, 600)
        self.assertTrue(config.sources["jnpt"].enabled)
        self.assertEqual(
            config.sources["chennai"].endpoint,
            "https://example.invalid/chennai",
        )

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

