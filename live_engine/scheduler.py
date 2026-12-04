"""Independent lightweight process for periodic JNPT and Chennai collection.

Run ``python -m live_engine.scheduler`` to start it in the foreground. The
Streamlit dashboard launches the same module as a detached process and controls
it through small files under ``data/live_control``.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import fcntl
import json
import logging
import os
import signal
import sys
from datetime import datetime, timedelta, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from threading import Event, Thread
from typing import Any

from live_engine.config import LiveConfig, load_config
from live_engine.live_collector import LiveCollector
from storage.file_manager import SnapshotFileManager


logger = logging.getLogger("maritime.live")


class JsonFormatter(logging.Formatter):
    """Format log records as one structured JSON object per line."""

    EXTRA_FIELDS = (
        "event", "port", "source_url", "status", "records_extracted",
        "records_valid", "records_rejected", "duplicates", "duration_seconds",
        "error", "snapshot_id", "http_status", "request_attempt",
    )

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created, timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in self.EXTRA_FIELDS:
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(config: LiveConfig) -> None:
    """Configure structured console and rotating file logs."""
    config.log_dir.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = JsonFormatter()
    for handler in (
        logging.StreamHandler(sys.stdout),
        RotatingFileHandler(
            config.log_dir / "live_scraping.jsonl",
            maxBytes=5_000_000,
            backupCount=5,
            encoding="utf-8",
        ),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.propagate = False


class SchedulerService:
    """Manage per-port interval jobs and graceful scheduler lifecycle."""

    def __init__(self, config: LiveConfig | None = None) -> None:
        self.config = config or load_config()
        settings_path = self.config.storage_dir / "data" / "live_control" / "scheduler_settings.json"
        try:
            settings = json.loads(settings_path.read_text(encoding="utf-8"))
            if "MARITIME_SCRAPE_INTERVAL_SECONDS" not in os.environ:
                interval = int(settings.get("interval_seconds", self.config.interval_seconds))
                if interval >= 30:
                    self.config = replace(self.config, interval_seconds=interval)
        except (OSError, ValueError, json.JSONDecodeError, TypeError):
            pass
        self.storage = SnapshotFileManager(base_dir=self.config.storage_dir)
        self.collector = LiveCollector(self.config, self.storage)
        self.control_dir = self.storage.data_dir / "live_control"
        self.control_dir.mkdir(parents=True, exist_ok=True)
        self.stop_file = self.control_dir / "stop.request"
        self.lock_path = self.control_dir / "scheduler.lock"
        self.runtime_path = self.control_dir / "scheduler_status.json"
        self._lock_file = None
        self._stop_event = Event()
        self._workers: list[Thread] = []

    def acquire_singleton_lock(self) -> bool:
        """Keep an OS advisory lock for process lifetime; reject duplicates."""
        self._lock_file = self.lock_path.open("a+")
        try:
            fcntl.flock(
                self._lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB
            )
        except BlockingIOError:
            self._lock_file.close()
            self._lock_file = None
            logger.warning("scheduler_already_running")
            return False
        self._lock_file.seek(0)
        self._lock_file.truncate()
        self._lock_file.write(str(os.getpid()))
        self._lock_file.flush()
        self.runtime_path.write_text(json.dumps({
            "pid": os.getpid(),
            "started_at": utc_iso_now(),
            "interval_seconds": self.config.interval_seconds,
            "enabled_ports": [
                str(self.config.sources[key].port_id or key)
                for key in self.collector.read_active_ports()
            ],
            "ais_enabled": self.collector.ais_enabled,
        }, indent=2), encoding="utf-8")
        self.stop_file.unlink(missing_ok=True)
        return True

    def _run_port(self, port: str) -> None:
        """Collect repeatedly in a dedicated, non-overlapping port worker."""
        while not self._stop_event.is_set():
            try:
                result = self.collector.collect_port(port)
            except Exception as exc:
                logger.exception(
                    "scheduled_port_worker_error", extra={"port": port}
                )
                result = {"status": "error", "message": str(exc)}
            next_run = datetime.now(timezone.utc) + timedelta(
                seconds=self.config.interval_seconds
            )
            self.collector.set_next_scheduled(port, next_run.isoformat())
            logger.info(
                "scheduled_port_job_completed",
                extra={"port": port, "status": result.get("status")},
            )
            if self._stop_event.wait(self.config.interval_seconds):
                return

    def _run_ais(self) -> None:
        """Run AIS on its own worker so provider outages cannot block ports."""
        while not self._stop_event.is_set():
            try:
                result = self.collector.collect_ais()
            except Exception as exc:
                logger.exception("scheduled_ais_worker_error")
                result = {"status": "error", "message": str(exc)}
            next_run = datetime.now(timezone.utc) + timedelta(
                seconds=self.config.interval_seconds
            )
            self.collector.set_ais_next_scheduled(next_run.isoformat())
            logger.info(
                "scheduled_ais_job_completed",
                extra={"port": "AIS", "status": result.get("status")},
            )
            if self._stop_event.wait(self.config.interval_seconds):
                return

    def _install_signal_handlers(self) -> None:
        def request_shutdown(_signum: int, _frame: Any) -> None:
            logger.info("scheduler_shutdown_requested")
            self._stop_event.set()

        signal.signal(signal.SIGTERM, request_shutdown)
        signal.signal(signal.SIGINT, request_shutdown)

    def run(self) -> None:
        """Start per-port jobs and remain alive until shutdown is requested."""
        configure_logging(self.config)
        if not self.acquire_singleton_lock():
            return
        recovered = self.storage.recover_last_successful_crawl()
        logger.info(
            "scheduler_recovery_checked",
            extra={"snapshot_id": recovered.get("snapshot_id") if recovered else None},
        )
        self._install_signal_handlers()
        now = datetime.now(timezone.utc)
        active_ports = set(self.collector.read_active_ports())
        for key, source in self.config.sources.items():
            if not source.enabled or key not in active_ports:
                self.collector.set_next_scheduled(source.port, None)
                continue
            self.collector.set_next_scheduled(source.port, now.isoformat())
            self._workers.append(Thread(
                target=self._run_port,
                args=(source.port,),
                name=f"scrape-{self.collector._key(source.port)}",
                daemon=False,
            ))
        if self.collector.ais_enabled:
            self.collector.set_ais_next_scheduled(now.isoformat())
            self._workers.append(Thread(
                target=self._run_ais,
                name="scrape-ais",
                daemon=False,
            ))
        else:
            self.collector.set_ais_next_scheduled(None)
        for worker in self._workers:
            worker.start()
        logger.info(
            "scheduler_started",
            extra={
                "event": "scheduler_started",
                "interval_seconds": self.config.interval_seconds,
            },
        )
        try:
            while not self._stop_event.wait(1):
                if self.stop_file.exists():
                    logger.info("scheduler_stop_file_received")
                    break
        finally:
            self._stop_event.set()
            for worker in self._workers:
                worker.join()
            self.stop_file.unlink(missing_ok=True)
            if self._lock_file is not None:
                fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_UN)
                self._lock_file.close()
                self._lock_file = None
            logger.info("scheduler_stopped")

    def status(self) -> dict[str, Any]:
        """Return scheduler lock state and the latest per-port collector states."""
        active = False
        pid: int | None = None
        if self.lock_path.exists():
            with self.lock_path.open("a+") as lock_file:
                lock_file.seek(0)
                try:
                    fcntl.flock(
                        lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB
                    )
                except BlockingIOError:
                    active = True
                    try:
                        pid = int(lock_file.read().strip())
                    except ValueError:
                        pid = None
                else:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        runtime: dict[str, Any] = {}
        try:
            loaded = json.loads(self.runtime_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                runtime = loaded
        except (OSError, json.JSONDecodeError):
            pass
        return {
            "running": active,
            "pid": pid if active else None,
            "interval_seconds": runtime.get(
                "interval_seconds", self.config.interval_seconds
            ),
            "started_at": runtime.get("started_at"),
            "ports": self.collector.read_status(),
            "ais": self.collector.read_ais_status(),
        }

    def request_stop(self) -> bool:
        """Request graceful stop through an atomic control-file update."""
        state = self.status()
        if not state["running"]:
            return False
        self.stop_file.write_text(utc_iso_now(), encoding="utf-8")
        return True


def utc_iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--once", action="store_true", help="collect each configured port once"
    )
    parser.add_argument(
        "--status", action="store_true", help="print scheduler and port status"
    )
    parser.add_argument(
        "--export-crawl-metrics",
        metavar="PATH",
        help="export persisted per-port crawl counters as JSON without scraping",
    )
    parser.add_argument(
        "--stop", action="store_true", help="request graceful stop"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    service = SchedulerService()
    if args.status:
        print(json.dumps(service.status(), indent=2, ensure_ascii=False))
        return 0
    if args.export_crawl_metrics:
        path = service.collector.export_crawl_metrics(args.export_crawl_metrics)
        print(f"Crawl counters exported to {path}")
        return 0
    if args.stop:
        message = (
            "Stop requested" if service.request_stop()
            else "Scheduler is not running"
        )
        print(message)
        return 0
    if args.once:
        configure_logging(service.config)
        print(json.dumps(service.collector.collect_all(), indent=2, ensure_ascii=False))
        return 0
    service.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

