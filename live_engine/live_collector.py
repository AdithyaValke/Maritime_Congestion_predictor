"""Collect, validate, deduplicate, persist, and report per-port live snapshots."""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

from exceptions import ScrapingError, StorageError
from live_engine.config import LiveConfig, PortSource, load_config
from models.port_terminal import PortTerminal
from scrapers.port_scraper import ChennaiScraper, JNPTScraper
from storage.file_manager import SnapshotFileManager


logger = logging.getLogger(__name__)
SCRAPER_TYPES = {"jnpt": JNPTScraper, "chennai": ChennaiScraper}


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


class LiveCollector:
    """Run independently callable live collections for configured ports."""

    def __init__(
        self,
        config: LiveConfig | None = None,
        storage: SnapshotFileManager | None = None,
    ) -> None:
        self.config = config or load_config()
        self.storage = storage or SnapshotFileManager(base_dir=self.config.storage_dir)
        self.status_dir = self.storage.data_dir / "live_status"
        self.lock_dir = self.storage.data_dir / "live_locks"
        self.status_dir.mkdir(parents=True, exist_ok=True)
        self.lock_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _key(port: str) -> str:
        return "".join(
            char.lower() if char.isalnum() else "_" for char in port
        ).strip("_")

    @contextmanager
    def _port_lock(self, port: str) -> Iterator[None]:
        """Prevent scheduled and manual crawls from overlapping per port."""
        path = self.lock_dir / f"{self._key(port)}.lock"
        with path.open("a+b") as lock_file:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ScrapingError(f"A {port} scrape is already running") from exc
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _record_identity(record: Mapping[str, Any]) -> str:
        """Fingerprint business fields while ignoring per-fetch metadata."""
        ignored = {"scraped_at", "source_url", "snapshot_id"}
        payload = {
            key: value for key, value in record.items()
            if key not in ignored
        }
        encoded = json.dumps(
            payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _existing_identities(self, port: str) -> set[str]:
        identities: set[str] = set()
        for snapshot in self.storage.read_history():
            source = snapshot.get("source")
            if not isinstance(source, dict) or source.get("kind") != "live":
                continue
            for record in snapshot.get("records", []):
                if str(record.get("port", "")).casefold() == port.casefold():
                    identities.add(self._record_identity(record))
        return identities

    def _status_path(self, port: str) -> Path:
        return self.status_dir / f"{self._key(port)}.json"

    def _write_status(self, port: str, status: Mapping[str, Any]) -> None:
        path = self._status_path(port)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent,
                prefix=f".{path.name}.", suffix=".tmp", delete=False,
            ) as file:
                temporary = Path(file.name)
                json.dump(dict(status), file, indent=2, ensure_ascii=False)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, path)
        except OSError as exc:
            if temporary:
                temporary.unlink(missing_ok=True)
            logger.exception("Could not persist live status for %s", port)
            raise StorageError(f"Could not persist {port} live status: {exc}") from exc

    def read_status(self) -> dict[str, dict[str, Any]]:
        """Read per-port states, distinguishing missing config from no activity."""
        result: dict[str, dict[str, Any]] = {}
        checkpoint = self.storage.read_checkpoint() or {}
        checkpoint_ports = checkpoint.get("ports", {})
        if not isinstance(checkpoint_ports, dict):
            checkpoint_ports = {}
        for key, source in self.config.sources.items():
            path = self._status_path(source.port)
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    result[key] = payload
                    continue
            except (OSError, json.JSONDecodeError):
                pass
            recovered = checkpoint_ports.get(key)
            if isinstance(recovered, dict):
                result[key] = {
                    **recovered,
                    "port": source.port,
                    "status_recovered_from_checkpoint": True,
                }
                continue
            result[key] = {
                "port": source.port,
                "status": "not_configured" if not source.enabled else "idle",
                "source_url": source.endpoint,
                "last_success_at": None,
                "next_scheduled_at": None,
                "records_collected": 0,
                "failed_requests": 0,
                "message": (
                    "No public HTML schedule URL is configured"
                    if not source.enabled else "No scrape has run yet"
                ),
            }
        return result

    def set_next_scheduled(self, port: str, timestamp: str | None) -> None:
        """Update the next planned run while preserving current port status."""
        source = self.config.sources[port.casefold()]
        state = self.read_status().get(port.casefold(), {})
        state.update({"port": source.port, "next_scheduled_at": timestamp})
        self._write_status(source.port, state)

    def collect_port(self, port: str) -> dict[str, Any]:
        """Collect one port without affecting the other port's schedule/state."""
        key = port.casefold()
        if key not in self.config.sources:
            raise ValueError(f"Unsupported port {port!r}; expected JNPT or Chennai")
        source = self.config.sources[key]
        previous = self.read_status().get(key, {})
        started_at = utc_now()
        started = time.perf_counter()
        metrics: dict[str, Any] = {
            "attempted_requests": 0, "successful_requests": 0,
            "failed_requests": 0, "crawl_success_rate": 0.0,
        }
        parse_metrics = {"rows_seen": 0, "valid_records": 0, "rejected_records": 0}
        snapshot_id: str | None = None

        def finish(status: str, *, message: str | None = None,
                   records_collected: int = 0, duplicates: int = 0) -> dict[str, Any]:
            state = {
                **previous,
                "port": source.port,
                "status": status,
                "source_url": source.endpoint,
                "last_attempt_at": started_at,
                "last_success_at": (
                    utc_now()
                    if status == "success"
                    else previous.get("last_success_at")
                ),
                "next_scheduled_at": previous.get("next_scheduled_at"),
                "records_collected": records_collected,
                "valid_records": parse_metrics["valid_records"],
                "rejected_records": parse_metrics["rejected_records"],
                "duplicates": duplicates,
                "failed_requests": metrics["failed_requests"],
                "attempted_requests": metrics["attempted_requests"],
                "successful_requests": metrics["successful_requests"],
                "crawl_success_rate": metrics["crawl_success_rate"],
                "duration_seconds": round(time.perf_counter() - started, 3),
                "snapshot_id": snapshot_id,
                "message": message,
            }
            self._write_status(source.port, state)
            self.storage.update_port_checkpoint(source.port, state)
            logger.info(
                "live_collection_finished",
                extra={
                    "port": source.port, "status": status,
                    "source_url": source.endpoint,
                    "records_extracted": parse_metrics["rows_seen"],
                    "records_valid": parse_metrics["valid_records"],
                    "records_rejected": parse_metrics["rejected_records"],
                    "duplicates": duplicates,
                    "duration_seconds": state["duration_seconds"],
                    "error": message,
                },
            )
            return state

        logger.info(
            "live_collection_started",
            extra={"port": source.port, "source_url": source.endpoint},
        )
        if not source.enabled:
            return finish(
                "not_configured",
                message="No public HTML schedule URL is configured",
            )

        try:
            with self._port_lock(source.port):
                terminal = PortTerminal(
                    source.port, source.terminal_name,
                    source.berth_capacity, source.endpoint,
                )
                scraper_type = SCRAPER_TYPES[key]
                scraper = scraper_type(
                    terminal=terminal,
                    timeout=self.config.timeout_seconds,
                    max_retries=self.config.retry_count,
                    backoff_factor=self.config.retry_delay_seconds,
                    min_request_interval=self.config.min_request_interval_seconds,
                    user_agent=self.config.user_agent,
                    source_timezone=source.timezone,
                )
                try:
                    with scraper:
                        records = scraper.scrape()
                finally:
                    metrics.update(scraper.request_metrics)
                    parse_metrics.update(scraper.parse_metrics)
                existing = self._existing_identities(source.port)
                fresh: list[dict[str, Any]] = []
                seen = set(existing)
                duplicates = 0
                for record in records:
                    identity = self._record_identity(record)
                    if identity in seen:
                        duplicates += 1
                    else:
                        seen.add(identity)
                        fresh.append(record)
                if fresh:
                    metadata = self.storage.save_snapshot(
                        fresh,
                        source={
                            "kind": "live",
                            "port": source.port,
                            "url": source.endpoint,
                            "collected_at": started_at,
                        },
                        checkpoint={"port": key, "last_success_at": started_at},
                    )
                    snapshot_id = metadata.stem.removeprefix("snapshot_")
                return finish(
                    "success", records_collected=len(fresh), duplicates=duplicates
                )
        except Exception as exc:
            logger.exception(
                "live_collection_failed",
                extra={"port": source.port, "source_url": source.endpoint},
            )
            return finish("error", message=str(exc))

    def collect_all(self) -> dict[str, dict[str, Any]]:
        """Attempt both ports independently so one failure never blocks the other."""
        outcomes: dict[str, dict[str, Any]] = {}
        for key, source in self.config.sources.items():
            try:
                outcomes[key] = self.collect_port(source.port)
            except Exception as exc:
                logger.exception(
                    "live_port_failure_isolated",
                    extra={"port": source.port, "source_url": source.endpoint},
                )
                outcomes[key] = {
                    "port": source.port,
                    "status": "error",
                    "message": str(exc),
                    "last_success_at": None,
                }
        return outcomes

