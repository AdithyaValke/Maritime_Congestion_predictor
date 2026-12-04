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

from ais.adapter import AISDataAdapter
from exceptions import ScrapingError, StorageError
from live_engine.config import LiveConfig, PortSource, load_config
from models.port_terminal import PortTerminal
from scrapers.port_scraper import ChennaiScraper, JNPTScraper
from scrapers.paradip_scraper import ParadipScraper
from storage.file_manager import SnapshotFileManager


logger = logging.getLogger(__name__)
SCRAPER_TYPES = {"jnpt": JNPTScraper, "chennai": ChennaiScraper,
                 "paradip": ParadipScraper}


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

    def _source_key(self, port: str) -> str:
        candidate = port.casefold()
        if candidate in self.config.sources:
            return candidate
        for key, source in self.config.sources.items():
            if candidate in {source.port.casefold(), str(source.port_id).casefold()}:
                return key
        raise ValueError(f"Port {port!r} is not registered")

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

    @property
    def active_ports_path(self) -> Path:
        return self.storage.data_dir / "live_control" / "active_ports.json"

    def read_active_ports(self) -> list[str]:
        """Read persisted active port IDs; default to all configured ports."""
        try:
            data = json.loads(self.active_ports_path.read_text(encoding="utf-8"))
            values = data.get("active_ports", []) if isinstance(data, dict) else []
            ids = {str(value).casefold() for value in values}
            return [key for key, source in self.config.sources.items()
                    if source.enabled and (key.casefold() in ids or
                                           str(source.port_id).casefold() in ids)]
        except (OSError, json.JSONDecodeError, TypeError):
            return [key for key, source in self.config.sources.items() if source.enabled]

    def save_active_ports(self, port_ids: list[str]) -> list[str]:
        """Persist a validated selection of configured port IDs atomically."""
        requested = {str(value).casefold() for value in port_ids}
        selected = [key for key, source in self.config.sources.items()
                    if source.enabled and (key.casefold() in requested or
                                           str(source.port_id).casefold() in requested)]
        path = self.active_ports_path
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"active_ports": [
            str(self.config.sources[key].port_id or key) for key in selected
        ]}, indent=2), encoding="utf-8")
        os.replace(temporary, path)
        return selected

    @property
    def ais_enabled(self) -> bool:
        """Whether an AIS endpoint is configured; credentials remain optional."""
        return bool(self.config.ais_endpoint)

    def read_ais_status(self) -> dict[str, Any]:
        """Return last AIS collection status without mixing it with port status."""
        try:
            state = json.loads(self._status_path("AIS").read_text(encoding="utf-8"))
            if isinstance(state, dict):
                return state
        except (OSError, json.JSONDecodeError):
            pass
        return {
            "source": "AIS",
            "status": "idle" if self.ais_enabled else "not_configured",
            "source_url": self.config.ais_endpoint,
            "last_success_at": None,
            "next_scheduled_at": None,
            "records_collected": 0,
            "message": None if self.ais_enabled else "AIS_API_URL is not configured",
        }

    def set_ais_next_scheduled(self, timestamp: str | None) -> None:
        """Persist the next AIS run separately from port schedule states."""
        state = self.read_ais_status()
        state["next_scheduled_at"] = timestamp
        self._write_status("AIS", state)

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
                    if not source.enabled:
                        result[key] = {
                            **payload, "status": "not_configured",
                            "source_url": source.endpoint,
                            "next_scheduled_at": None,
                            "message": f"Collection disabled ({source.configuration_status})",
                        }
                    elif (payload.get("status") == "not_configured" or
                          (payload.get("source_url") is not None and
                           payload.get("source_url") != source.endpoint)):
                        result[key] = {
                            **payload, "status": "idle",
                            "source_url": source.endpoint,
                            "next_scheduled_at": None,
                            "message": "Configured source has not been collected yet",
                        }
                    else:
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
                if not source.enabled:
                    result[key].update(status="not_configured", source_url=source.endpoint,
                                       next_scheduled_at=None,
                                       message=f"Collection disabled ({source.configuration_status})")
                elif (recovered.get("status") == "not_configured" or
                      (recovered.get("source_url") is not None and
                       recovered.get("source_url") != source.endpoint)):
                    result[key].update(status="idle", source_url=source.endpoint,
                                       next_scheduled_at=None,
                                       message="Configured source has not been collected yet")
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
        key = self._source_key(port)
        source = self.config.sources[key]
        state = self.read_status().get(key, {})
        state.update({"port": source.port, "next_scheduled_at": timestamp})
        self._write_status(source.port, state)

    def collect_port(self, port: str) -> dict[str, Any]:
        """Collect one port without affecting the other port's schedule/state."""
        key = self._source_key(port)
        source = self.config.sources[key]
        previous = self.read_status().get(key, {})
        started_at = utc_now()
        started = time.perf_counter()
        metrics: dict[str, Any] = {
            "attempted_requests": 0, "successful_requests": 0,
            "failed_requests": 0, "crawl_success_rate": 0.0,
        }
        parse_metrics = {"rows_seen": 0, "valid_records": 0, "rejected_records": 0}
        source_failures: dict[str, str] = {}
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
                "source_failures": source_failures,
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
                scraper_type = SCRAPER_TYPES.get(key)
                if scraper_type is None:
                    return finish("not_configured", message="No scraper is registered for this port")
                scraper = scraper_type(
                    terminal=terminal,
                    timeout=self.config.timeout_seconds,
                    max_retries=self.config.retry_count,
                    backoff_factor=self.config.retry_delay_seconds,
                    min_request_interval=self.config.min_request_interval_seconds,
                    user_agent=self.config.user_agent,
                    source_timezone=source.timezone,
                    **({"status_report_endpoint": source.status_report_endpoint}
                       if key == "jnpt" else {}),
                    **({"known_report_urls": {
                        row.get("source_url") for snapshot in self.storage.read_history()
                        if isinstance(snapshot.get("source"), dict)
                        and snapshot["source"].get("kind") == "live"
                        for row in snapshot.get("records", [])
                        if row.get("port") == source.port
                    }} if key == "paradip" else {}),
                )
                try:
                    with scraper:
                        records = scraper.scrape()
                finally:
                    metrics.update(scraper.request_metrics)
                    parse_metrics.update(scraper.parse_metrics)
                    optional_error = getattr(scraper, "status_report_error", None)
                    if optional_error:
                        source_failures["JNPA Daily Status Report"] = optional_error
                existing = self._existing_identities(source.port)
                fresh: list[dict[str, Any]] = []
                seen = set(existing)
                duplicates = 0
                for record in records:
                    record.setdefault("source_name", source.terminal_name)
                    record.setdefault("source_url", source.endpoint)
                    record.setdefault("scraped_at", started_at)
                    record.setdefault("observation_type", "scheduled")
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
        """Collect each configured source independently, including AIS if set."""
        outcomes: dict[str, dict[str, Any]] = {}
        active = set(self.read_active_ports())
        for key, source in self.config.sources.items():
            if key not in active:
                continue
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
        try:
            outcomes["ais"] = self.collect_ais()
        except Exception as exc:
            logger.exception("live_ais_failure_isolated")
            outcomes["ais"] = {
                "source": "AIS", "status": "error", "message": str(exc),
                "last_success_at": None,
            }
        return outcomes

    def collect_ais(self) -> dict[str, Any]:
        """Fetch and persist AIS independently of configured port scrapers."""
        previous = self.read_ais_status()
        started_at = utc_now()
        started = time.perf_counter()
        if not self.ais_enabled:
            state = {
                **previous,
                "source": "AIS",
                "status": "not_configured",
                "source_url": None,
                "last_attempt_at": started_at,
                "records_collected": 0,
                "message": "AIS_API_URL is not configured",
            }
            self._write_status("AIS", state)
            return state

        parsed = {"rows_seen": 0, "valid_records": 0, "rejected_records": 0}
        snapshot_id: str | None = None
        message: str | None = None
        try:
            with self._port_lock("AIS"):
                adapter = AISDataAdapter(
                    endpoint=self.config.ais_endpoint,
                    token=self.config.ais_token,
                    timeout=self.config.timeout_seconds,
                    provider=self.config.ais_provider,
                )
                try:
                    with adapter:
                        records = adapter.fetch()
                        collected_at = utc_now()
                        for record in records:
                            record.update({
                                "source_name": f"AIS ({self.config.ais_provider})",
                                "source_url": self.config.ais_endpoint,
                                "scraped_at": collected_at,
                                "observation_type": "estimated",
                                "event_timestamp": record.get("estimated_arrival"),
                                "field_observation_types": {
                                    key: ("actual" if key == "actual_departure" else
                                          "estimated" if key in {"estimated_arrival", "scheduled_arrival"} else
                                          "observed")
                                    for key, value in record.items() if value is not None
                                    and key in {"current_position", "speed_knots", "course_degrees",
                                                "navigation_status", "draft", "destination",
                                                "estimated_arrival", "scheduled_arrival", "actual_departure"}
                                },
                            })
                finally:
                    parsed.update(adapter.parse_metrics)
                metadata = self.storage.save_snapshot(
                    records,
                    source={
                        "kind": "ais",
                        "name": f"AIS ({self.config.ais_provider})",
                        "provider": self.config.ais_provider,
                        "url": self.config.ais_endpoint,
                        "collected_at": started_at,
                    },
                    checkpoint={"source": "ais", "last_success_at": started_at},
                )
                snapshot_id = metadata.stem.removeprefix("snapshot_")
            status = "partial" if parsed["rejected_records"] else "success"
            message = (
                f"Skipped {parsed['rejected_records']} invalid AIS records"
                if parsed["rejected_records"] else None
            )
        except Exception as exc:
            logger.exception(
                "live_ais_collection_failed",
                extra={"source_url": self.config.ais_endpoint},
            )
            status = "error"
            message = str(exc)

        state = {
            **previous,
            "source": "AIS",
            "status": status,
            "source_url": self.config.ais_endpoint,
            "last_attempt_at": started_at,
            "last_success_at": (
                utc_now() if status in {"success", "partial"}
                else previous.get("last_success_at")
            ),
            "next_scheduled_at": previous.get("next_scheduled_at"),
            "records_collected": parsed["valid_records"],
            "rows_seen": parsed["rows_seen"],
            "valid_records": parsed["valid_records"],
            "rejected_records": parsed["rejected_records"],
            "snapshot_id": snapshot_id,
            "duration_seconds": round(time.perf_counter() - started, 3),
            "message": message,
        }
        self._write_status("AIS", state)
        logger.info(
            "live_ais_collection_finished",
            extra={
                "source_url": self.config.ais_endpoint,
                "status": status,
                "records_extracted": parsed["rows_seen"],
                "records_valid": parsed["valid_records"],
                "records_rejected": parsed["rejected_records"],
                "snapshot_id": snapshot_id,
                "error": message,
            },
        )
        return state

    def export_crawl_metrics(self, output_path: str | Path) -> Path:
        """Export per-port HTTP counters as JSON for a crawl-rate report."""
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        statuses = self.read_status()
        ports: list[dict[str, Any]] = []
        for key, source in self.config.sources.items():
            state = statuses.get(key, {})
            attempts = int(state.get("attempted_requests", 0))
            successes = int(state.get("successful_requests", 0))
            ports.append({
                "port": source.port,
                "source_url": source.endpoint,
                "status": state.get("status", "idle"),
                "last_attempt_at": state.get("last_attempt_at"),
                "last_success_at": state.get("last_success_at"),
                "successful_fetches": successes,
                "total_http_attempts": attempts,
                "crawl_success_rate_percent": (
                    successes / attempts * 100 if attempts else None
                ),
                "counter_scope": "includes robots.txt fetches and retry attempts",
            })
        payload = {
            "exported_at": utc_now(),
            "evidence_type": "persisted runtime collector counters; verify source run",
            "formula": "successful_fetches / total_http_attempts * 100",
            "ports": ports,
        }
        temporary = destination.with_name(f".{destination.name}.tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        os.replace(temporary, destination)
        return destination

