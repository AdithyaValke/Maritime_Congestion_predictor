"""Atomic JSON and partitioned Parquet snapshot storage."""

import hashlib
import importlib
import json
import logging
import os
import fcntl
import re
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Iterable, Mapping
from urllib.parse import quote
from uuid import uuid4

import pandas as pd

from exceptions import StorageError
from models.vessel import Vessel


logger = logging.getLogger(__name__)


class SnapshotFileManager:
    """Singleton manager for raw snapshots, processed records and recovery.

    Raw input is retained in ``data/history``. Processed records use
    ``data/processed/port=<port>/year=<year>/month=<month>`` when PyArrow is
    available. If it is unavailable, ``parquet_fallback="json"`` writes an
    explicitly labeled JSON artifact; ``"error"`` raises :class:`StorageError`.
    """

    _instance: "SnapshotFileManager | None" = None
    _instance_lock = Lock()

    def __new__(
        cls,
        base_dir: str | Path | None = None,
        parquet_fallback: str = "json",
    ) -> "SnapshotFileManager":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
        return cls._instance

    def __init__(
        self,
        base_dir: str | Path | None = None,
        parquet_fallback: str = "json",
    ) -> None:
        if self._initialized:
            return
        if parquet_fallback not in {"json", "error"}:
            raise ValueError("parquet_fallback must be 'json' or 'error'")
        self.base_dir = (
            Path(base_dir)
            if base_dir is not None
            else Path(__file__).resolve().parent.parent
        )
        self.data_dir = self.base_dir / "data"
        self.history_dir = self.data_dir / "history"
        self.processed_dir = self.data_dir / "processed"
        self.manifest_path = self.data_dir / "manifest.json"
        self.checkpoint_path = self.data_dir / "checkpoint.json"
        self.lock_path = self.data_dir / ".storage.lock"
        self.parquet_fallback = parquet_fallback
        self._io_lock = Lock()
        try:
            self.history_dir.mkdir(parents=True, exist_ok=True)
            self.processed_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StorageError(
                f"Could not initialize storage directories: {exc}"
            ) from exc
        self._initialized = True

    @staticmethod
    def _json_default(value: Any) -> str:
        """Serialize date/time values found in scraped mappings."""
        if hasattr(value, "isoformat"):
            return value.isoformat()
        raise TypeError(
            f"Value of type {type(value).__name__} is not JSON serializable"
        )

    @classmethod
    def _serialize_records(
        cls,
        records: Iterable[Vessel | Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Convert Vessel objects and mappings into detached JSON-safe records."""
        result: list[dict[str, Any]] = []
        try:
            for record in records:
                if isinstance(record, Vessel):
                    value = record.to_dict()
                elif isinstance(record, Mapping):
                    value = dict(record)
                else:
                    raise TypeError(
                        f"Unsupported snapshot record: {type(record).__name__}"
                    )
                result.append(
                    json.loads(json.dumps(value, default=cls._json_default))
                )
        except (TypeError, ValueError) as exc:
            raise StorageError(f"Could not serialize snapshot records: {exc}") from exc
        return result

    @staticmethod
    def _now() -> datetime:
        """Return a timezone-aware UTC timestamp."""
        return datetime.now(timezone.utc)

    @staticmethod
    def _snapshot_id() -> str:
        """Return a collision-resistant snapshot identifier."""
        return uuid4().hex

    @staticmethod
    def _record_hash(record: Mapping[str, Any]) -> str:
        """Create a stable content hash for duplicate detection."""
        payload = json.dumps(
            record,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            default=SnapshotFileManager._json_default,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def _deduplicate(
        cls, records: Iterable[Mapping[str, Any]]
    ) -> tuple[list[dict[str, Any]], int]:
        """Remove repeated records within a crawl while preserving input order."""
        unique: list[dict[str, Any]] = []
        seen: set[str] = set()
        duplicates = 0
        for record in records:
            record_copy = dict(record)
            fingerprint = cls._record_hash(record_copy)
            if fingerprint in seen:
                duplicates += 1
                continue
            seen.add(fingerprint)
            unique.append(record_copy)
        return unique, duplicates

    @staticmethod
    def _atomic_write_bytes(path: Path, payload: bytes) -> None:
        """Replace a file atomically using a temporary file in its directory."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temp_file:
                temporary_path = Path(temp_file.name)
                temp_file.write(payload)
                temp_file.flush()
                os.fsync(temp_file.fileno())
            os.replace(temporary_path, path)
        except OSError as exc:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    logger.exception(
                        "Could not remove incomplete temporary file %s",
                        temporary_path,
                    )
            raise StorageError(f"Atomic write failed for {path}: {exc}") from exc

    @classmethod
    def _atomic_write_json(cls, path: Path, payload: Any) -> None:
        """Write indented UTF-8 JSON through an atomic replacement."""
        try:
            encoded = json.dumps(
                payload,
                indent=2,
                ensure_ascii=False,
                default=cls._json_default,
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise StorageError(f"Could not encode JSON for {path}: {exc}") from exc
        cls._atomic_write_bytes(path, encoded)

    @contextmanager
    def _process_lock(self):
        """Serialize snapshot and checkpoint mutations across processes."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+b") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _read_json(path: Path) -> Any:
        """Read JSON and translate file or decoding errors to StorageError."""
        try:
            with path.open("r", encoding="utf-8") as file:
                return json.load(file)
        except (OSError, json.JSONDecodeError) as exc:
            raise StorageError(f"Could not read JSON file {path}: {exc}") from exc

    def _load_manifest(self) -> dict[str, Any]:
        """Read a valid manifest or rebuild it from available raw snapshots."""
        if self.manifest_path.exists():
            try:
                manifest = self._read_json(self.manifest_path)
                if isinstance(manifest, dict) and isinstance(
                    manifest.get("snapshots"), list
                ):
                    return self._reconcile_manifest(manifest)
                raise ValueError("manifest must contain a snapshots list")
            except (StorageError, ValueError) as exc:
                logger.warning(
                    "Manifest is missing or corrupt; rebuilding from raw snapshots: %s",
                    exc,
                )
        manifest = self._rebuild_manifest()
        self._atomic_write_json(self.manifest_path, manifest)
        return manifest

    def _reconcile_manifest(self, manifest: dict[str, Any]) -> dict[str, Any]:
        """Add raw snapshots committed just before an interrupted manifest update."""
        original_snapshots = manifest["snapshots"]
        manifest["snapshots"] = [
            row for row in original_snapshots if isinstance(row, dict)
        ]
        if len(manifest["snapshots"]) != len(original_snapshots):
            logger.warning("Ignoring invalid entries in storage manifest")
        known_ids = {
            row.get("snapshot_id") for row in manifest["snapshots"]
        }
        changed = len(manifest["snapshots"]) != len(original_snapshots)
        for path in sorted(self.history_dir.glob("*.json")):
            try:
                payload = self._read_json(path)
            except StorageError as exc:
                logger.warning("Cannot reconcile snapshot %s: %s", path, exc)
                continue
            if isinstance(payload, dict) and payload.get("snapshot_id"):
                snapshot_id = payload["snapshot_id"]
                if snapshot_id in known_ids:
                    continue
                records = payload.get("records", [])
                metadata = payload.get("metadata", {})
                if not isinstance(metadata, dict):
                    metadata = {}
                manifest["snapshots"].append({
                    **metadata,
                    "snapshot_id": snapshot_id,
                    "snapshot_timestamp": payload.get("snapshot_timestamp"),
                    "source": payload.get("source", "unknown"),
                    "raw_path": str(path.relative_to(self.data_dir)),
                    "status": payload.get("status", "incomplete"),
                    "records_received": (
                        len(records) if isinstance(records, list) else 0
                    ),
                })
                known_ids.add(snapshot_id)
                changed = True
            elif isinstance(payload, list) and path.stem not in known_ids:
                stat = path.stat()
                manifest["snapshots"].append({
                    "snapshot_id": path.stem,
                    "snapshot_timestamp": datetime.fromtimestamp(
                        stat.st_mtime, timezone.utc
                    ).isoformat(),
                    "source": "legacy",
                    "raw_path": str(path.relative_to(self.data_dir)),
                    "status": "completed",
                    "records_received": len(payload),
                    "records_written": len(payload),
                    "processed_format": "legacy_json",
                    "processed_paths": [],
                })
                known_ids.add(path.stem)
                changed = True
        if changed:
            manifest["snapshots"].sort(
                key=lambda row: row.get("snapshot_timestamp", "")
            )
            self._write_manifest(manifest)
        return manifest

    def _rebuild_manifest(self) -> dict[str, Any]:
        """Recover metadata from complete or legacy raw JSON snapshot files."""
        snapshots: list[dict[str, Any]] = []
        for path in sorted(self.history_dir.glob("*.json")):
            try:
                payload = self._read_json(path)
                if isinstance(payload, dict) and "snapshot_id" in payload:
                    metadata = payload.get("metadata", {})
                    if not isinstance(metadata, dict):
                        metadata = {}
                    status = payload.get("status", "incomplete")
                    snapshots.append({
                        **metadata,
                        "snapshot_id": payload["snapshot_id"],
                        "raw_path": str(path.relative_to(self.data_dir)),
                        "status": status,
                        "records_received": len(payload.get("records", [])),
                    })
                elif isinstance(payload, list):
                    # Compatibility with snapshots created by the original manager.
                    stat = path.stat()
                    snapshots.append({
                        "snapshot_id": path.stem,
                        "snapshot_timestamp": datetime.fromtimestamp(
                            stat.st_mtime, timezone.utc
                        ).isoformat(),
                        "source": "legacy",
                        "raw_path": str(path.relative_to(self.data_dir)),
                        "status": "completed",
                        "records_received": len(payload),
                        "records_written": len(payload),
                        "processed_format": "legacy_json",
                        "processed_paths": [],
                    })
                else:
                    logger.warning("Skipping incomplete snapshot file %s", path)
            except (StorageError, OSError, TypeError) as exc:
                logger.warning("Skipping unreadable snapshot %s: %s", path, exc)
        snapshots.sort(key=lambda row: row.get("snapshot_timestamp", ""))
        return {"version": 1, "snapshots": snapshots}

    def _write_manifest(self, manifest: dict[str, Any]) -> None:
        """Atomically persist manifest metadata."""
        self._atomic_write_json(self.manifest_path, manifest)

    @staticmethod
    def _timestamp_for_partition(
        record: Mapping[str, Any], snapshot_time: datetime
    ) -> datetime:
        """Use schedule time when parseable, otherwise the snapshot timestamp."""
        for field in ("scheduled_arrival", "actual_arrival", "timestamp"):
            value = record.get(field)
            if not value:
                continue
            try:
                parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
                return (
                    parsed.replace(tzinfo=timezone.utc)
                    if parsed.tzinfo is None
                    else parsed.astimezone(timezone.utc)
                )
            except ValueError:
                logger.warning(
                    "Ignoring invalid partition timestamp %r in field %s",
                    value,
                    field,
                )
        return snapshot_time

    @staticmethod
    def _import_pyarrow() -> tuple[Any, Any]:
        """Load PyArrow lazily so JSON-only use remains available."""
        try:
            pa = importlib.import_module("pyarrow")
            parquet = importlib.import_module("pyarrow.parquet")
            return pa, parquet
        except ImportError as exc:
            raise StorageError(
                "PyArrow is unavailable. Install it with 'pip install pyarrow', "
                "or configure parquet_fallback='json'."
            ) from exc

    def _partition_path(
        self,
        record: Mapping[str, Any],
        snapshot_time: datetime,
        snapshot_id: str,
        suffix: str,
    ) -> Path:
        """Build a safe Hive-style partition path for one processed record."""
        port = quote(str(record.get("port") or "unknown").strip(), safe="")
        timestamp = self._timestamp_for_partition(record, snapshot_time)
        folder = (
            self.processed_dir
            / f"port={port}"
            / f"year={timestamp.year:04d}"
            / f"month={timestamp.month:02d}"
        )
        return folder / f"part-{snapshot_id}.{suffix}"

    def _write_processed(
        self,
        records: list[dict[str, Any]],
        snapshot_id: str,
        snapshot_time: datetime,
        source: Any,
    ) -> tuple[str, list[str]]:
        """Write distinct processed records as partitioned Parquet or JSON."""
        try:
            pa, parquet = self._import_pyarrow()
            output_format = "parquet"
        except StorageError:
            if self.parquet_fallback == "error":
                raise
            logger.warning(
                "PyArrow is unavailable; writing processed records as JSON fallback"
            )
            pa = parquet = None
            output_format = "json_fallback"

        groups: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
        for original in records:
            record = dict(original)
            timestamp = self._timestamp_for_partition(record, snapshot_time)
            partition_port = str(record.get("port") or "unknown")
            record.update({
                "snapshot_id": snapshot_id,
                "snapshot_timestamp": snapshot_time.isoformat(),
                "source": source,
                "record_hash": self._record_hash(original),
                "year": timestamp.year,
                "month": timestamp.month,
            })
            groups.setdefault(
                (partition_port, timestamp.year, timestamp.month), []
            ).append(record)

        written: list[str] = []
        try:
            for group_records in groups.values():
                destination = self._partition_path(
                    group_records[0], snapshot_time, snapshot_id,
                    "parquet" if output_format == "parquet" else "json",
                )
                if output_format == "json_fallback":
                    self._atomic_write_json(destination, group_records)
                else:
                    temporary_path: Path | None = None
                    try:
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        table = pa.Table.from_pylist(group_records)
                        with tempfile.NamedTemporaryFile(
                            mode="wb",
                            dir=destination.parent,
                            prefix=f".{destination.name}.",
                            suffix=".tmp",
                            delete=False,
                        ) as temp_file:
                            temporary_path = Path(temp_file.name)
                        parquet.write_table(table, temporary_path)
                        with temporary_path.open("rb") as temp_file:
                            os.fsync(temp_file.fileno())
                        os.replace(temporary_path, destination)
                    except Exception as exc:
                        if temporary_path is not None:
                            temporary_path.unlink(missing_ok=True)
                        raise StorageError(
                            f"Could not write Parquet partition {destination}: {exc}"
                        ) from exc
                written.append(str(destination.relative_to(self.data_dir)))
        except Exception:
            for relative_path in written:
                try:
                    (self.data_dir / relative_path).unlink(missing_ok=True)
                except OSError:
                    logger.exception(
                        "Could not remove partial partition %s", relative_path
                    )
            raise
        return output_format, written

    def save_snapshot(
        self,
        records: Iterable[Vessel | Mapping[str, Any]],
        filename: str | None = None,
        *,
        processed_records: Iterable[Vessel | Mapping[str, Any]] | None = None,
        source: str | Mapping[str, Any] = "unspecified",
        checkpoint: Mapping[str, Any] | None = None,
        snapshot_id: str | None = None,
    ) -> Path:
        """Save a raw crawl snapshot and its deduplicated processed records.

        ``filename`` is retained for the original API. When supplied, it must
        be a plain JSON filename and is used for the raw snapshot path. The
        raw path is returned for compatibility; metadata is available through
        :meth:`get_snapshot_metadata` and the manifest.
        """
        raw_records = self._serialize_records(records)
        processed_source = (
            raw_records
            if processed_records is None
            else self._serialize_records(processed_records)
        )
        unique_records, duplicates_removed = self._deduplicate(processed_source)
        generated_id = snapshot_id or self._snapshot_id()
        if not re_fullmatch_snapshot_id(generated_id):
            raise StorageError(
                "snapshot_id must contain only letters, digits, '_' or '-'"
            )
        snapshot_time = self._now()
        raw_name = filename or f"snapshot_{generated_id}.json"
        if Path(raw_name).name != raw_name or not raw_name.endswith(".json"):
            raise StorageError("Snapshot filename must be a plain .json filename")
        raw_path = self.history_dir / raw_name

        with self._io_lock, self._process_lock():
            manifest = self._load_manifest()
            for prior in manifest["snapshots"]:
                if (
                    prior.get("snapshot_id") == generated_id
                    and prior.get("status") == "completed"
                ):
                    logger.info(
                        "snapshot_already_saved",
                        extra={"snapshot_id": generated_id, "source": source},
                    )
                    return self.data_dir / prior["raw_path"]

            metadata: dict[str, Any] = {
                "snapshot_id": generated_id,
                "snapshot_timestamp": snapshot_time.isoformat(),
                "source": source,
                "raw_path": str(raw_path.relative_to(self.data_dir)),
                "status": "writing",
                "records_received": len(raw_records),
                "records_written": len(unique_records),
                "duplicates_removed": duplicates_removed,
                "processed_format": None,
                "processed_paths": [],
                "checkpoint": dict(checkpoint or {}),
            }
            envelope = {
                "snapshot_id": generated_id,
                "snapshot_timestamp": snapshot_time.isoformat(),
                "source": source,
                "status": "writing",
                "metadata": metadata,
                "records": raw_records,
            }
            self._atomic_write_json(raw_path, envelope)
            try:
                processed_format, processed_paths = self._write_processed(
                    unique_records, generated_id, snapshot_time, source
                )
                metadata.update({
                    "status": "completed",
                    "processed_format": processed_format,
                    "processed_paths": processed_paths,
                })
                envelope["status"] = "completed"
                envelope["metadata"] = metadata
                self._atomic_write_json(raw_path, envelope)
                manifest["snapshots"] = [
                    row
                    for row in manifest["snapshots"]
                    if row.get("snapshot_id") != generated_id
                ]
                manifest["snapshots"].append(metadata)
                self._write_manifest(manifest)
            except Exception as exc:
                metadata.update({"status": "failed", "error": str(exc)})
                envelope["status"] = "failed"
                envelope["metadata"] = metadata
                try:
                    self._atomic_write_json(raw_path, envelope)
                    manifest["snapshots"] = [
                        row
                        for row in manifest["snapshots"]
                        if row.get("snapshot_id") != generated_id
                    ]
                    manifest["snapshots"].append(metadata)
                    self._write_manifest(manifest)
                except StorageError:
                    logger.exception(
                        "Could not record failed snapshot metadata",
                        extra={"snapshot_id": generated_id},
                    )
                logger.exception(
                    "snapshot_save_failed",
                    extra={"snapshot_id": generated_id, "source": source},
                )
                if isinstance(exc, StorageError):
                    raise
                raise StorageError(
                    f"Snapshot {generated_id} did not complete: {exc}"
                ) from exc

            try:
                self._write_checkpoint(metadata)
            except StorageError:
                # The completed manifest is authoritative; recovery repairs this
                # checkpoint the next time the application starts.
                logger.exception(
                    "snapshot_saved_but_checkpoint_update_failed",
                    extra={"snapshot_id": generated_id},
                )

        logger.info(
            "snapshot_saved",
            extra={
                "snapshot_id": generated_id,
                "source": source,
                "records_received": len(raw_records),
                "records_written": len(unique_records),
                "duplicates_removed": duplicates_removed,
                "processed_format": metadata["processed_format"],
            },
        )
        return raw_path

    def get_snapshot_metadata(self, snapshot_id: str) -> dict[str, Any] | None:
        """Find committed manifest metadata for a snapshot identifier."""
        manifest = self._load_manifest()
        for metadata in manifest["snapshots"]:
            if metadata.get("snapshot_id") == snapshot_id:
                return dict(metadata)
        return None

    def _write_checkpoint(self, metadata: Mapping[str, Any]) -> None:
        """Advance recovery state after snapshot metadata is committed."""
        existing = self.read_checkpoint() or {}
        checkpoint = {
            "last_successful_snapshot_id": metadata["snapshot_id"],
            "last_successful_snapshot_timestamp": metadata["snapshot_timestamp"],
            "source": metadata.get("source"),
            "state": metadata.get("checkpoint", {}),
            "updated_at": self._now().isoformat(),
        }
        if isinstance(existing.get("ports"), dict):
            checkpoint["ports"] = existing["ports"]
        self._atomic_write_json(self.checkpoint_path, checkpoint)

    def update_checkpoint(
        self, snapshot_id: str, state: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Persist additional crawl progress associated with a snapshot."""
        with self._io_lock, self._process_lock():
            checkpoint = self.read_checkpoint() or {}
            checkpoint.update({
                "active_snapshot_id": snapshot_id,
                "state": dict(state or {}),
                "updated_at": self._now().isoformat(),
            })
            self._atomic_write_json(self.checkpoint_path, checkpoint)
        logger.info(
            "checkpoint_updated",
            extra={"snapshot_id": snapshot_id, "state": dict(state or {})},
        )
        return checkpoint

    def update_port_checkpoint(
        self, port: str, state: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Persist independent last-success/failure state for one port."""
        normalized_port = str(port).strip().casefold()
        if not normalized_port:
            raise ValueError("port cannot be empty")
        with self._io_lock, self._process_lock():
            checkpoint = self.read_checkpoint() or {}
            port_states = checkpoint.get("ports")
            if not isinstance(port_states, dict):
                port_states = {}
            port_states[normalized_port] = dict(state)
            checkpoint["ports"] = port_states
            checkpoint["updated_at"] = self._now().isoformat()
            self._atomic_write_json(self.checkpoint_path, checkpoint)
        logger.info(
            "port_checkpoint_updated",
            extra={"port": normalized_port, "state": dict(state)},
        )
        return checkpoint

    def read_checkpoint(self) -> dict[str, Any] | None:
        """Read checkpoint state, returning ``None`` if missing or corrupt."""
        if not self.checkpoint_path.exists():
            logger.info("checkpoint_missing", extra={"path": str(self.checkpoint_path)})
            return None
        try:
            checkpoint = self._read_json(self.checkpoint_path)
            if not isinstance(checkpoint, dict):
                raise ValueError("checkpoint root must be an object")
            return checkpoint
        except (StorageError, ValueError) as exc:
            logger.warning("Checkpoint is unreadable: %s", exc)
            return None

    def _clean_temporary_files(self) -> None:
        """Discard stale temp artifacts left by interrupted atomic writes."""
        for path in self.data_dir.rglob(".*.tmp"):
            try:
                path.unlink(missing_ok=True)
                logger.warning("Removed incomplete temporary file %s", path)
            except OSError:
                logger.exception("Could not remove temporary file %s", path)

    def recover_last_successful_crawl(self) -> dict[str, Any] | None:
        """Restore the checkpoint to the latest readable completed snapshot."""
        self._clean_temporary_files()
        manifest = self._load_manifest()
        checkpoint = self.read_checkpoint()
        for metadata in reversed(manifest["snapshots"]):
            if metadata.get("status") != "completed":
                continue
            raw_path = self.data_dir / metadata.get("raw_path", "")
            try:
                payload = self._read_json(raw_path)
            except StorageError as exc:
                logger.warning("Cannot recover snapshot %s: %s", raw_path, exc)
                continue
            if isinstance(payload, list):
                records = payload
            elif isinstance(payload, dict):
                records = payload.get("records")
            else:
                records = None
            if not isinstance(records, list):
                logger.warning("Snapshot %s has no complete record list", raw_path)
                continue
            if (
                checkpoint is None
                or checkpoint.get("active_snapshot_id") is not None
                or checkpoint.get("last_successful_snapshot_id")
                != metadata.get("snapshot_id")
            ):
                self._write_checkpoint(metadata)
                logger.info(
                    "checkpoint_recovered",
                    extra={"snapshot_id": metadata.get("snapshot_id")},
                )
            return {**metadata, "records": records}
        logger.warning("No readable completed snapshot is available for recovery")
        return None

    def read_history(self) -> list[dict[str, Any]]:
        """Read readable snapshots, skipping missing, corrupt, or incomplete data."""
        with self._io_lock:
            manifest = self._load_manifest()
            snapshots: list[dict[str, Any]] = []
            for metadata in manifest["snapshots"]:
                if metadata.get("status") != "completed":
                    continue
                path = self.data_dir / metadata.get("raw_path", "")
                try:
                    payload = self._read_json(path)
                except StorageError as exc:
                    logger.warning("Skipping unavailable snapshot %s: %s", path, exc)
                    continue
                if isinstance(payload, list):
                    records = payload
                elif isinstance(payload, dict) and payload.get("status") == "completed":
                    records = payload.get("records")
                else:
                    logger.warning("Skipping incomplete snapshot %s", path)
                    continue
                if not isinstance(records, list):
                    logger.warning(
                        "Skipping snapshot with invalid record list %s", path
                    )
                    continue
                snapshots.append({
                    **metadata,
                    "filename": path.name,
                    "records": records,
                })
        logger.info("history_read", extra={"snapshot_count": len(snapshots)})
        return snapshots

    def read_history_dataframe(self) -> pd.DataFrame:
        """Combine processed historical records into one Pandas DataFrame."""
        all_records: list[dict[str, Any]] = []
        for snapshot in self.read_history():
            processed_format = snapshot.get("processed_format")
            paths = snapshot.get("processed_paths", [])
            found_records = False
            for relative_path in paths:
                path = self.data_dir / relative_path
                if not path.exists():
                    logger.warning("Processed snapshot file is missing: %s", path)
                    continue
                try:
                    if processed_format == "parquet":
                        _, parquet = self._import_pyarrow()
                        records = parquet.ParquetFile(path).read().to_pylist()
                    else:
                        records = self._read_json(path)
                    if isinstance(records, list):
                        all_records.extend(records)
                        found_records = True
                except (StorageError, OSError, ValueError, ImportError) as exc:
                    logger.warning(
                        "Skipping unreadable processed file %s: %s", path, exc
                    )
            if not paths and snapshot.get("processed_format") == "legacy_json":
                all_records.extend(snapshot["records"])
            elif paths and not found_records:
                logger.warning(
                    "No processed artifacts available for snapshot %s",
                    snapshot.get("snapshot_id"),
                )
        return pd.DataFrame(all_records)

    def save_data(self, data: Iterable[Vessel | Mapping[str, Any]]) -> Path:
        """Compatibility wrapper for the original ``FileManager`` API."""
        path = self.save_snapshot(data, source="legacy_file_manager")
        print("Vessel data saved successfully!")
        print("File location:", path)
        return path


def re_fullmatch_snapshot_id(value: str) -> bool:
    """Return whether a caller-provided ID is safe for generated filenames."""
    return bool(re.fullmatch(r"[A-Za-z0-9_-]+", value))


# Preserve the original import name for external and existing project callers.
FileManager = SnapshotFileManager
