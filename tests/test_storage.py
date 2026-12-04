"""Snapshot storage, partitioning, checkpoint, and recovery tests."""

import json
import tempfile
import unittest
from unittest.mock import patch
from datetime import datetime, timedelta, timezone

import pyarrow.parquet as parquet

from exceptions import StorageError
from storage.file_manager import SnapshotFileManager


class SnapshotStorageTests(unittest.TestCase):
    def setUp(self) -> None:
        SnapshotFileManager._instance = None
        self.temp_dir = tempfile.TemporaryDirectory()
        self.manager = SnapshotFileManager(self.temp_dir.name)

    def tearDown(self) -> None:
        SnapshotFileManager._instance = None
        self.temp_dir.cleanup()

    @staticmethod
    def sample_record(**updates: object) -> dict[str, object]:
        record: dict[str, object] = {
            "vessel_name": "Ocean Star",
            "port": "JNPT",
            "terminal_name": "Mock Terminal",
            "imo": "IMO 9876543",
            "mmsi": "123456789",
            "draft": "12.5 m",
            "scheduled_arrival": "2026-12-01 08:00:00",
            "scheduled_departure": "2026-12-01 16:00:00",
            "actual_arrival": None,
            "actual_departure": None,
            "berth": "B1",
        }
        record.update(updates)
        return record

    def test_saving_creates_raw_json_manifest_and_partitioned_parquet(self) -> None:
        record = self.sample_record()
        raw_path = self.manager.save_snapshot(
            [record, record], source="mock_schedule", checkpoint={"page": 4}
        )
        snapshot_id = raw_path.stem.removeprefix("snapshot_")
        metadata = self.manager.get_snapshot_metadata(snapshot_id)

        self.assertTrue(raw_path.exists())
        self.assertEqual(len(json.loads(raw_path.read_text())["records"]), 2)
        self.assertIsNotNone(metadata)
        self.assertEqual(metadata["status"], "completed")
        self.assertEqual(metadata["source"], "mock_schedule")
        self.assertEqual(metadata["records_received"], 2)
        self.assertEqual(metadata["records_written"], 1)
        self.assertEqual(metadata["duplicates_removed"], 1)
        self.assertEqual(metadata["processed_format"], "parquet")
        parquet_path = self.manager.data_dir / metadata["processed_paths"][0]
        self.assertIn("port=JNPT/year=2026/month=12", str(parquet_path))
        self.assertTrue(parquet_path.exists())
        self.assertEqual(len(parquet.ParquetFile(parquet_path).read().to_pylist()), 1)

    def test_history_reads_snapshots_and_combines_processed_records(self) -> None:
        first = self.sample_record(vessel_name="First")
        second = self.sample_record(vessel_name="Second", port="Chennai")
        self.manager.save_snapshot([first], source="jnpt")
        self.manager.save_snapshot([second], source="chennai")

        history = self.manager.read_history()
        dataframe = self.manager.read_history_dataframe()
        self.assertEqual(len(history), 2)
        self.assertEqual(set(dataframe["vessel_name"]), {"First", "Second"})
        self.assertEqual(set(dataframe["source"]), {"jnpt", "chennai"})

    def test_duplicate_rows_are_removed_from_processed_output(self) -> None:
        record = self.sample_record()
        self.manager.save_snapshot([record, record, record])
        dataframe = self.manager.read_history_dataframe()
        self.assertEqual(len(dataframe), 1)

    def test_interrupted_atomic_write_leaves_no_partial_destination(self) -> None:
        destination = self.manager.data_dir / "partial.json"
        with patch(
            "storage.file_manager.os.replace",
            side_effect=OSError("interrupted"),
        ):
            with self.assertRaises(StorageError):
                self.manager._atomic_write_json(destination, {"status": "writing"})
        self.assertFalse(destination.exists())
        self.assertEqual(list(destination.parent.glob(".partial.json.*.tmp")), [])

    def test_missing_checkpoint_is_reported_and_repaired_from_manifest(self) -> None:
        raw_path = self.manager.save_snapshot(
            [self.sample_record()], source="test", checkpoint={"cursor": 9}
        )
        self.manager.checkpoint_path.unlink()
        self.assertIsNone(self.manager.read_checkpoint())

        recovered = self.manager.recover_last_successful_crawl()
        self.assertIsNotNone(recovered)
        snapshot_id = raw_path.stem.removeprefix("snapshot_")
        self.assertEqual(
            self.manager.read_checkpoint()["last_successful_snapshot_id"],
            snapshot_id,
        )

    def test_recovery_chooses_latest_readable_successful_snapshot(self) -> None:
        first_path = self.manager.save_snapshot(
            [self.sample_record(vessel_name="Earlier")], source="earlier"
        )
        self.manager.save_snapshot(
            [self.sample_record(vessel_name="Latest")], source="latest"
        )
        latest_metadata = self.manager.get_snapshot_metadata(
            self.manager.read_checkpoint()["last_successful_snapshot_id"]
        )
        (self.manager.data_dir / latest_metadata["raw_path"]).unlink()

        recovered = self.manager.recover_last_successful_crawl()
        self.assertEqual(
            recovered["snapshot_id"],
            first_path.stem.removeprefix("snapshot_"),
        )
        self.assertEqual(recovered["records"][0]["vessel_name"], "Earlier")
        self.assertEqual(
            self.manager.read_checkpoint()["last_successful_snapshot_id"],
            recovered["snapshot_id"],
        )

    def test_json_fallback_is_explicit_in_manifest(self) -> None:
        self.manager.parquet_fallback = "json"
        with patch.object(
            self.manager,
            "_import_pyarrow",
            side_effect=StorageError("PyArrow unavailable"),
        ):
            raw_path = self.manager.save_snapshot([self.sample_record()])
        metadata = self.manager.get_snapshot_metadata(
            raw_path.stem.removeprefix("snapshot_")
        )
        self.assertEqual(metadata["processed_format"], "json_fallback")
        self.assertTrue(
            (self.manager.data_dir / metadata["processed_paths"][0]).exists()
        )
        self.assertFalse(list(self.manager.processed_dir.rglob("*.parquet")))

    def test_corrupt_legacy_snapshot_is_skipped(self) -> None:
        valid = self.manager.history_dir / "vessel_legacy.json"
        valid.write_text(json.dumps([self.sample_record()]), encoding="utf-8")
        corrupt = self.manager.history_dir / "vessel_corrupt.json"
        corrupt.write_text("{broken", encoding="utf-8")
        self.manager.manifest_path.write_text("{broken", encoding="utf-8")

        history = self.manager.read_history()
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["source"], "legacy")

    def test_recovery_reconciles_completed_snapshot_missing_from_manifest(self) -> None:
        self.manager.save_snapshot(
            [self.sample_record(vessel_name="Before interruption")]
        )
        snapshot_id = "recovered_after_crash"
        timestamp = (datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat()
        metadata = {
            "snapshot_id": snapshot_id,
            "snapshot_timestamp": timestamp,
            "source": "recovery-test",
            "status": "completed",
            "processed_format": "json_fallback",
            "processed_paths": [],
            "records_written": 1,
        }
        raw_path = self.manager.history_dir / f"snapshot_{snapshot_id}.json"
        raw_path.write_text(
            json.dumps({
                "snapshot_id": snapshot_id,
                "snapshot_timestamp": timestamp,
                "source": "recovery-test",
                "status": "completed",
                "metadata": metadata,
                "records": [self.sample_record(vessel_name="After interruption")],
            }),
            encoding="utf-8",
        )

        recovered = self.manager.recover_last_successful_crawl()
        self.assertEqual(recovered["snapshot_id"], snapshot_id)
        self.assertEqual(
            self.manager.read_checkpoint()["last_successful_snapshot_id"],
            snapshot_id,
        )

    def test_recovery_skips_valid_json_scalar_snapshot_payload(self) -> None:
        self.manager.save_snapshot([self.sample_record(vessel_name="Usable")])
        metadata = self.manager.get_snapshot_metadata(
            self.manager.read_checkpoint()["last_successful_snapshot_id"]
        )
        (self.manager.data_dir / metadata["raw_path"]).write_text("42", encoding="utf-8")
        recovered = self.manager.recover_last_successful_crawl()
        self.assertIsNone(recovered)

    def test_failed_interrupted_snapshot_does_not_replace_last_success(self) -> None:
        successful_path = self.manager.save_snapshot(
            [self.sample_record(vessel_name="Last completed")]
        )
        successful_id = successful_path.stem.removeprefix("snapshot_")
        self.manager.update_checkpoint("crawl-in-progress", {"page": 3})
        with patch.object(
            self.manager,
            "_write_processed",
            side_effect=StorageError("simulated interrupted write"),
        ):
            with self.assertRaises(StorageError):
                self.manager.save_snapshot(
                    [self.sample_record(vessel_name="Incomplete")]
                )

        recovered = self.manager.recover_last_successful_crawl()
        self.assertEqual(recovered["snapshot_id"], successful_id)
        checkpoint = self.manager.read_checkpoint()
        self.assertNotIn("active_snapshot_id", checkpoint)


if __name__ == "__main__":
    unittest.main()
