"""Small, non-predictive summaries for stored live vessel observations."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import pandas as pd


COMPLETENESS_FIELDS = (
    "imo", "mmsi", "draft", "scheduled_arrival", "actual_arrival"
)


def summarize_live_observations(
    records: Sequence[Mapping[str, Any]],
    *,
    now: datetime | pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Count stored event observations and their available fields.

    Historical records are counted as observations; a vessel seen in multiple
    snapshots contributes once per stored observation. Timestamp counts and
    overdue checks use parseable UTC timestamps only.
    """
    frame = pd.DataFrame([dict(record) for record in records])
    total = len(frame)
    current_time = pd.Timestamp(now or datetime.now(timezone.utc))
    current_time = current_time.tz_localize("UTC") if current_time.tzinfo is None else current_time.tz_convert("UTC")

    def field_values(field: str) -> pd.Series:
        if field not in frame:
            return pd.Series([None] * total, dtype="object")
        return frame[field]

    def timestamp_values(field: str) -> pd.Series:
        return pd.to_datetime(field_values(field), utc=True, errors="coerce")

    def grouped(field: str) -> dict[str, int]:
        values = field_values(field).map(
            lambda value: None if pd.isna(value) or not str(value).strip()
            else str(value).strip()
        )
        return {str(key): int(value) for key, value in values.dropna().value_counts().items()}

    actual_starts = timestamp_values("actual_berth_start")
    expected = timestamp_values("expected_completion")
    completeness: dict[str, dict[str, Any]] = {}
    for field in COMPLETENESS_FIELDS:
        if field in {"scheduled_arrival", "actual_arrival"}:
            available = int(timestamp_values(field).notna().sum())
        else:
            values = field_values(field)
            available = int(values.map(
                lambda value: not pd.isna(value) and bool(str(value).strip())
            ).sum())
        completeness[field] = {
            "available": available,
            "total": total,
            "percentage": (available / total * 100) if total else None,
        }

    def timeline(values: pd.Series) -> pd.Series:
        valid = values.dropna()
        if valid.empty:
            return pd.Series(dtype="int64", name="Stored observations")
        daily = valid.dt.floor("D").value_counts().sort_index()
        daily.name = "Stored observations"
        return daily.astype("int64")

    return {
        "total_observations": total,
        "by_terminal": grouped("terminal_name"),
        "by_berth": grouped("berth"),
        "actual_berth_start_count": int(actual_starts.notna().sum()),
        "expected_completion_count": int(expected.notna().sum()),
        "past_expected_completion_count": int((expected < current_time).sum()),
        "field_completeness": completeness,
        "actual_berth_start_timeline": timeline(actual_starts),
        "expected_completion_timeline": timeline(expected),
    }


def source_availability_message(
    *,
    configured: bool,
    status: str | None,
    observation_count: int,
    field_count: int | None = None,
) -> str | None:
    """Describe absent observations/fields without implying a measured zero."""
    if not configured:
        return "Not configured"
    if observation_count == 0:
        if status == "error":
            return "Source unavailable"
        return "No live observations collected yet"
    if field_count == 0:
        return "Not provided by source"
    return None
