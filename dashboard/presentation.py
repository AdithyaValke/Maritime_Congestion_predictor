"""Detached, dataset-scoped views for the compact dashboard."""

from typing import Any

import pandas as pd


DISPLAY_FIELDS = {
    "vessel_name": "Vessel name", "port": "Port", "terminal_name": "Terminal",
    "berth": "Berth", "imo": "IMO", "mmsi": "MMSI", "draft": "Draft (m)",
    "scheduled_arrival": "Scheduled arrival", "scheduled_departure": "Scheduled departure (ETD)",
    "actual_arrival": "Actual arrival", "actual_berth_start": "Actual berth start",
    "actual_berth_end": "Actual berth end", "actual_departure": "Actual departure",
    "expected_completion": "Expected completion (estimate)",
    "estimated_arrival": "Estimated arrival", "scraped_at": "Observed at",
}
TIME_FIELDS = set(DISPLAY_FIELDS) - {
    "vessel_name", "port", "terminal_name", "berth", "imo", "mmsi", "draft",
}
EMPTY_VALUES = {"", "-", "—", "n/a", "na", "none", "null", "nan", "nat", "unknown", "unavailable"}


def meaningful_values(values: pd.Series) -> pd.Series:
    """Normalize display placeholders without changing the stored data."""
    return values.map(lambda value: None if pd.isna(value) or
                      str(value).strip().casefold() in EMPTY_VALUES else str(value).strip())


def vessel_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Hide wholly absent columns; preserve partial columns and missing cells."""
    columns = {}
    for field, label in DISPLAY_FIELDS.items():
        if field not in frame:
            continue
        values = meaningful_values(frame[field])
        if field in TIME_FIELDS:
            values = pd.to_datetime(values, utc=True, errors="coerce", format="mixed")
            values = values.dt.strftime("%d %b %Y, %H:%M").where(values.notna(), None)
        if values.notna().any():
            columns[label] = values
    return pd.DataFrame(columns, index=frame.index)


def snapshot_kind(snapshot: dict[str, Any]) -> str:
    source = snapshot.get("source")
    return str(source.get("kind", "unknown")) if isinstance(source, dict) else "unknown"


def live_records(snapshots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Only explicitly live provenance qualifies as operational observations."""
    return [dict(row) for snapshot in snapshots if snapshot_kind(snapshot) == "live"
            for row in snapshot.get("records", []) if isinstance(row, dict)]


def distinct_vessels(frame: pd.DataFrame) -> int | None:
    """Count only when one reliable identifier covers every observation."""
    if frame.empty:
        return None
    for field, pattern in (("imo", r"\d{7}"), ("mmsi", r"\d{9}")):
        if field in frame:
            values = meaningful_values(frame[field]).astype("string")
            if field == "imo":
                values = values.str.replace(r"(?i)^IMO\s*", "", regex=True)
            if values.str.fullmatch(pattern).fillna(False).all():
                return int(values.nunique())
    return None


def activity_charts(frame: pd.DataFrame) -> list[tuple[str, pd.DataFrame, str, str]]:
    """At most two meaningful charts; counts are observations, not occupancy."""
    charts = []
    if "terminal_name" in frame:
        counts = meaningful_values(frame["terminal_name"]).dropna().value_counts()
        if not counts.empty:
            data = counts.rename_axis("Terminal").rename("Observations").reset_index()
            charts.append(("Vessel observations by terminal", data, "Terminal", "Observations"))
    if "actual_berth_start" in frame:
        dates = pd.to_datetime(frame["actual_berth_start"], utc=True, errors="coerce", format="mixed")
        daily = dates.dropna().dt.floor("D").value_counts().sort_index()
        if len(daily) >= 2:
            data = daily.rename_axis("Date (UTC)").rename("Recorded starts").reset_index()
            charts.append(("Actual berth-start activity", data, "Date (UTC)", "Recorded starts"))
    return charts
