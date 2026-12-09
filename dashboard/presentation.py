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


def actual_event_times(frame: pd.DataFrame, field: str) -> pd.Series:
    """Use actual fields, respecting any explicit per-field provenance."""
    values = frame.get(field, pd.Series(index=frame.index, dtype="object"))
    times = pd.to_datetime(values, utc=True, errors="coerce", format="mixed")
    if "field_observation_types" in frame:
        valid = frame["field_observation_types"].map(
            lambda types: not isinstance(types, dict) or types.get(field, "actual") == "actual"
        )
        times = times.where(valid)
    return times


def vessel_statuses(frame: pd.DataFrame) -> pd.Series:
    """Describe each stored observation, never assert a vessel's current state.

    No new matching is performed: historical observations retain their own
    event evidence. Arrival alone cannot prove that a vessel is still waiting.
    """
    arrival = actual_event_times(frame, "actual_arrival")
    start = actual_event_times(frame, "actual_berth_start")
    end = actual_event_times(frame, "actual_berth_end")
    departure = actual_event_times(frame, "actual_departure")
    status = pd.Series("Unknown", index=frame.index, dtype="object")
    # An explicit source waiting status plus arrival evidence is required.
    source_status = meaningful_values(frame.get("berthing_status", pd.Series(index=frame.index, dtype=object)))
    waiting = source_status.str.casefold().isin(["waiting", "at anchorage", "awaiting berth"])
    status.loc[waiting & arrival.notna() & start.isna() & end.isna() & departure.isna()] = "Waiting"
    status.loc[start.notna() & end.isna() & departure.isna()] = "At berth"
    status.loc[departure.notna()] = "Departed"
    # Contradictory chronology cannot support a classification.
    invalid = ((start < arrival) | (end < start) | (departure < arrival)
               | (departure < start) | (departure < end))
    status.loc[invalid] = "Unknown"
    return status


def freshness(timestamp: Any, stale_hours: float, now: Any = None) -> str:
    """Collection freshness uses persisted success times, never render time."""
    timestamp = pd.to_datetime(timestamp, utc=True, errors="coerce")
    now = pd.to_datetime(now, utc=True) if now is not None else pd.Timestamp.now(tz="UTC")
    if pd.isna(timestamp) or timestamp > now:
        return "Freshness unknown"
    return "Stale" if now - timestamp > pd.Timedelta(hours=stale_hours) else "Fresh"


def safe_diagnostics(value: Any, token: str | None = None) -> Any:
    """Redact credentials from UI diagnostics, including URLs in error text."""
    import re
    from urllib.parse import urlsplit, urlunsplit

    if isinstance(value, dict):
        return {key: ("[redacted]" if any(word in key.casefold() for word in
                     ("token", "secret", "password", "authorization", "api_key"))
                      else safe_diagnostics(item, token)) for key, item in value.items()}
    if isinstance(value, list):
        return [safe_diagnostics(item, token) for item in value]
    if not isinstance(value, str):
        return value
    if token:
        value = value.replace(token, "[redacted]")

    def clean_url(match):
        try:
            parts = urlsplit(match.group())
            return urlunsplit((parts.scheme, parts.hostname or "", parts.path, "", ""))
        except ValueError:
            return "[redacted URL]"
    return re.sub(r"https?://[^\s<>]+", clean_url, value)


def format_time(value: Any) -> str:
    timestamp = pd.to_datetime(value, utc=True, errors="coerce")
    return timestamp.strftime("%d %b %Y, %H:%M UTC") if pd.notna(timestamp) else "No timestamp recorded"
