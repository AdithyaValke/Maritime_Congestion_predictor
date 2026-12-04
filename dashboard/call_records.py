"""Conservative analytical calls from source-backed Paradip observations.

Raw snapshots remain untouched. Vessel names alone never identify a call.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping

import pandas as pd


def _time(value: Any) -> pd.Timestamp | None:
    result = pd.to_datetime(value, utc=True, errors="coerce")
    return None if pd.isna(result) else result


def derive_paradip_calls(records: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Join repeat observations by vessel and observed port-arrival timestamp.

    A departure-only movement joins only one compatible call with the same
    berth, vessel and a valid chronology. Ambiguous matches remain unjoined.
    """
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    movements: list[Mapping[str, Any]] = []
    for row in records:
        if row.get("port") != "Paradip" or row.get("source_name") != "Paradip Daily Traffic Report":
            continue
        name = str(row.get("vessel_name") or "").strip().casefold()
        arrival = _time(row.get("actual_arrival"))
        if not name:
            continue
        if arrival is not None:
            grouped[("Paradip", name, arrival.isoformat())].append(row)
        elif row.get("actual_departure"):
            movements.append(row)
    calls: list[dict[str, Any]] = []
    for (port, name, arrival), observations in grouped.items():
        observations = sorted(observations, key=lambda row: str(row.get("report_timestamp") or ""))
        call = dict(observations[0])
        call["actual_arrival"] = arrival
        for field in ("ready_time", "actual_berth_start", "actual_departure"):
            valid = [_time(row.get(field)) for row in observations]
            valid = [value for value in valid if value is not None]
            if valid:
                call[field] = (min(valid) if field != "actual_departure" else max(valid)).isoformat()
        berths = {str(row.get("berth")) for row in observations if row.get("berth")}
        if len(berths) != 1:
            # A call may shift; one berth interval cannot represent all berths.
            call["berth"] = None
        call["source_urls"] = sorted({str(row["source_url"]) for row in observations if row.get("source_url")})
        call["analytical_call_id"] = f"{port}|{name}|{arrival}"
        calls.append(call)
    for movement in movements:
        departure = _time(movement.get("actual_departure"))
        if departure is None or not movement.get("berth"):
            continue
        name = str(movement["vessel_name"]).strip().casefold()
        candidates = [call for call in calls
                      if str(call.get("vessel_name") or "").strip().casefold() == name
                      and call.get("berth") == movement.get("berth")
                      and _time(call.get("actual_arrival")) < departure
                      and departure - _time(call.get("actual_arrival")) <= pd.Timedelta(days=60)
                      and (not call.get("actual_departure") or _time(call["actual_departure"]) == departure)]
        if len(candidates) == 1:
            candidates[0]["actual_departure"] = departure.isoformat()
            url = movement.get("source_url")
            if url and url not in candidates[0]["source_urls"]:
                candidates[0]["source_urls"].append(url)
    return calls
