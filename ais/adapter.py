"""Small configurable adapter for authorized JSON AIS APIs.

No AIS provider is selected by default. Set ``AIS_API_URL`` to an authorized
endpoint and, when required, ``AIS_API_TOKEN``. The provider must return either
a list of vessel objects or an object containing a ``vessels`` list.
Provider response parsing is selected with ``AIS_API_PROVIDER`` (generic,
``aishub``, ``datalastic`` or ``vesselfinder``); URLs remain user supplied.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Mapping

import requests

from exceptions import DataValidationError
from exceptions import ScrapingError
from models.vessel import Vessel

logger = logging.getLogger(__name__)


class AISDataAdapter:
    """Fetch JSON AIS records and normalize them to the existing vessel schema."""

    FIELD_ALIASES = {
        "vessel_name": ("vessel_name", "name", "shipname"),
        "port": ("port", "destination_port"),
        "imo": ("imo", "imo_number"),
        "mmsi": ("mmsi", "mmsi_number"),
        "draft": ("draft", "draught"),
        "berth": ("berth",),
        "scheduled_arrival": ("scheduled_arrival", "eta"),
        "actual_arrival": ("actual_arrival",),
        "scheduled_departure": ("scheduled_departure", "etd"),
        "actual_departure": ("actual_departure",),
        "latitude": ("latitude", "lat"),
        "longitude": ("longitude", "lon", "lng"),
        "speed_knots": ("speed_knots", "speed", "sog"),
        "course_degrees": ("course_degrees", "course", "cog"),
        "navigation_status": ("navigation_status", "navstat", "nav_status"),
        "destination": ("destination", "destination_port", "dest"),
    }

    def __init__(
        self,
        endpoint: str | None = None,
        token: str | None = None,
        timeout: float = 15.0,
        session: requests.Session | None = None,
        provider: str | None = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.endpoint = (endpoint or os.getenv("AIS_API_URL", "")).strip()
        self.token = token if token is not None else os.getenv("AIS_API_TOKEN")
        self.timeout = timeout
        self.provider = (provider or os.getenv("AIS_API_PROVIDER", "generic")).strip().casefold()
        if self.provider not in {"generic", "aishub", "datalastic", "vesselfinder"}:
            raise ValueError("Unsupported AIS_API_PROVIDER")
        self.session = session or requests.Session()
        self.parse_metrics = {"rows_seen": 0, "valid_records": 0, "rejected_records": 0}

    @staticmethod
    def _normalize_record(raw: Mapping[str, Any]) -> dict[str, Any]:
        """Normalize provider aliases and reuse Vessel's field validation."""
        record: dict[str, Any] = {}
        for target, aliases in AISDataAdapter.FIELD_ALIASES.items():
            record[target] = next(
                (raw[key] for key in aliases if raw.get(key) not in (None, "")),
                None,
            )
        try:
            normalized = Vessel.from_dict(record).to_dict()
            def first(*keys: str) -> Any:
                return next((raw[k] for k in keys if raw.get(k) not in (None, "")), None)
            lat, lon = first("latitude", "lat"), first("longitude", "lon", "lng")
            normalized.update({
                "current_position": ({"latitude": lat, "longitude": lon}
                                     if lat is not None and lon is not None else None),
                "speed_knots": first("speed_knots", "speed", "sog"),
                "course_degrees": first("course_degrees", "course", "cog"),
                "navigation_status": first("navigation_status", "navstat", "nav_status"),
                "destination": first("destination", "dest", "destination_port"),
                "actual_departure": first("actual_departure", "atd"),
                "estimated_arrival": first("estimated_arrival", "eta", "scheduled_arrival"),
            })
            return normalized
        except (DataValidationError, TypeError, ValueError) as exc:
            raise ScrapingError(f"Invalid vessel fields in AIS record: {exc}") from exc

    def fetch(self) -> list[dict[str, Any]]:
        """Fetch configured JSON data; reject unavailable or malformed sources."""
        if not self.endpoint:
            raise ScrapingError(
                "AIS is not configured; set AIS_API_URL to an authorized JSON endpoint"
            )
        headers = {"Accept": "application/json"}
        params: dict[str, Any] = {}
        if self.provider == "aishub" and self.token:
            params["username"] = self.token
        elif self.provider == "datalastic" and self.token:
            headers["x-api-key"] = self.token
        elif self.provider == "vesselfinder" and self.token:
            params["userkey"] = self.token
        elif self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        try:
            request_options: dict[str, Any] = {
                "headers": headers, "timeout": self.timeout
            }
            if params:
                request_options["params"] = params
            response = self.session.get(self.endpoint, **request_options)
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise ScrapingError(f"AIS source unavailable or returned invalid JSON: {exc}") from exc
        if self.provider == "aishub":
            if isinstance(payload, list) and len(payload) == 2 and isinstance(payload[1], list):
                header = payload[0]
                if isinstance(header, Mapping) and header.get("ERROR") not in (None, False, 0, "", "false"):
                    raise ScrapingError(f"AISHub rejected the request: {header.get('ERROR')}")
                records = payload[1]
            else:
                records = payload.get("vessels") if isinstance(payload, dict) else None
        elif self.provider == "datalastic":
            data = payload.get("data") if isinstance(payload, dict) else None
            records = data if isinstance(data, list) else ([data] if isinstance(data, dict) else None)
        elif self.provider == "vesselfinder":
            records = payload if isinstance(payload, list) else payload.get("vessels") if isinstance(payload, dict) else None
        else:
            records = payload.get("vessels") if isinstance(payload, dict) else payload
        if not isinstance(records, list):
            raise ScrapingError("AIS JSON must be a list or contain a 'vessels' list")
        normalized: list[dict[str, Any]] = []
        rejected = 0
        for index, raw in enumerate(records):
            if not isinstance(raw, Mapping):
                logger.warning("Skipping non-object AIS record at index %d", index)
                rejected += 1
                continue
            try:
                if self.provider == "vesselfinder" and isinstance(raw.get("AIS"), Mapping):
                    voyage = raw.get("VOYAGE")
                    raw = {**raw["AIS"], **(voyage if isinstance(voyage, Mapping) else {})}
                if self.provider == "datalastic" and isinstance(raw.get("vessel"), Mapping):
                    raw = {**raw, **raw["vessel"]}
                aliases = {"IMO": "imo", "MMSI": "mmsi", "NAME": "name", "DRAUGHT": "draught",
                           "LATITUDE": "latitude", "LONGITUDE": "longitude", "SOG": "sog",
                           "SPEED": "speed", "COG": "cog", "COURSE": "course", "NAVSTAT": "navstat",
                           "NAVSTATUS": "nav_status", "DESTINATION": "destination", "DEST": "dest", "ETA": "eta",
                           "ATD": "actual_departure", "current_draught": "draught", "current_lat": "latitude",
                           "current_lon": "longitude", "current_speed": "speed", "dest_port": "destination"}
                raw = {**raw, **{target: raw[key] for key, target in aliases.items() if key in raw}}
                # Several feeds use zero as an explicit placeholder for an
                # unknown IMO/draft; normalize that absence before Vessel validation.
                if str(raw.get("imo", "")).strip() == "0":
                    raw["imo"] = None
                if str(raw.get("draught", raw.get("draft", ""))).strip() == "0":
                    raw["draught"] = None
                normalized.append(self._normalize_record(raw))
            except ScrapingError as exc:
                # An invalid optional identifier/draft should not discard other
                # available AIS rows, but is reported for operator visibility.
                logger.warning("Skipping invalid AIS record %d: %s", index, exc)
                rejected += 1
        self.parse_metrics = {
            "rows_seen": len(records),
            "valid_records": len(normalized),
            "rejected_records": rejected,
        }
        return normalized

    def close(self) -> None:
        """Close the underlying HTTP session."""
        self.session.close()

    def __enter__(self) -> "AISDataAdapter":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
