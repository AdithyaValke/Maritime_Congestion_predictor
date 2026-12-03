"""Validated, encapsulated representation of a vessel call."""

import math
import re
from typing import Any, Mapping

from exceptions import DataValidationError


_MISSING_VALUES = {"", "not found", "none", "null", "n/a", "na"}


def _optional_text(value: Any) -> str | None:
    """Normalize empty and common placeholder values to ``None``."""
    if value is None:
        return None
    result = str(value).strip()
    return None if result.casefold() in _MISSING_VALUES else result


class Vessel:
    """A vessel call with validated identifiers and draft.

    The original six positional arguments remain supported. Missing optional
    values are represented by ``None``; IMO and MMSI are stored as digits.
    """

    def __init__(
        self,
        vessel_name: str | None = None,
        port: str | None = None,
        imo: str | int | None = None,
        mmsi: str | int | None = None,
        draft: str | int | float | None = None,
        berth: str | None = None,
        *,
        scheduled_arrival: str | None = None,
        actual_arrival: str | None = None,
        scheduled_departure: str | None = None,
        actual_departure: str | None = None,
    ) -> None:
        self._vessel_name = _optional_text(vessel_name)
        self._port = _optional_text(port)
        self._imo = self._validate_imo(imo)
        self._mmsi = self._validate_mmsi(mmsi)
        self._draft = self._validate_draft(draft)
        self._berth = _optional_text(berth)
        self._scheduled_arrival = _optional_text(scheduled_arrival)
        self._actual_arrival = _optional_text(actual_arrival)
        self._scheduled_departure = _optional_text(scheduled_departure)
        self._actual_departure = _optional_text(actual_departure)

    @staticmethod
    def _validate_imo(value: str | int | None) -> str | None:
        """Validate an IMO number, including its check digit."""
        text = _optional_text(value)
        if text is None:
            return None
        digits = re.sub(r"^IMO\s*", "", text, flags=re.IGNORECASE)
        if not re.fullmatch(r"\d{7}", digits):
            raise DataValidationError("IMO must contain exactly seven digits")
        weighted_sum = sum(
            int(digit) * weight
            for digit, weight in zip(digits[:6], range(7, 1, -1))
        )
        check_digit = weighted_sum % 10
        if check_digit != int(digits[-1]):
            raise DataValidationError("IMO check digit is invalid")
        return digits

    @staticmethod
    def _validate_mmsi(value: str | int | None) -> str | None:
        """Validate that an MMSI consists of exactly nine digits."""
        text = _optional_text(value)
        if text is None:
            return None
        if not re.fullmatch(r"\d{9}", text):
            raise DataValidationError("MMSI must contain exactly nine digits")
        return text

    @staticmethod
    def _validate_draft(value: str | int | float | None) -> float | None:
        """Normalize draft values to positive metres."""
        text = _optional_text(value)
        if text is None:
            return None
        match = re.fullmatch(
            r"(\d+(?:[.,]\d+)?)\s*(m|metres?|meters?|ft|feet|foot)?",
            text,
            re.IGNORECASE,
        )
        if not match:
            raise DataValidationError(
                "Draft must be a positive number, optionally followed by metres"
            )
        number = float(match.group(1).replace(",", "."))
        unit = (match.group(2) or "m").casefold()
        if unit in {"ft", "feet", "foot"}:
            number *= 0.3048
        if not math.isfinite(number) or number <= 0:
            raise DataValidationError("Draft must be a positive finite number")
        return number

    @property
    def vessel_name(self) -> str | None:
        """Vessel name, or ``None`` when unavailable."""
        return self._vessel_name

    @vessel_name.setter
    def vessel_name(self, value: str | None) -> None:
        self._vessel_name = _optional_text(value)

    @property
    def port(self) -> str | None:
        """Port name, or ``None`` when unavailable."""
        return self._port

    @port.setter
    def port(self, value: str | None) -> None:
        self._port = _optional_text(value)

    @property
    def imo(self) -> str | None:
        """Validated seven-digit IMO number, or ``None``."""
        return self._imo

    @imo.setter
    def imo(self, value: str | int | None) -> None:
        self._imo = self._validate_imo(value)

    @property
    def mmsi(self) -> str | None:
        """Validated nine-digit MMSI, or ``None``."""
        return self._mmsi

    @mmsi.setter
    def mmsi(self, value: str | int | None) -> None:
        self._mmsi = self._validate_mmsi(value)

    @property
    def draft(self) -> float | None:
        """Draft in metres, or ``None`` when unavailable."""
        return self._draft

    @draft.setter
    def draft(self, value: str | int | float | None) -> None:
        self._draft = self._validate_draft(value)

    @property
    def berth(self) -> str | None:
        """Assigned berth, or ``None`` when unavailable."""
        return self._berth

    @berth.setter
    def berth(self, value: str | None) -> None:
        self._berth = _optional_text(value)

    @property
    def scheduled_arrival(self) -> str | None:
        """Scheduled arrival time in the source representation."""
        return self._scheduled_arrival

    @scheduled_arrival.setter
    def scheduled_arrival(self, value: str | None) -> None:
        self._scheduled_arrival = _optional_text(value)

    @property
    def actual_arrival(self) -> str | None:
        """Actual arrival time in the source representation."""
        return self._actual_arrival

    @actual_arrival.setter
    def actual_arrival(self, value: str | None) -> None:
        self._actual_arrival = _optional_text(value)

    @property
    def scheduled_departure(self) -> str | None:
        """Scheduled departure time in the source representation."""
        return self._scheduled_departure

    @scheduled_departure.setter
    def scheduled_departure(self, value: str | None) -> None:
        self._scheduled_departure = _optional_text(value)

    @property
    def actual_departure(self) -> str | None:
        """Actual departure time in the source representation."""
        return self._actual_departure

    @actual_departure.setter
    def actual_departure(self, value: str | None) -> None:
        self._actual_departure = _optional_text(value)

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> "Vessel":
        """Create a vessel from a record using the project's JSON keys."""
        return cls(**{key: record.get(key) for key in (
            "vessel_name", "port", "imo", "mmsi", "draft", "berth",
            "scheduled_arrival", "actual_arrival", "scheduled_departure",
            "actual_departure",
        )})

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible record using the existing schema."""
        return {
            "vessel_name": self._vessel_name,
            "port": self._port,
            "imo": f"IMO {self._imo}" if self._imo is not None else None,
            "mmsi": self._mmsi,
            "draft": f"{self._draft:g} m" if self._draft is not None else None,
            "scheduled_arrival": self._scheduled_arrival,
            "actual_arrival": self._actual_arrival,
            "scheduled_departure": self._scheduled_departure,
            "actual_departure": self._actual_departure,
            "berth": self._berth,
        }

    def display_details(self) -> None:
        """Print a human-readable summary, retaining the old helper method."""
        for label, value in (
            ("Vessel Name", self.vessel_name), ("Port", self.port),
            ("IMO", self.imo), ("MMSI", self.mmsi), ("Draft", self.draft),
            ("Berth", self.berth),
        ):
            print(f"{label}: {value if value is not None else 'Not available'}")
