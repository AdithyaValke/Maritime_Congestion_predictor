"""Regex extraction and validation for maritime identifiers and schedules."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone, tzinfo
import math
import re
from typing import Any

from exceptions import DataValidationError


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """Machine-readable details for one invalid parsed field."""

    field: str
    value: str
    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        """Return the issue as a plain dictionary."""
        return asdict(self)


class FieldValidationError(DataValidationError):
    """Raised when one present field cannot be validated."""

    def __init__(self, issue: ValidationIssue) -> None:
        self.issue = issue
        self.field = issue.field
        self.value = issue.value
        self.code = issue.code
        self.message = issue.message
        super().__init__(f"{issue.field}: {issue.message}")

    def to_dict(self) -> dict[str, str]:
        """Return structured field, input, code, and message details."""
        return self.issue.to_dict()


class MaritimeParseError(DataValidationError):
    """Aggregate one or more structured field-validation issues."""

    def __init__(self, issues: list[ValidationIssue]) -> None:
        self.issues = tuple(issues)
        super().__init__(
            "; ".join(f"{issue.field}: {issue.message}" for issue in issues)
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the aggregate error in a serializable structure."""
        return {"errors": [issue.to_dict() for issue in self.issues]}


class MaritimeRegexParser:
    """Extract IMO, MMSI, draft, ETA and ETD from unstructured text.

    Naive timestamps are interpreted in ``default_timezone``. All returned
    datetimes are converted to UTC so downstream comparisons are consistent.
    Missing or empty labels produce ``None``; malformed present values raise
    :class:`FieldValidationError` from an extractor or
    :class:`MaritimeParseError` from :meth:`parse`.
    """

    _IMO_PATTERN = re.compile(
        r"\bIMO(?:\s*(?:number|no\.?))?[ \t]*(?:[:=#][ \t]*|[-–][ \t]*|[ \t]+)"
        r"(?P<value>[^\r\n,;|]*)",
        re.IGNORECASE,
    )
    _MMSI_PATTERN = re.compile(
        r"\bMMSI(?:\s*(?:number|no\.?))?[ \t]*(?:[:=#][ \t]*|[-–][ \t]*|[ \t]+)"
        r"(?P<value>[^\r\n,;|]*)",
        re.IGNORECASE,
    )
    _DRAFT_PATTERN = re.compile(
        r"\b(?:vessel[ \t]+)?draft(?:[ \t]*\([^)]*\))?[ \t]*"
        r"(?:[:=#][ \t]*|[-–][ \t]*|[ \t]+)(?P<value>[^\r\n;|]*)",
        re.IGNORECASE,
    )
    _ETA_PATTERN = re.compile(
        r"\bETA[ \t]*(?:[:=#][ \t]*|[-–][ \t]*|[ \t]+)"
        r"(?P<value>[^\r\n;|]*)",
        re.IGNORECASE,
    )
    _ETD_PATTERN = re.compile(
        r"\bETD[ \t]*(?:[:=#][ \t]*|[-–][ \t]*|[ \t]+)"
        r"(?P<value>[^\r\n;|]*)",
        re.IGNORECASE,
    )
    _NEXT_FIELD_PATTERN = re.compile(
        r"\b(?:IMO|MMSI|(?:vessel\s+)?draft|ETA|ETD)\b"
        r"(?:\s*(?:number|no\.?))?\s*[:=#-]?\s*",
        re.IGNORECASE,
    )
    _DRAFT_VALUE_PATTERN = re.compile(
        r"(?P<number>[+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+))\s*"
        r"(?P<unit>m|metres?|meters?|ft|feet|foot|')?\s*",
        re.IGNORECASE,
    )
    _TIMESTAMP_FORMATS = (
        "%Y-%m-%d %H:%M:%S%z",
        "%Y-%m-%d %H:%M%z",
        "%d-%m-%Y %H:%M:%S%z",
        "%d-%m-%Y %H:%M%z",
        "%d-%m-%Y %H:%M:%S %z",
        "%d-%m-%Y %H:%M %z",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%Y %H:%M",
        "%d/%m/%Y %H:%M:%S%z",
        "%d/%m/%Y %H:%M%z",
        "%d/%m/%Y %H:%M:%S %z",
        "%d/%m/%Y %H:%M %z",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%d %b %Y %H:%M:%S%z",
        "%d %b %Y %H:%M%z",
        "%d %b %Y %H:%M:%S %z",
        "%d %b %Y %H:%M %z",
        "%d %B %Y %H:%M:%S%z",
        "%d %B %Y %H:%M%z",
        "%d %B %Y %H:%M:%S %z",
        "%d %B %Y %H:%M %z",
        "%d %b %Y %H:%M:%S",
        "%d %b %Y %H:%M",
        "%d %B %Y %H:%M:%S",
        "%d %B %Y %H:%M",
    )

    def __init__(self, default_timezone: tzinfo = timezone.utc) -> None:
        """Create a parser with the timezone used for naive schedule times."""
        self.default_timezone = default_timezone

    @staticmethod
    def _issue(field: str, value: str, code: str, message: str) -> FieldValidationError:
        return FieldValidationError(
            ValidationIssue(field=field, value=value, code=code, message=message)
        )

    @staticmethod
    def _capture(pattern: re.Pattern[str], text: str) -> str | None:
        match = pattern.search(text)
        if not match:
            return None
        value = match.group("value")
        next_field = MaritimeRegexParser._NEXT_FIELD_PATTERN.search(value)
        if next_field:
            value = value[:next_field.start()]
        value = value.strip().rstrip(".,")
        return value or None

    def extract_imo(self, text: str) -> str | None:
        """Extract an IMO number and validate its seven-digit check digit."""
        raw = self._capture(self._IMO_PATTERN, text)
        if raw is None:
            return None
        digits = re.sub(r"[\s-]", "", raw)
        if not re.fullmatch(r"\d{7}", digits):
            raise self._issue(
                "imo", raw, "invalid_format", "IMO must contain seven digits"
            )
        weighted_sum = sum(
            int(digit) * weight
            for digit, weight in zip(digits[:6], range(7, 1, -1))
        )
        if weighted_sum % 10 != int(digits[-1]):
            raise self._issue(
                "imo", raw, "invalid_check_digit", "IMO check digit is invalid"
            )
        return digits

    def extract_mmsi(self, text: str) -> str | None:
        """Extract a nine-digit MMSI and validate format only.

        Passing this check confirms only the identifier's shape; it does not
        prove that the MMSI is allocated to or identifies a particular vessel.
        """
        raw = self._capture(self._MMSI_PATTERN, text)
        if raw is None:
            return None
        digits = re.sub(r"[\s-]", "", raw)
        if not re.fullmatch(r"\d{9}", digits):
            raise self._issue(
                "mmsi", raw, "invalid_format", "MMSI must contain nine digits"
            )
        return digits

    def extract_draft(self, text: str) -> float | None:
        """Extract a positive draft and normalize metres or feet to metres."""
        raw = self._capture(self._DRAFT_PATTERN, text)
        if raw is None:
            return None
        match = self._DRAFT_VALUE_PATTERN.fullmatch(raw.strip())
        if not match:
            raise self._issue(
                "draft",
                raw,
                "invalid_format",
                "Draft must be a number with an optional unit",
            )
        number_text = match.group("number").replace(",", ".")
        try:
            number = float(number_text)
        except ValueError as exc:
            raise self._issue(
                "draft", raw, "invalid_format", "Draft is not a valid number"
            ) from exc
        if not math.isfinite(number) or number <= 0:
            raise self._issue(
                "draft", raw, "out_of_range", "Draft must be a positive finite value"
            )
        unit = (match.group("unit") or "m").casefold()
        if unit in {"ft", "feet", "foot", "'"}:
            number *= 0.3048
        if number > 100:
            raise self._issue(
                "draft", raw, "out_of_range", "Draft cannot exceed 100 metres"
            )
        return number

    def _extract_timestamp(
        self, text: str, pattern: re.Pattern[str], field: str
    ) -> datetime | None:
        raw = self._capture(pattern, text)
        if raw is None:
            return None
        candidate = raw.strip()
        tokens = candidate.split()
        candidates = [candidate] + [
            " ".join(tokens[:end]) for end in range(len(tokens) - 1, 0, -1)
        ]
        parsed: datetime | None = None
        for timestamp_candidate in candidates:
            if not re.search(r"\d{1,2}:\d{2}", timestamp_candidate):
                continue
            # Accept ISO-8601, including its T separator and Z suffix.
            try:
                parsed = datetime.fromisoformat(
                    timestamp_candidate.replace("Z", "+00:00")
                )
            except ValueError:
                parsed = None
            if parsed is not None:
                break
            for date_format in self._TIMESTAMP_FORMATS:
                try:
                    parsed = datetime.strptime(timestamp_candidate, date_format)
                    break
                except ValueError:
                    continue
            if parsed is not None:
                break
        if parsed is None:
            raise self._issue(
                field,
                raw,
                "invalid_timestamp",
                "Timestamp is unsupported or contains an impossible date/time",
            )
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=self.default_timezone)
        return parsed.astimezone(timezone.utc)

    def extract_eta(self, text: str) -> datetime | None:
        """Extract ETA as a timezone-aware datetime normalized to UTC."""
        return self._extract_timestamp(text, self._ETA_PATTERN, "eta")

    def extract_etd(self, text: str) -> datetime | None:
        """Extract ETD as a timezone-aware datetime normalized to UTC."""
        return self._extract_timestamp(text, self._ETD_PATTERN, "etd")

    def parse(self, text: str) -> dict[str, str | float | datetime | None]:
        """Parse all supported fields, aggregating structured validation errors."""
        parsed: dict[str, str | float | datetime | None] = {}
        issues: list[ValidationIssue] = []
        for field, extractor in (
            ("imo", self.extract_imo),
            ("mmsi", self.extract_mmsi),
            ("draft", self.extract_draft),
            ("eta", self.extract_eta),
            ("etd", self.extract_etd),
        ):
            try:
                parsed[field] = extractor(text)
            except FieldValidationError as exc:
                issues.append(exc.issue)
                parsed[field] = None
        if issues:
            raise MaritimeParseError(issues)
        return parsed


# Keep the original import path and class name available to existing callers.
VesselParser = MaritimeRegexParser
