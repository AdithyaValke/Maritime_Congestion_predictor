"""Configurable, robots-aware scrapers for public port schedule pages."""

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from io import StringIO
from io import BytesIO
import logging
import re
import time
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit, urlunsplit
from urllib.parse import urljoin
from urllib.robotparser import RobotFileParser

import pandas as pd
import requests
from bs4 import BeautifulSoup
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from exceptions import DataValidationError, ScrapingError
from models.port_terminal import PortTerminal
from models.vessel import Vessel
from parser.regex_parser import MaritimeRegexParser


logger = logging.getLogger("maritime.live")
_USER_AGENT = "MaritimeCongestionPredictor/1.0"


class BasePortScraper(ABC):
    """Common HTTP, retry, robots.txt, metrics, and table parsing behavior.

    Supply a public schedule endpoint through ``PortTerminal.endpoint`` only
    after confirming the site terms permit access. Robots rules and a minimum
    request interval are enforced by the scraper.
    """

    def __init__(
        self,
        terminal: PortTerminal,
        timeout: float = 15.0,
        max_retries: int = 3,
        backoff_factor: float = 0.5,
        min_request_interval: float = 1.0,
        session: requests.Session | None = None,
        user_agent: str = _USER_AGENT,
        source_timezone: str = "Asia/Kolkata",
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if backoff_factor < 0 or min_request_interval < 0:
            raise ValueError("backoff and request interval cannot be negative")
        self.terminal = terminal
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.min_request_interval = min_request_interval
        self.session = session or requests.Session()
        self.user_agent = user_agent
        try:
            self.source_timezone = ZoneInfo(source_timezone)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Unknown source timezone: {source_timezone}") from exc
        self.session.headers.update({"User-Agent": user_agent})
        self._attempted_requests = 0
        self._successful_requests = 0
        self._failed_requests = 0
        self._robots_cache: dict[str, RobotFileParser | None] = {}
        self._last_request_at = 0.0
        self.parse_metrics: dict[str, int] = {
            "rows_seen": 0, "valid_records": 0, "rejected_records": 0
        }

    @property
    def request_metrics(self) -> dict[str, int | float]:
        """Return a snapshot of request counts and the crawl success rate."""
        attempted = self._attempted_requests
        succeeded = self._successful_requests
        return {
            "attempted_requests": attempted,
            "successful_requests": succeeded,
            "failed_requests": self._failed_requests,
            "crawl_success_rate": succeeded / attempted if attempted else 0.0,
        }

    @property
    def crawl_success_rate(self) -> float:
        """Return successful HTTP requests divided by all attempted requests."""
        return float(self.request_metrics["crawl_success_rate"])

    def close(self) -> None:
        """Close the underlying HTTP session."""
        self.session.close()

    def __enter__(self) -> "BasePortScraper":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _wait_for_request_slot(self) -> None:
        """Enforce a conservative minimum gap between HTTP requests."""
        elapsed = time.monotonic() - self._last_request_at
        delay = self.min_request_interval - elapsed
        if delay > 0:
            time.sleep(delay)
        self._last_request_at = time.monotonic()

    def _request(self, url: str, *, robots_request: bool = False) -> requests.Response:
        """Perform a counted request with bounded retries and exponential backoff."""
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._wait_for_request_slot()
            self._attempted_requests += 1
            try:
                response = self.session.get(url, timeout=self.timeout)
                status = response.status_code
                accepted = 200 <= status < 300 or (robots_request and status == 404)
                logger.info(
                    "http_request_completed",
                    extra={
                        "event": "http_request_completed",
                        "port": self.terminal.port_name,
                        "source_url": url,
                        "http_status": status,
                        "request_attempt": attempt + 1,
                        "status": "success" if accepted else "failed",
                    },
                )
                if accepted:
                    self._successful_requests += 1
                    return response
                response.raise_for_status()
                error = ScrapingError(f"Unexpected HTTP status {status} for {url}")
                raise error
            except requests.RequestException as exc:
                self._failed_requests += 1
                last_error = exc
                status = getattr(getattr(exc, "response", None), "status_code", None)
                logger.warning(
                    "http_request_failed",
                    extra={
                        "event": "http_request_failed",
                        "port": self.terminal.port_name,
                        "source_url": url,
                        "http_status": status,
                        "request_attempt": attempt + 1,
                    },
                )
                if status is not None and status < 500 and status != 429:
                    break
            except ScrapingError as exc:
                self._failed_requests += 1
                last_error = exc
                if status < 500 and status != 429:
                    break

            if attempt < self.max_retries:
                delay = self.backoff_factor * (2 ** attempt)
                logger.warning(
                    "Request to %s failed (%s); retrying in %.2f seconds",
                    url,
                    last_error,
                    delay,
                )
                time.sleep(delay)

        logger.error("Request to %s failed after retries: %s", url, last_error)
        if isinstance(last_error, requests.HTTPError):
            status = getattr(getattr(last_error, "response", None), "status_code", None)
            message = f"HTTP request failed for {url} (status {status}): {last_error}"
        elif isinstance(last_error, ScrapingError):
            message = f"HTTP request failed for {url}: {last_error}"
        else:
            message = f"Network request failed for {url}: {last_error}"
        raise ScrapingError(message) from last_error

    @staticmethod
    def _origin(url: str) -> str:
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"} or not parts.netloc:
            raise ScrapingError("Schedule URL must be an absolute HTTP or HTTPS URL")
        return urlunsplit((parts.scheme, parts.netloc, "", "", ""))

    def _check_robots(self, url: str) -> None:
        """Check robots.txt and fail closed if it blocks or cannot be verified."""
        origin = self._origin(url)
        if origin not in self._robots_cache:
            robots_url = f"{origin}/robots.txt"
            try:
                response = self._request(robots_url, robots_request=True)
            except ScrapingError as exc:
                raise ScrapingError(
                    f"Robots check failed for {url}; could not retrieve {robots_url}: {exc}"
                ) from exc
            if response.status_code == 404:
                self._robots_cache[origin] = None
            else:
                parser = RobotFileParser()
                parser.set_url(robots_url)
                parser.parse(response.text.splitlines())
                self._robots_cache[origin] = parser
        parser = self._robots_cache[origin]
        if parser is not None and not parser.can_fetch(self.user_agent, url):
            logger.warning("robots.txt disallows schedule URL %s", url)
            raise ScrapingError(f"robots.txt disallows scraping {url}")

    def fetch_page(self, url: str) -> str:
        """Fetch configured static HTML after robots.txt permission checks."""
        self._origin(url)
        self._check_robots(url)
        response = self._request(url)
        content_type = response.headers.get("Content-Type", "").casefold()
        if not response.text.strip():
            raise ScrapingError(
                f"Empty response body for schedule URL {url} (HTTP {response.status_code})"
            )
        if "pdf" in content_type or urlsplit(url).path.casefold().endswith(".pdf"):
            raise ScrapingError(
                f"{url} publishes a PDF schedule; "
                "this scraper supports static HTML only"
            )
        if "html" not in content_type and content_type:
            raise ScrapingError(
                f"Unexpected response content type {content_type!r} for {url}; expected HTML"
            )
        return response.text

    def scrape(self, url: str | None = None) -> list[dict[str, Any]]:
        """Fetch and normalize one configured public schedule page."""
        target = url or self.terminal.endpoint
        if not target:
            raise ScrapingError(
                f"No public schedule URL configured for {self.terminal.port_name} / "
                f"{self.terminal.terminal_name}"
            )
        html = self.fetch_page(target)
        scraped_at = datetime.now(timezone.utc).isoformat()
        records = self.parse_vessels(html)
        for record in records:
            record["scraped_at"] = scraped_at
            record["source_url"] = target
            record.setdefault("source_name", self.terminal.terminal_name)
            record.setdefault("observation_type", "scheduled")
            record.setdefault("event_timestamp", record.get("actual_berth_start") or
                              record.get("actual_arrival") or record.get("scheduled_arrival"))
            record["field_observation_types"] = {
                key: ("actual" if key.startswith("actual_") else "scheduled")
                for key, value in record.items()
                if value is not None and key in {
                    "actual_arrival", "actual_departure", "actual_berth_start",
                    "expected_completion", "scheduled_arrival", "scheduled_departure",
                    "movement_time",
                }
            }
        return records

    @staticmethod
    def _normalize_header(value: Any) -> str:
        """Make table headings comparable across port pages."""
        return "".join(char for char in str(value).casefold() if char.isalnum())

    @classmethod
    def read_html_tables(cls, html: str) -> list[tuple[list[str], list[list[str]]]]:
        """Read HTML tables with pandas while preserving identifiers as strings."""
        soup = BeautifulSoup(html, "html.parser")
        tables: list[tuple[list[str], list[list[str]]]] = []
        for table in soup.find_all("table"):
            raw_rows = table.find_all("tr")
            max_cells = max(
                (len(row.find_all(["th", "td"], recursive=False)) for row in raw_rows),
                default=0,
            )
            converters = {
                index: (lambda value: str(value).strip())
                for index in range(max_cells)
            }
            try:
                frames = pd.read_html(
                    StringIO(str(table)),
                    displayed_only=False,
                    converters=converters,
                )
            except (ValueError, ImportError) as exc:
                logger.debug("pandas could not parse an HTML table: %s", exc)
                continue
            for frame in frames:
                if frame.empty and not len(frame.columns):
                    continue
                headers = [str(column).strip() for column in frame.columns]
                rows: list[list[str]] = []
                for values in frame.itertuples(index=False, name=None):
                    rows.append([
                        "" if pd.isna(value) else str(value).strip()
                        for value in values
                    ])
                tables.append((headers, rows))
        return tables

    @classmethod
    def build_records(
        cls,
        headers: list[str],
        rows: Iterable[list[str]],
        aliases: Mapping[str, tuple[str, ...]],
        terminal: PortTerminal,
        source_timezone: ZoneInfo,
    ) -> list[dict[str, Any]]:
        """Normalize one table and validate output records against Vessel."""
        normalized_headers = [cls._normalize_header(header) for header in headers]
        positions: dict[str, int] = {}
        for field, field_aliases in aliases.items():
            for alias in field_aliases:
                normalized_alias = cls._normalize_header(alias)
                if normalized_alias in normalized_headers:
                    positions[field] = normalized_headers.index(normalized_alias)
                    break

        if "vessel_name" not in positions:
            raise ScrapingError(
                f"Changed or unsupported table structure at {terminal.port_name}: "
                "no vessel-name column was found"
            )

        missing_fields = sorted(set(aliases) - set(positions))
        if missing_fields:
            logger.info(
                "Schedule table for %s omits columns: %s",
                terminal.port_name,
                ", ".join(missing_fields),
            )

        def get_value(row: list[str], field: str) -> str | None:
            index = positions.get(field)
            if index is None or index >= len(row):
                return None
            value = row[index].strip()
            missing = {"", "nan", "none", "n/a", "-"}
            return None if value.casefold() in missing else value

        def normalize_timestamp(value: str | None, field: str) -> str | None:
            if value is None:
                return None
            try:
                parsed = regex_parser.extract_eta(f"ETA: {value}")
            except DataValidationError:
                logger.warning(
                    "Invalid %s timestamp %r for %s; storing it as missing",
                    field,
                    value,
                    terminal.port_name,
                )
                return None
            return parsed.isoformat() if parsed is not None else None

        regex_parser = MaritimeRegexParser(default_timezone=source_timezone)

        def normalize_identifier(value: str | None, field: str) -> str | None:
            if value is None:
                return None
            label = "IMO" if field == "imo" else "MMSI"
            prefix_pattern = (
                rf"^{label}(?:\s*(?:number|no\.?))?\s*[:=#-]?\s*"
            )
            value = re.sub(
                prefix_pattern, "", value, flags=re.IGNORECASE
            )
            parsed = (
                regex_parser.extract_imo(f"{label}: {value}")
                if field == "imo"
                else regex_parser.extract_mmsi(f"{label}: {value}")
            )
            return parsed

        def normalize_draft(value: str | None) -> float | None:
            if value is None:
                return None
            return regex_parser.extract_draft(f"Draft: {value}")

        def normalize_schedule(value: str | None, field: str) -> str | None:
            if value is None:
                return None
            try:
                parsed = (
                    regex_parser.extract_eta(f"ETA: {value}")
                    if field == "eta"
                    else regex_parser.extract_etd(f"ETD: {value}")
                )
            except DataValidationError as exc:
                logger.warning(
                    "Invalid %s timestamp %r for %s: %s",
                    field, value, terminal.port_name, exc,
                )
                return None
            return parsed.isoformat() if parsed is not None else None

        records: list[dict[str, Any]] = []
        current_terminal = terminal.terminal_name
        for row_number, row in enumerate(rows, start=2):
            if not any(value.strip() for value in row):
                continue
            row_terminal = get_value(row, "terminal_name")
            if row_terminal:
                current_terminal = row_terminal
            try:
                record = {
                    "vessel_name": get_value(row, "vessel_name"),
                    "port": get_value(row, "port") or terminal.port_name,
                    "terminal_name": current_terminal,
                    "imo": normalize_identifier(get_value(row, "imo"), "imo"),
                    "mmsi": normalize_identifier(get_value(row, "mmsi"), "mmsi"),
                    "berth": get_value(row, "berth"),
                    "draft": normalize_draft(get_value(row, "draft")),
                    "scheduled_arrival": normalize_schedule(
                        get_value(row, "scheduled_arrival"), "eta"
                    ),
                    "scheduled_departure": normalize_schedule(
                        get_value(row, "scheduled_departure"), "etd"
                    ),
                    "actual_arrival": normalize_timestamp(
                        get_value(row, "actual_arrival"), "actual arrival"
                    ),
                    "actual_departure": normalize_timestamp(
                        get_value(row, "actual_departure"), "actual departure"
                    ),
                    "actual_berth_start": normalize_timestamp(
                        get_value(row, "actual_berth_start"), "actual berth start"
                    ),
                    "expected_completion": normalize_timestamp(
                        get_value(row, "expected_completion"), "expected completion"
                    ),
                    "movement_time": normalize_timestamp(get_value(row, "movement_time"), "movement time"),
                    "from_berth": get_value(row, "from_berth"),
                    "to_berth": get_value(row, "to_berth"),
                    "movement_type": get_value(row, "movement_type"),
                    "berthing_status": get_value(row, "berthing_status"),
                    "voyage_number": get_value(row, "voyage_number"),
                    "cargo": get_value(row, "cargo"),
                    "preferred_berth": get_value(row, "preferred_berth"),
                    "anchorage_arrival": normalize_timestamp(get_value(row, "anchorage_arrival"), "anchorage arrival"),
                    "ready_time": normalize_timestamp(get_value(row, "ready_time"), "ready time"),
                }
            except DataValidationError as exc:
                logger.warning(
                    "Skipping vessel row %d for %s due to invalid maritime data: %s",
                    row_number, terminal.port_name, exc,
                )
                continue
            if not record["vessel_name"]:
                logger.warning(
                    "Skipping vessel row %d for %s because its name is missing",
                    row_number,
                    terminal.port_name,
                )
                continue
            try:
                vessel = Vessel.from_dict(record)
            except DataValidationError as exc:
                logger.warning(
                    "Skipping invalid vessel row %d for %s: %s",
                    row_number,
                    terminal.port_name,
                    exc,
                )
                continue
            normalized = vessel.to_dict()
            normalized["terminal_name"] = record["terminal_name"]
            for optional_field in (
                "actual_berth_start", "expected_completion", "movement_time",
                "from_berth", "to_berth", "movement_type", "berthing_status",
                "voyage_number", "cargo", "preferred_berth", "anchorage_arrival",
                "ready_time", "berthing_status"
            ):
                if record[optional_field] is not None:
                    normalized[optional_field] = record[optional_field]
            records.append(normalized)

        if not records:
            raise ScrapingError(
                f"No valid vessel records found for {terminal.port_name}"
            )
        return records

    def parse_port_schedule(
        self, html: str, aliases: Mapping[str, tuple[str, ...]]
    ) -> list[dict[str, Any]]:
        """Select a supported vessel table and return normalized records."""
        for headers, rows in self.read_html_tables(html):
            if any(
                self._normalize_header(alias)
                in {self._normalize_header(header) for header in headers}
                for alias in aliases["vessel_name"]
            ):
                rows_seen = sum(
                    any(value.strip() for value in row) for row in rows
                )
                try:
                    records = self.build_records(
                        headers, rows, aliases, self.terminal, self.source_timezone
                    )
                except ScrapingError:
                    self.parse_metrics = {
                        "rows_seen": rows_seen,
                        "valid_records": 0,
                        "rejected_records": rows_seen,
                    }
                    raise
                self.parse_metrics = {
                    "rows_seen": rows_seen,
                    "valid_records": len(records),
                    "rejected_records": max(
                        0, rows_seen - len(records)
                    ),
                }
                return records
        soup = BeautifulSoup(html, "html.parser")
        if soup.find("a", href=re.compile(r"\.pdf(?:$|[?#])", re.IGNORECASE)):
            detail = "The page links to a PDF schedule; PDF parsing is unsupported."
        elif soup.find_all("script"):
            detail = "The schedule may require JavaScript rendering."
        else:
            detail = "No static HTML vessel table was found."
        raise ScrapingError(
            f"Parsing failed for {self.terminal.port_name} schedule: {detail} "
            "No recognized static vessel table was found; the source structure may have changed."
        )

    @abstractmethod
    def parse_vessels(self, html: str) -> list[dict[str, Any]]:
        """Parse port-specific table headings into the shared record schema."""
        raise NotImplementedError


class JNPTScraper(BasePortScraper):
    """Scraper for JNPT schedule tables using common JNPT headings."""

    def __init__(
        self,
        terminal: PortTerminal | None = None,
        timeout: float = 15.0,
        max_retries: int = 3,
        backoff_factor: float = 0.5,
        min_request_interval: float = 1.0,
        session: requests.Session | None = None,
        user_agent: str = _USER_AGENT,
        source_timezone: str = "Asia/Kolkata",
        status_report_endpoint: str | None = None,
    ) -> None:
        super().__init__(
            terminal or PortTerminal("JNPT", "JNPT Main Terminal", 4),
            timeout,
            max_retries,
            backoff_factor,
            min_request_interval,
            session,
            user_agent,
            source_timezone,
        )
        self.status_report_endpoint = status_report_endpoint

    def scrape(self, url: str | None = None) -> list[dict[str, Any]]:
        records = super().scrape(url)
        if not self.status_report_endpoint:
            return records
        try:
            html = self.fetch_page(self.status_report_endpoint)
            soup = BeautifulSoup(html, "html.parser")
            pdf_links = soup.find_all("a", href=re.compile(r"\.pdf(?:$|[?#])", re.I))
            # The official landing page links other JNPA PDFs before the
            # current status report. Select the specifically named report.
            link = next((a for a in pdf_links
                         if "daily_status" in str(a.get("href", "")).casefold()), None)
            if link is None:
                link = next((a for a in pdf_links
                             if a.get_text(" ", strip=True).casefold() == "view"), None)
            if link is None:
                raise ScrapingError("JNPA status page contains no Daily Status PDF link")
            pdf_url = urljoin(self.status_report_endpoint, str(link.get("href")))
            self._check_robots(pdf_url)
            response = self._request(pdf_url)
            from pypdf import PdfReader
            text = "\n".join(page.extract_text(extraction_mode="layout") or "" for page in PdfReader(BytesIO(response.content)).pages)
            records.extend(self.parse_status_report(text, pdf_url))
        except Exception as exc:
            # The optional source does not invalidate the successful daily report.
            logger.warning("JNPA status report unavailable: %s", exc)
            self.status_report_error = str(exc)
        return records

    def parse_status_report(self, text: str, source_url: str) -> list[dict[str, Any]]:
        """Parse the JNPA report's published seven-column text layout."""
        normalized_text = self._normalize_header(text)
        if not all(label in normalized_text for label in ("terminal", "berthno", "viano", "vesselname")):
            raise ScrapingError("Unrecognized JNPA status report layout")
        rows = []
        for line in text.splitlines():
            columns = [part.strip() for part in re.split(r"\s{2,}", line.strip()) if part.strip()]
            if len(columns) < 7:
                continue
            terminal, berth, voyage, vessel, cargo = columns[:5]
            berthed, completion = columns[-2:]
            date_pattern = r"\d{1,2}[-/][A-Za-z0-9]{1,9}[-/]\d{2,4}\s+\d{1,2}:\d{2}"
            if not re.fullmatch(date_pattern, berthed) or not re.fullmatch(date_pattern, completion):
                continue
            try:
                vessel = Vessel.from_dict({"vessel_name": vessel, "berth": berth})
                regex_parser = MaritimeRegexParser(default_timezone=self.source_timezone)
                berthed_iso = regex_parser.extract_eta(f"ETA: {berthed}").isoformat()
                completion_iso = regex_parser.extract_eta(f"ETA: {completion}").isoformat()
            except (DataValidationError, AttributeError, TypeError, ValueError) as exc:
                logger.warning("Skipping invalid JNPA status row: %s", exc)
                continue
            rows.append({"port": "JNPT", "terminal_name": terminal, "berth": berth,
                         "voyage_number": voyage, "vessel_name": vessel.vessel_name, "cargo": cargo,
                         "actual_berth_start": berthed_iso, "expected_completion": completion_iso,
                         "source_url": source_url, "source_name": "JNPA Daily Status Report",
                         "scraped_at": datetime.now(timezone.utc).isoformat(),
                         "event_timestamp": berthed_iso, "observation_type": "actual/scheduled",
                         "field_observation_types": {"actual_berth_start": "actual",
                                                      "expected_completion": "scheduled"}})
        return rows

    def parse_vessels(self, html: str) -> list[dict[str, Any]]:
        """Parse JNPT ETA/ETD, vessel, berth, and identifier headings."""
        aliases = {
            "vessel_name": ("vessel name", "vessel", "ship name"),
            "port": ("port", "port name"),
            "terminal_name": ("terminal", "terminal name"),
            "imo": ("imo", "imo number", "imo no"),
            "mmsi": ("mmsi", "mmsi number", "mmsi no"),
            "draft": ("draft", "draft (m)", "draft m"),
            "berth": ("berth", "berth no", "berth number"),
            "scheduled_arrival": ("eta", "scheduled arrival", "arrival time"),
            "scheduled_departure": ("etd", "scheduled departure", "departure time"),
            "actual_arrival": ("actual arrival", "arrived at"),
            "actual_departure": ("actual departure", "departed at"),
            "actual_berth_start": ("berthed on", "berth start"),
            "expected_completion": ("expected completion", "expected completion time"),
            "voyage_number": ("via no", "voyage no", "voyage number"),
            "cargo": ("cargo-commodity", "cargo commodity", "cargo"),
        }
        return self.parse_port_schedule(html, aliases)


class ChennaiScraper(BasePortScraper):
    """Scraper for Chennai vessel movement table headings."""

    def __init__(
        self,
        terminal: PortTerminal | None = None,
        timeout: float = 15.0,
        max_retries: int = 3,
        backoff_factor: float = 0.5,
        min_request_interval: float = 1.0,
        session: requests.Session | None = None,
        user_agent: str = _USER_AGENT,
        source_timezone: str = "Asia/Kolkata",
    ) -> None:
        super().__init__(
            terminal or PortTerminal("Chennai", "Chennai Port Terminal", 3),
            timeout,
            max_retries,
            backoff_factor,
            min_request_interval,
            session,
            user_agent,
            source_timezone,
        )

    def parse_vessels(self, html: str) -> list[dict[str, Any]]:
        """Parse Chennai ship, arrival, departure, and allocated-berth labels."""
        aliases = {
            "vessel_name": ("ship name", "vessel name", "ship"),
            "port": ("port", "port name"),
            "terminal_name": ("terminal", "terminal name"),
            "imo": ("imo no", "imo number", "imo"),
            "mmsi": ("mmsi no", "mmsi number", "mmsi"),
            "draft": ("draft in metres", "draft (m)", "draft"),
            "berth": ("allocated berth", "berth", "berth no"),
            "scheduled_arrival": ("arrival", "arrival time", "eta"),
            "scheduled_departure": ("departure", "departure time", "etd"),
            "actual_arrival": ("actual arrival", "arrived at"),
            "actual_departure": ("actual departure", "departed at"),
            "movement_time": ("movement time",),
            "from_berth": ("from berth",),
            "to_berth": ("to berth",),
            "movement_type": ("movement type",),
            "berthing_status": ("berthing status",),
            "preferred_berth": ("preferred berth",),
            "anchorage_arrival": ("anchorage arrival",),
            "ready_time": ("ready time",),
        }
        try:
            return self.parse_port_schedule(html, aliases)
        except ScrapingError as exc:
            soup = BeautifulSoup(html, "html.parser")
            visible_text = soup.get_text(" ", strip=True)
            scripts = [str(tag.get("src", "")) for tag in soup.find_all("script")]
            has_app_bundle = any(
                re.search(r"(?:^|/)(?:main|runtime|polyfills)\.[^/]+\.js$", src)
                for src in scripts
            )
            if not soup.find("table") and len(visible_text) < 100 and has_app_bundle:
                raise ScrapingError(
                    "Parsing failed for Chennai schedule: the HTTP HTML response is a "
                    "JavaScript application shell with no visible vessel schedule. "
                    "The schedule data is not present in the static response."
                ) from exc
            raise

    def parse_report_pdf(self, text: str, source_url: str,
                         report_name: str = "Chennai Port PDF report") -> list[dict[str, Any]]:
        """Parse labeled vessel fields from extracted Chennai PDF text.

        Report layouts vary, so this intentionally accepts labeled records only
        and leaves unrecognized/missing values as ``None``.
        """
        aliases = {
            "vessel_name": ("vessel name", "ship name", "vessel"),
            "movement_time": ("movement time",), "from_berth": ("from berth",),
            "to_berth": ("to berth",), "movement_type": ("movement type",),
            "berthing_status": ("berthing status", "status"),
            "actual_arrival": ("actual arrival", "port arrival", "arrival at port"),
            "actual_berth_start": ("berthed on", "actual berth start"),
            "berth": ("berth", "allocated berth", "berth no"),
            "draft": ("draft", "draft (m)"), "scheduled_departure": ("etd", "departure"),
            "expected_completion": ("expected completion", "expected completion time"),
            "preferred_berth": ("preferred berth",),
            "anchorage_arrival": ("anchorage arrival",), "ready_time": ("ready time",),
        }
        records: list[dict[str, Any]] = []
        for block in re.split(r"\n\s*\n", text):
            values: dict[str, str] = {}
            for line in block.splitlines():
                match = re.match(r"\s*([^:]{2,50})\s*:\s*(.*?)\s*$", line)
                if match:
                    values[self._normalize_header(match.group(1))] = match.group(2)
            record: dict[str, Any] = {field: None for field in aliases}
            for field, field_aliases in aliases.items():
                value = next((values[self._normalize_header(alias)]
                              for alias in field_aliases
                              if self._normalize_header(alias) in values), None)
                if value:
                    if field in {"movement_time", "actual_arrival", "actual_berth_start",
                                 "scheduled_departure", "expected_completion",
                                 "anchorage_arrival", "ready_time"}:
                        value = re.sub(
                            r"(?<=\d)-(?=[A-Za-z])|(?<=[A-Za-z])-(?=\d)",
                            " ", value,
                        )
                    record[field] = value
            if not record["vessel_name"]:
                continue
            try:
                normalized = self.build_records(
                    [*record], [[value or "" for value in record.values()]],
                    {field: (field,) for field in record},
                    self.terminal, self.source_timezone,
                )[0]
            except ScrapingError:
                continue
            normalized.update({"port": self.terminal.port_name,
                           "terminal_name": self.terminal.terminal_name,
                           "source_name": report_name, "source_url": source_url,
                           "scraped_at": datetime.now(timezone.utc).isoformat(),
                           "observation_type": "actual/scheduled",
                           "event_timestamp": normalized.get("movement_time") or normalized.get("actual_berth_start") or normalized.get("actual_arrival"),
                           "field_observation_types": {k: ("actual" if k in {"actual_arrival", "actual_berth_start"} else "scheduled")
                                                       for k in ("movement_time", "actual_arrival", "actual_berth_start", "scheduled_departure", "expected_completion")
                                                       if normalized.get(k)}})
            records.append(normalized)
        return records
