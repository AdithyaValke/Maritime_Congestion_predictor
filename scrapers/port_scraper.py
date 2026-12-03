"""Configurable, robots-aware scrapers for public port schedule pages."""

from abc import ABC, abstractmethod
from io import StringIO
import logging
import re
import time
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import pandas as pd
import requests
from bs4 import BeautifulSoup

from exceptions import DataValidationError, ScrapingError
from models.port_terminal import PortTerminal
from models.vessel import Vessel


logger = logging.getLogger(__name__)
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
        self.session.headers.update({"User-Agent": _USER_AGENT})
        self._attempted_requests = 0
        self._successful_requests = 0
        self._failed_requests = 0
        self._robots_cache: dict[str, RobotFileParser | None] = {}
        self._last_request_at = 0.0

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
        raise ScrapingError(f"Request failed for {url}: {last_error}") from last_error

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
            response = self._request(robots_url, robots_request=True)
            if response.status_code == 404:
                self._robots_cache[origin] = None
            else:
                parser = RobotFileParser()
                parser.set_url(robots_url)
                parser.parse(response.text.splitlines())
                self._robots_cache[origin] = parser
        parser = self._robots_cache[origin]
        if parser is not None and not parser.can_fetch(_USER_AGENT, url):
            logger.warning("robots.txt disallows schedule URL %s", url)
            raise ScrapingError(f"robots.txt disallows scraping {url}")

    def fetch_page(self, url: str) -> str:
        """Fetch configured static HTML after robots.txt permission checks."""
        self._origin(url)
        self._check_robots(url)
        response = self._request(url)
        content_type = response.headers.get("Content-Type", "").casefold()
        if "pdf" in content_type or urlsplit(url).path.casefold().endswith(".pdf"):
            raise ScrapingError(
                f"{url} publishes a PDF schedule; "
                "this scraper supports static HTML only"
            )
        if "html" not in content_type and content_type:
            raise ScrapingError(
                f"Unsupported schedule content type {content_type!r}; expected HTML"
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
        return self.parse_vessels(html)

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
            parsed = pd.to_datetime(value, errors="coerce")
            if pd.isna(parsed):
                logger.warning(
                    "Invalid %s timestamp %r for %s; storing it as missing",
                    field,
                    value,
                    terminal.port_name,
                )
                return None
            return parsed.isoformat(sep=" ")

        records: list[dict[str, Any]] = []
        for row_number, row in enumerate(rows, start=2):
            if not any(value.strip() for value in row):
                continue
            record = {
                "vessel_name": get_value(row, "vessel_name"),
                "port": get_value(row, "port") or terminal.port_name,
                "terminal_name": (
                    get_value(row, "terminal_name") or terminal.terminal_name
                ),
                "imo": get_value(row, "imo"),
                "mmsi": get_value(row, "mmsi"),
                "berth": get_value(row, "berth"),
                "draft": get_value(row, "draft"),
                "scheduled_arrival": normalize_timestamp(
                    get_value(row, "scheduled_arrival"), "scheduled arrival"
                ),
                "scheduled_departure": normalize_timestamp(
                    get_value(row, "scheduled_departure"), "scheduled departure"
                ),
                "actual_arrival": None,
                "actual_departure": None,
            }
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
                return self.build_records(headers, rows, aliases, self.terminal)
        soup = BeautifulSoup(html, "html.parser")
        if soup.find("a", href=re.compile(r"\.pdf(?:$|[?#])", re.IGNORECASE)):
            detail = "The page links to a PDF schedule; PDF parsing is unsupported."
        elif soup.find_all("script"):
            detail = "The schedule may require JavaScript rendering."
        else:
            detail = "No static HTML vessel table was found."
        raise ScrapingError(
            f"Could not parse {self.terminal.port_name} schedule. {detail} "
            "Check whether the public page structure has changed."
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
    ) -> None:
        super().__init__(
            terminal or PortTerminal("JNPT", "JNPT Main Terminal", 4),
            timeout,
            max_retries,
            backoff_factor,
            min_request_interval,
            session,
        )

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
    ) -> None:
        super().__init__(
            terminal or PortTerminal("Chennai", "Chennai Port Terminal", 3),
            timeout,
            max_retries,
            backoff_factor,
            min_request_interval,
            session,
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
        }
        return self.parse_port_schedule(html, aliases)
