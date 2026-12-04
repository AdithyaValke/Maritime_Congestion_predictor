"""Conservative extraction of Paradip's official daily traffic PDF."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from io import BytesIO
import re
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup
from pypdf import PdfReader

from exceptions import DataValidationError, ScrapingError
from models.port_terminal import PortTerminal
from models.vessel import Vessel
from scrapers.port_scraper import BasePortScraper


class ParadipScraper(BasePortScraper):
    """Fetch the latest listed report; preserve source event meanings."""

    _HEADER = re.compile(r"HELD ON DT:\s*(\d{2}-\d{2}-\d{4})")
    _WORKING = re.compile(r"^\s*(\S+)\s+((?:MV|MT)\.\s+.+?)\s{2,}(\d{2}:\d{2})\s+(\d{2}:\d{2})\s+(\d{2}:\d{2})\b")

    def __init__(self, terminal: PortTerminal | None = None, *, known_report_urls=(), **kwargs):
        super().__init__(terminal or PortTerminal("Paradip", "Paradip Port Authority", None), **kwargs)
        self.known_report_urls = set(known_report_urls)
        self.report_url: str | None = None

    def _dated_time(self, date_text: str, clock: str, report_date: datetime) -> datetime | None:
        """Resolve DD-MM across year boundaries against the report date."""
        try:
            day, month = map(int, re.split(r"[-/]", date_text)[:2])
            hour, minute = map(int, clock.split(":"))
            choices = [datetime(year, month, day, hour, minute,
                                tzinfo=self.source_timezone).astimezone(timezone.utc)
                       for year in (report_date.year - 1, report_date.year, report_date.year + 1)]
        except ValueError:
            return None
        return min(choices, key=lambda value: abs((value - report_date).total_seconds()))

    def parse_report_pdf(self, text: str, source_url: str) -> list[dict]:
        match = self._HEADER.search(text)
        if not match or "A. WORKING VESSELS" not in text or "D. BERTHING MOVEMENTS" not in text:
            raise ScrapingError("Unsupported Paradip daily traffic report layout")
        report_date = datetime.strptime(match.group(1), "%d-%m-%Y").replace(
            tzinfo=self.source_timezone
        )
        # The report explicitly states its working-vessel snapshot is at 0600.
        as_of = (report_date + timedelta(hours=6)).astimezone(timezone.utc)
        working = text.split("A. WORKING VESSELS", 1)[1].split("B. VESSELS WAITING", 1)[0]
        rows: list[dict] = []
        rows_seen = 0
        lines = working.splitlines()
        terminal_name = self.terminal.terminal_name
        for index, line in enumerate(lines[:-1]):
            if line.strip() in {"OIL JETTY", "IRON ORE BERTH", "COAL BERTH",
                                "EAST QUAY", "SOUTH QUAY", "CENTRAL QUAY",
                                "MULTI PURPOSE BERTH", "FERTLIZER BERTH"}:
                terminal_name = line.strip()
            found = self._WORKING.match(line)
            if not found:
                continue
            rows_seen += 1
            berth, vessel_name, arrival_clock, ready_clock, berth_clock = found.groups()
            next_line = lines[index + 1]
            dates = re.findall(r"\b\d{2}-\d{2}\b", next_line)
            if len(dates) < 3:
                continue
            arrival, ready, berthed = (self._dated_time(date, clock, report_date)
                                       for date, clock in zip(dates[:3],
                                           (arrival_clock, ready_clock, berth_clock)))
            if any(value is None or value > as_of for value in (arrival, ready, berthed)):
                continue
            if not (arrival <= ready <= berthed):
                continue
            # The three vessel-size numbers follow the cargo description.
            sizes = re.search(r"\s{2,}\d+(?:\.\d+)?\s{2,}\d+(?:\.\d+)?\s{2,}(\d+(?:\.\d+)?)\s{2,}", next_line)
            draft = None if sizes is None else float(sizes.group(1))
            try:
                vessel = Vessel(vessel_name=vessel_name.strip(), port="Paradip",
                                berth=berth, draft=draft if draft and draft > 0 else None)
            except DataValidationError:
                continue
            row = vessel.to_dict()
            row.update({"terminal_name": terminal_name,
                        "actual_arrival": arrival.isoformat(),
                        "ready_time": ready.isoformat(),
                        "actual_berth_start": berthed.isoformat()})
            times = re.findall(r"\b\d{2}:\d{2}\b", line)
            if len(times) >= 4 and len(dates) >= 4:
                etd = self._dated_time(dates[3], times[3], report_date)
                if etd and etd >= berthed:
                    row["scheduled_departure"] = etd.isoformat()
            # SLD is an actual sailed event only if its time precedes the
            # report snapshot. An unqualified ETD/SLD column is an estimate.
            sailed = re.search(r"\bSLD:\s*(\d{2}:\d{2}|\d{4})\s*(?:\((\d{2}/\d{2})\))?", line + " " + next_line)
            if sailed:
                date = sailed.group(2) or (dates[3] if len(dates) >= 4 else None)
                clock = sailed.group(1)
                if ":" not in clock:
                    clock = clock[:2] + ":" + clock[2:]
                departure = self._dated_time(date, clock, report_date) if date else None
                if departure and berthed <= departure <= as_of:
                    row["actual_departure"] = departure.isoformat()
            rows.append(row)
        # Section D contains planned as well as past movements. Its SAILS and
        # BERTHS labels do not, by themselves, confirm that an event occurred.
        if not rows:
            raise ScrapingError("No valid vessel events in Paradip daily traffic report")
        timestamp = as_of.isoformat()
        for row in rows:
            row.update({"source_name": "Paradip Daily Traffic Report",
                        "source_url": source_url,
                        "report_timestamp": timestamp,
                        "observation_type": "actual/scheduled",
                        "field_observation_types": {key: ("scheduled" if key == "scheduled_departure" else "actual")
                                                    for key in ("actual_arrival", "ready_time", "actual_berth_start", "actual_departure", "scheduled_departure")
                                                    if row.get(key)}})
        self.parse_metrics = {"rows_seen": rows_seen, "valid_records": len(rows),
                              "rejected_records": rows_seen - len(rows)}
        return rows

    def parse_vessels(self, html: str) -> list[dict]:
        raise ScrapingError("Paradip source requires an official PDF report")

    def scrape(self, url: str | None = None) -> list[dict]:
        archive = url or self.terminal.endpoint
        if not archive:
            raise ScrapingError("Paradip traffic archive URL is not configured")
        if urlsplit(archive).hostname not in {"paradipport.gov.in", "www.paradipport.gov.in"}:
            raise ScrapingError("Paradip archive must be on the official domain")
        page = self.fetch_page(archive)
        soup = BeautifulSoup(page, "html.parser")
        candidates = []
        for link in soup.select("a[href]"):
            row = link.find_parent("tr")
            label = row.get_text(" ", strip=True) if row else ""
            date = re.search(r"Daily Traffic Report for\s*(\d{2}/\d{2}/\d{2})", label, re.I)
            if date and link.get("href", "").lower().split("?", 1)[0].endswith(".pdf"):
                candidates.append((datetime.strptime(date.group(1), "%d/%m/%y"), urljoin(archive, link["href"])))
        if not candidates:
            raise ScrapingError("No official daily traffic PDF link found in Paradip archive")
        date, report_url = max(candidates)
        self.report_url = report_url
        age = (datetime.now(self.source_timezone).date() - date.date()).days
        if age < 0 or age > 7:
            raise ScrapingError("Latest Paradip report date is outside the current seven-day window")
        if report_url in self.known_report_urls:
            return []
        if urlsplit(report_url).hostname not in {"paradipport.gov.in", "www.paradipport.gov.in"}:
            raise ScrapingError("Paradip report link leaves the official domain")
        self._check_robots(report_url)
        response = self._request(report_url)
        if not response.content.startswith(b"%PDF") or len(response.content) > 2_000_000:
            raise ScrapingError("Paradip report response is not a PDF")
        text = "\n".join(page.extract_text(extraction_mode="layout") or ""
                         for page in PdfReader(BytesIO(response.content)).pages)
        header = self._HEADER.search(text)
        if not header or datetime.strptime(header.group(1), "%d-%m-%Y").date() != date.date():
            raise ScrapingError("Paradip PDF report date does not match archive listing")
        return self.parse_report_pdf(text, report_url)
