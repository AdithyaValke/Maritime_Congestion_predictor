"""Dashboard data loading, generation, scraping, and shared analysis helpers."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analytics.congestion import CongestionAnalyzer
from models.port_terminal import PortTerminal
from scrapers.port_scraper import ChennaiScraper, JNPTScraper
from storage.file_manager import SnapshotFileManager


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = BASE_DIR / "data" / "vessel_data.json"


def load_included_data() -> list[dict[str, Any]]:
    """Load the repository's sample JSON records."""
    with DATA_FILE.open("r", encoding="utf-8") as file:
        records = json.load(file)
    if not isinstance(records, list):
        raise ValueError("Included vessel data must be a JSON array")
    return records


def generate_synthetic_data(count: int = 40, seed: int = 42) -> list[dict[str, Any]]:
    """Build deterministic demonstration records, including explicit wait data."""
    rng = np.random.default_rng(seed)
    ports = [("JNPT", "JNPT Main Terminal", 4), ("Chennai", "Chennai Port Terminal", 3)]
    base = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    vessels: list[dict[str, Any]] = []
    for index in range(count):
        port, terminal, _ = ports[index % len(ports)]
        scheduled = base - timedelta(days=int(rng.integers(1, 45)))
        scheduled += timedelta(hours=int(rng.integers(0, 24)))
        delay_minutes = int(rng.integers(-30, 360))
        actual = scheduled + timedelta(minutes=delay_minutes)
        wait_hours = float(max(0.0, rng.normal(3.5, 2.0)))
        berth_start = actual + timedelta(hours=wait_hours)
        turnaround = float(rng.uniform(5, 20))
        departure = berth_start + timedelta(hours=turnaround)
        vessels.append({
            "vessel_name": f"Demo Vessel {index + 1:03d}",
            "port": port,
            "terminal_name": terminal,
            "imo": None,
            "mmsi": None,
            "draft": f"{rng.uniform(8, 15):.1f} m",
            "berth": f"B{int(rng.integers(1, ports[index % 2][2] + 1))}",
            "scheduled_arrival": scheduled.isoformat(),
            "actual_arrival": actual.isoformat(),
            "scheduled_departure": (
                scheduled + timedelta(hours=turnaround)
            ).isoformat(),
            "actual_departure": departure.isoformat(),
            "berth_start": berth_start.isoformat(),
            "actual_berth_start": berth_start.isoformat(),
            "actual_berth_end": departure.isoformat(),
            "waiting_time_hours": round(wait_hours, 2),
            "wait_observed_at": berth_start.isoformat(),
        })
    return vessels


def prepare_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Apply shared analytics columns to a detached view of records."""
    analyzer = CongestionAnalyzer(records)
    analyzer.calculate_arrival_delay()
    analyzer.calculate_turnaround()
    analyzer.calculate_waiting_time()
    return analyzer.df


def filter_records_by_port(
    records: list[dict[str, Any]], port: str | None
) -> list[dict[str, Any]]:
    """Filter one displayed dataset by port without modifying its history."""
    if port is None:
        return list(records)
    return [record for record in records
            if str(record.get("port", "")).casefold() == port.casefold()]


def scrape_configured_port(
    port: str,
    terminal_name: str,
    endpoint: str,
    capacity: int,
) -> tuple[list[dict[str, Any]], dict[str, int | float]]:
    """Scrape one user-configured public endpoint and return records and stats."""
    terminal = PortTerminal(port, terminal_name, capacity, endpoint)
    scraper_class = JNPTScraper if port.casefold() == "jnpt" else ChennaiScraper
    with scraper_class(terminal=terminal) as scraper:
        records = scraper.scrape()
        return records, scraper.request_metrics


def save_records(
    records: list[dict[str, Any]], source: str
) -> tuple[Path, dict[str, Any]]:
    """Persist records as raw and processed history through existing storage."""
    manager = SnapshotFileManager()
    path = manager.save_snapshot(records, source=source)
    snapshot_id = path.stem.removeprefix("snapshot_")
    metadata = manager.get_snapshot_metadata(snapshot_id) or {}
    return path, metadata


def configured_capacities(records: list[dict[str, Any]]) -> dict[str, int]:
    """Provide known default capacities for the included port examples."""
    known = {"JNPT": 4, "Chennai": 3}
    ports = {str(row.get("port")) for row in records if row.get("port")}
    return {port: known[port] for port in ports if port in known}


def reporting_window(
    records: list[dict[str, Any]],
) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """Return a one-day window around the most recent available arrival."""
    if not records:
        return None
    frame = pd.DataFrame(records)
    columns = [
        name
        for name in ("actual_arrival", "scheduled_arrival")
        if name in frame
    ]
    if not columns:
        return None
    times = pd.concat(
        [pd.to_datetime(frame[name], utc=True, errors="coerce") for name in columns],
        ignore_index=True,
    ).dropna()
    if times.empty:
        return None
    end = times.max().ceil("h")
    return end - pd.Timedelta(days=1), end


def terminal_capacity_form_defaults(port: str) -> tuple[str, int]:
    """Return existing sample configuration where known."""
    if port == "JNPT":
        return "JNPT Main Terminal", 4
    return "Chennai Port Terminal", 3

