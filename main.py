"""Command-line entry point for the maritime congestion predictor."""

import json
from pathlib import Path

import pandas as pd

from analytics.congestion import CongestionAnalyzer
from analytics.prediction import CongestionPredictor
from analytics.visualization import CongestionVisualizer
from models.vessel import Vessel
from parser.regex_parser import VesselParser
from scrapers.port_scraper import ChennaiScraper, JNPTScraper
from storage.file_manager import SnapshotFileManager


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "vessel_data.json"


def main() -> None:
    """Run the existing sample-data reports and demonstrations."""
    with DATA_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    df = pd.DataFrame(data)
    print("\n===== MARITIME PORT CONGESTION PREDICTOR =====")
    print("\n===== VESSEL DETAILS =====")
    print(df[["vessel_name", "port", "imo", "berth"]])

    df["scheduled_arrival"] = pd.to_datetime(df["scheduled_arrival"])
    df["actual_arrival"] = pd.to_datetime(df["actual_arrival"])
    df["arrival_delay"] = (
        df["actual_arrival"] - df["scheduled_arrival"]
    ).dt.total_seconds() / 3600
    print("\n===== VESSEL ARRIVAL DELAYS =====")
    print(df[["vessel_name", "arrival_delay"]])

    vessels = [Vessel.from_dict(item) for item in data]
    print("\n===== OOP VESSEL OBJECT DETAILS =====")
    for vessel in vessels:
        print("\n-------------------------")
        vessel.display_details()
    print("\nTOTAL VESSELS:", len(vessels))
    print("\nDATA LOADED SUCCESSFULLY!")

    print("\n===== SCRAPER CONFIGURATION =====")
    for scraper in (JNPTScraper(), ChennaiScraper()):
        print(
            f"{type(scraper).__name__}: {scraper.terminal.port_name} / "
            f"{scraper.terminal.terminal_name}"
        )
    print("Configure a terminal endpoint to run a live scrape.")

    print("\n===== REGEX DATA EXTRACTION =====")
    parser = VesselParser()
    sample_text = """IMO: 9876543
MMSI: 123456789
Draft: 12.5 m
ETA: 2026-12-01 08:00
ETD: 2026-12-01 16:00"""
    print("IMO:", parser.extract_imo(sample_text))
    print("MMSI:", parser.extract_mmsi(sample_text))
    print("Draft:", parser.extract_draft(sample_text))
    print("ETA:", parser.extract_eta(sample_text))
    print("ETD:", parser.extract_etd(sample_text))

    print("\n===== FILE STORAGE =====")
    file_manager = SnapshotFileManager()
    file_manager.save_data(vessels)
    file_manager.read_history()

    print("\n===== ANALYTICS MODULE =====")
    analyzer = CongestionAnalyzer(data)
    analyzer.display_report()
    analyzer.calculate_berth_utilization()

    print("\n===== DATA VISUALIZATION =====")
    visualizer = CongestionVisualizer(data)
    visualizer.plot_arrival_delays()
    visualizer.plot_berth_utilization()

    print("\n===== PREDICTION MODULE =====")
    CongestionPredictor(data).predict_port_congestion()


if __name__ == "__main__":
    main()
