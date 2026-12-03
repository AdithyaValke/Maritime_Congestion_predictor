
"""Matplotlib charts built from the shared congestion analytics layer."""

import matplotlib.pyplot as plt

from analytics.congestion import CongestionAnalyzer


class CongestionVisualizer:
    """Create charts without duplicating analytical formulas."""

    def __init__(
        self,
        data,
        berth_capacities=None,
        reporting_window=None,
    ):
        """Initialize the visualizer with records and optional BOR inputs."""
        self.analyzer = CongestionAnalyzer(data)
        self.df = self.analyzer.df
        self.berth_capacities = berth_capacities
        self.reporting_window = reporting_window
        self.df["arrival_delay"] = self.analyzer.calculate_arrival_delay()

    # Graph 1: Vessel arrival delays
    def plot_arrival_delays(self):
        """Display a vessel arrival delay chart when rows have data."""
        if "vessel_name" not in self.df:
            print("Arrival-delay plot unavailable: vessel names are missing.")
            return
        plotted = self.df.dropna(subset=["arrival_delay"])
        if plotted.empty:
            print("Arrival-delay plot unavailable: valid arrival pairs are missing.")
            return
        _, axis = plt.subplots(figsize=(9, 5))
        axis.bar(plotted["vessel_name"], plotted["arrival_delay"])
        axis.set_title("Vessel Arrival Delays")
        axis.set_xlabel("Vessel Name")
        axis.set_ylabel("Delay (Hours)")
        axis.tick_params(axis="x", labelrotation=20)
        plt.tight_layout()
        plt.show()

    # Graph 2: Berth utilization
    def plot_berth_utilization(
        self, reporting_window=None, berth_capacities=None
    ):
        """Plot actual interval BOR; missing configuration/data stays unavailable."""
        analyzer = CongestionAnalyzer(
            self.df,
            berth_capacities=berth_capacities or self.berth_capacities,
            reporting_window=reporting_window or self.reporting_window,
        )
        result = analyzer.calculate_berth_occupancy()
        valid = {
            port: details["ratio_percent"]
            for port, details in result["by_port"].items()
            if details["ratio_percent"] is not None
        }
        if not valid:
            print("Berth occupancy plot unavailable:", result["reason"])
            return

        plt.figure(figsize=(7, 5))

        plt.bar(list(valid), list(valid.values()))

        plt.title("Port Berth Occupancy Ratio")
        plt.xlabel("Port")
        plt.ylabel("Berth Occupancy Ratio (%)")
        plt.ylim(bottom=0)
        plt.tight_layout()
        plt.show()


