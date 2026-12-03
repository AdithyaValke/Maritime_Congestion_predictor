"""Matplotlib chart helpers for the Streamlit dashboard."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def arrival_delay_chart(frame: pd.DataFrame) -> plt.Figure | None:
    """Plot vessel-level arrival delay in hours."""
    required = {"vessel_name", "arrival_delay_hours"}
    if not required.issubset(frame.columns):
        return None
    plotted = frame.dropna(subset=["arrival_delay_hours"])
    if plotted.empty:
        return None
    fig, axis = plt.subplots(figsize=(10, 4))
    colors = np.where(plotted["arrival_delay_hours"] >= 0, "#168aad", "#5eaaa8")
    axis.bar(plotted["vessel_name"], plotted["arrival_delay_hours"], color=colors)
    axis.axhline(0, color="#52606d", linewidth=0.8)
    axis.set(title="Vessel arrival delay", ylabel="Hours", xlabel="Vessel")
    axis.tick_params(axis="x", labelrotation=35)
    fig.tight_layout()
    return fig


def port_congestion_chart(summary: pd.DataFrame) -> plt.Figure | None:
    """Compare mean arrival delay and traffic by port."""
    if summary.empty or "port" not in summary:
        return None
    fig, axis = plt.subplots(figsize=(7, 4))
    values = summary.get(
        "average_arrival_delay_hours",
        pd.Series(index=summary.index, dtype=float),
    )
    axis.bar(summary["port"], values, color="#168aad", label="Mean arrival delay (h)")
    axis.set_ylabel("Mean arrival delay (hours)")
    axis.set_title("Port congestion comparison")
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    return fig


def berth_occupancy_chart(by_port: dict[str, dict[str, Any]]) -> plt.Figure | None:
    """Plot calculated BOR only for ports with required interval data."""
    valid = {
        port: row["ratio_percent"]
        for port, row in by_port.items()
        if row.get("ratio_percent") is not None
    }
    if not valid:
        return None
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.bar(list(valid), list(valid.values()), color="#2a9d8f")
    axis.set(ylabel="BOR (%)", title="Berth occupancy ratio")
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    return fig


def delay_time_series_chart(frame: pd.DataFrame) -> plt.Figure | None:
    """Plot daily mean arrival delay over time."""
    if not {"actual_arrival", "arrival_delay_hours"}.issubset(frame.columns):
        return None
    plotted = frame.copy()
    plotted["actual_arrival"] = pd.to_datetime(
        plotted["actual_arrival"], utc=True, errors="coerce"
    )
    plotted = plotted.dropna(subset=["actual_arrival", "arrival_delay_hours"])
    if plotted.empty:
        return None
    daily = (
        plotted.set_index("actual_arrival")["arrival_delay_hours"]
        .resample("D")
        .mean()
    )
    fig, axis = plt.subplots(figsize=(8, 4))
    axis.plot(daily.index, daily.values, marker="o", color="#168aad")
    axis.set(ylabel="Mean arrival delay (hours)", title="Arrival delay trend")
    axis.grid(alpha=0.2)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def waiting_comparison_chart(predictions: pd.DataFrame) -> plt.Figure | None:
    """Compare actual and baseline predicted waiting values if available."""
    required = {"predicted_wait_hours", "actual_wait_hours"}
    if not required.issubset(predictions.columns):
        return None
    plotted = predictions.dropna(subset=list(required))
    if plotted.empty:
        return None
    fig, axis = plt.subplots(figsize=(8, 4))
    positions = np.arange(len(plotted))
    axis.plot(positions, plotted["actual_wait_hours"], marker="o", label="Actual")
    axis.plot(
        positions,
        plotted["predicted_wait_hours"],
        marker="o",
        label="Rolling baseline estimate",
    )
    axis.set(xlabel="Chronological test observation", ylabel="Waiting time (hours)")
    axis.set_title("Actual vs predicted waiting time")
    axis.legend()
    axis.grid(alpha=0.2)
    fig.tight_layout()
    return fig
