"""Vectorized port delay, turnaround, berth occupancy, and congestion analysis."""

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


NANOSECONDS_PER_HOUR = 3_600_000_000_000


@dataclass(frozen=True, slots=True)
class CongestionScoreConfig:
    """Weights and scales for the configurable 0–100 severity score.

    Formula: ``sum(weight_i * normalized_component_i)``. Waiting time is
    normalized against ``max_waiting_hours``; berth occupancy is already a
    percentage; arrival intensity is arrivals/day against
    ``max_arrivals_per_day``. Positive component weights are normalized to sum
    to one. A score is unavailable if a positively weighted input is missing.
    """

    weights: Mapping[str, float] = field(default_factory=lambda: {
        "waiting_time": 0.4,
        "berth_occupancy": 0.4,
        "arrival_intensity": 0.2,
    })
    max_waiting_hours: float = 24.0
    max_arrivals_per_day: float = 20.0

    def __post_init__(self) -> None:
        required = {"waiting_time", "berth_occupancy", "arrival_intensity"}
        if set(self.weights) != required:
            raise ValueError(f"weights must contain exactly {sorted(required)}")
        values = list(self.weights.values())
        if any(not np.isfinite(value) or value < 0 for value in values):
            raise ValueError("score weights must be finite and non-negative")
        if sum(values) <= 0:
            raise ValueError("at least one score weight must be positive")
        if self.max_waiting_hours <= 0 or self.max_arrivals_per_day <= 0:
            raise ValueError("score normalization limits must be positive")


def _utc_timestamp(value: Any) -> pd.Timestamp | None:
    """Convert a timestamp to UTC, returning ``None`` for invalid values."""
    if value is None or value is pd.NaT:
        return None
    parsed = pd.to_datetime(value, utc=True, errors="coerce")
    return None if pd.isna(parsed) else pd.Timestamp(parsed)


class CongestionAnalyzer:
    """Analyze vessel calls without inferring unavailable operational fields."""

    def __init__(
        self,
        data: Sequence[Mapping[str, Any]] | pd.DataFrame,
        berth_capacities: Mapping[str, int] | None = None,
        reporting_window: tuple[Any, Any] | None = None,
        score_config: CongestionScoreConfig | None = None,
    ) -> None:
        self.df = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        self.berth_capacities = dict(berth_capacities or {})
        self.reporting_window = reporting_window
        self.score_config = score_config or CongestionScoreConfig()
        self.berth_occupancy: dict[str, Any] = {
            "overall": None,
            "by_port": {},
            "reason": "Berth occupancy has not been calculated",
        }
        self.congestion_assessment: dict[str, Any] = {}

    @staticmethod
    def _datetime_column(frame: pd.DataFrame, column: str) -> pd.Series:
        """Return a UTC datetime series, using NaT for missing/invalid cells."""
        if column not in frame:
            return pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
        return pd.to_datetime(frame[column], utc=True, errors="coerce")

    @staticmethod
    def _hours_between(
        end: pd.Series, start: pd.Series, index: pd.Index
    ) -> pd.Series:
        """Subtract datetime arrays with NumPy and preserve missing values."""
        end_ns = end.array.as_unit("ns").asi8
        start_ns = start.array.as_unit("ns").asi8
        valid = (end_ns != np.iinfo(np.int64).min) & (
            start_ns != np.iinfo(np.int64).min
        )
        output = np.full(len(index), np.nan, dtype=np.float64)
        delta_ns = np.subtract(end_ns[valid], start_ns[valid])
        output[valid] = delta_ns.astype(np.float64) / NANOSECONDS_PER_HOUR
        return pd.Series(output, index=index, dtype="float64")

    def calculate_arrival_delay(self) -> pd.Series:
        """Calculate ``actual_arrival - scheduled_arrival`` in hours."""
        scheduled = self._datetime_column(self.df, "scheduled_arrival")
        actual = self._datetime_column(self.df, "actual_arrival")
        delay = self._hours_between(actual, scheduled, self.df.index)
        self.df["arrival_delay_hours"] = delay
        # Retain the former dataframe column name for existing reports.
        self.df["arrival_delay"] = delay
        return delay

    def calculate_turnaround(self) -> pd.Series:
        """Calculate actual vessel turnaround duration in hours per call."""
        arrival = self._datetime_column(self.df, "actual_arrival")
        departure = self._datetime_column(self.df, "actual_departure")
        turnaround = self._hours_between(departure, arrival, self.df.index)
        self.df["turnaround_time_hours"] = turnaround
        return turnaround

    def calculate_turnaround_delay(self) -> pd.Series:
        """Calculate actual turnaround minus scheduled turnaround in hours."""
        actual = self.calculate_turnaround()
        scheduled_arrival = self._datetime_column(self.df, "scheduled_arrival")
        scheduled_departure = self._datetime_column(self.df, "scheduled_departure")
        scheduled = self._hours_between(
            scheduled_departure, scheduled_arrival, self.df.index
        )
        delay = actual - scheduled
        self.df["turnaround_delay_hours"] = delay
        return delay

    def calculate_average_turnaround_time(self) -> float | None:
        """Return the mean actual turnaround duration, or ``None`` without pairs."""
        values = self.calculate_turnaround().to_numpy(dtype=np.float64)
        finite = values[np.isfinite(values) & (values >= 0)]
        return float(np.mean(finite)) if finite.size else None

    def calculate_waiting_time(self) -> pd.Series:
        """Return known waiting time in hours, without substituting arrival delay.

        Accepted explicit fields are ``waiting_time_hours``,
        ``actual_waiting_time_hours``, and ``wait_time_hours``. Otherwise a
        wait is derived only when an actual berth-start timestamp and an
        actual-arrival timestamp are both present.
        """
        explicit_values: pd.Series | None = None
        for column in (
            "waiting_time_hours",
            "actual_waiting_time_hours",
            "wait_time_hours",
        ):
            if column in self.df:
                values = pd.to_numeric(self.df[column], errors="coerce")
                values = values.where(np.isfinite(values) & (values >= 0))
                explicit_values = values
                break

        berth_start_column = next(
            (
                name
                for name in ("actual_berth_start", "berth_start")
                if name in self.df
            ),
            None,
        )
        if berth_start_column is None:
            derived_values = pd.Series(
                np.nan, index=self.df.index, dtype="float64"
            )
        else:
            actual_arrival = self._datetime_column(self.df, "actual_arrival")
            berth_start = self._datetime_column(self.df, berth_start_column)
            derived_values = self._hours_between(
                berth_start, actual_arrival, self.df.index
            )
            derived_values = derived_values.where(derived_values >= 0)
        result = (
            derived_values
            if explicit_values is None
            else explicit_values.fillna(derived_values)
        )
        self.df["waiting_time_hours"] = result
        return result

    def _window(
        self, reporting_window: tuple[Any, Any] | None
    ) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        """Validate and normalize an explicit reporting window to UTC."""
        window = reporting_window or self.reporting_window
        if window is None or len(window) != 2:
            return None
        start = _utc_timestamp(window[0])
        end = _utc_timestamp(window[1])
        if start is None or end is None or start >= end:
            raise ValueError("reporting window must have valid start < end timestamps")
        return start, end

    @staticmethod
    def _merge_intervals(intervals: list[tuple[pd.Timestamp, pd.Timestamp]]) -> float:
        """Merge overlapping or touching intervals and return occupied hours."""
        if not intervals:
            return 0.0
        intervals.sort(key=lambda interval: interval[0])
        merged_start, merged_end = intervals[0]
        total = 0.0
        for start, end in intervals[1:]:
            if start <= merged_end:
                merged_end = max(merged_end, end)
            else:
                total += (merged_end - merged_start).total_seconds() / 3600
                merged_start, merged_end = start, end
        total += (merged_end - merged_start).total_seconds() / 3600
        return total

    def calculate_berth_occupancy(
        self,
        reporting_window: tuple[Any, Any] | None = None,
        berth_capacities: Mapping[str, int] | None = None,
    ) -> dict[str, Any]:
        """Calculate time-based BOR using clipped and merged berth intervals.

        Occupancy is ``sum(occupied hours after merging intervals per berth)``.
        Available berth hours are ``configured berth capacity * window hours``.
        ``actual_berth_start``/``berth_start`` is required; arrival at port does
        not establish berth occupancy.
        The end is ``actual_berth_end``/``berth_end`` when present, otherwise
        ``actual_departure``.
        """
        window = self._window(reporting_window)
        capacities = dict(berth_capacities or self.berth_capacities)
        if window is None:
            result = {
                "overall": None,
                "by_port": {},
                "reason": "An explicit reporting window is required",
            }
            self.berth_occupancy = result
            return result

        window_start, window_end = window
        window_hours = (window_end - window_start).total_seconds() / 3600
        start_columns = [
            column
            for column in ("actual_berth_start", "berth_start")
            if column in self.df
        ]
        end_columns = [
            column
            for column in ("actual_berth_end", "berth_end", "actual_departure")
            if column in self.df
        ]
        ports = set(
            self.df.get("port", pd.Series(dtype="object")).dropna().astype(str)
        )
        ports.update(str(port) for port in capacities)
        by_port: dict[str, dict[str, Any]] = {}
        for port in sorted(ports):
            capacity = capacities.get(port)
            if (
                not isinstance(capacity, int)
                or isinstance(capacity, bool)
                or capacity <= 0
            ):
                by_port[port] = {
                    "ratio_percent": None,
                    "occupied_berth_hours": None,
                    "available_berth_hours": None,
                    "reason": "A positive integer berth capacity is required",
                }
                continue
            if not start_columns or not end_columns or "berth" not in self.df:
                by_port[port] = {
                    "ratio_percent": None,
                    "occupied_berth_hours": None,
                    "available_berth_hours": capacity * window_hours,
                    "reason": "Berth, actual start, and actual end data are required",
                }
                continue

            selected = self.df[self.df["port"].astype(str) == port]
            starts = pd.Series(
                pd.NaT, index=selected.index, dtype="datetime64[ns, UTC]"
            )
            ends = pd.Series(
                pd.NaT, index=selected.index, dtype="datetime64[ns, UTC]"
            )
            for column in start_columns:
                starts = starts.fillna(self._datetime_column(selected, column))
            for column in end_columns:
                ends = ends.fillna(self._datetime_column(selected, column))
            # A berth label is only unique within its terminal. Missing terminal
            # names retain the historical port/berth grouping behavior.
            terminals = selected.get(
                "terminal_name", pd.Series(None, index=selected.index)
            )
            intervals_by_berth: dict[
                tuple[str, str | None, str], list[tuple[pd.Timestamp, pd.Timestamp]]
            ] = {}
            for terminal, berth, start, end in zip(
                terminals, selected["berth"], starts, ends
            ):
                if pd.isna(berth) or pd.isna(start) or pd.isna(end) or start >= end:
                    continue
                clipped_start = max(start, window_start)
                clipped_end = min(end, window_end)
                if clipped_start >= clipped_end:
                    continue
                identity = (
                    port,
                    None if pd.isna(terminal) or not str(terminal).strip()
                    else str(terminal).strip(),
                    str(berth).strip(),
                )
                intervals_by_berth.setdefault(identity, []).append(
                    (clipped_start, clipped_end)
                )
            if not intervals_by_berth:
                by_port[port] = {
                    "ratio_percent": None,
                    "occupied_berth_hours": None,
                    "available_berth_hours": capacity * window_hours,
                    "reason": (
                        "No valid actual berth intervals fall in the reporting window"
                    ),
                }
                continue
            occupied = sum(
                self._merge_intervals(intervals)
                for intervals in intervals_by_berth.values()
            )
            available = capacity * window_hours
            by_port[port] = {
                "ratio_percent": (occupied / available) * 100,
                "occupied_berth_hours": occupied,
                "available_berth_hours": available,
                "berths_observed": len(intervals_by_berth),
                "reason": None,
            }

        missing = [
            port for port, details in by_port.items()
            if details["ratio_percent"] is None
        ]
        if not by_port or missing:
            overall = None
            reason = (
                "BOR unavailable for: " + ", ".join(missing)
                if missing
                else "No ports are available"
            )
        else:
            occupied_total = sum(
                details["occupied_berth_hours"] for details in by_port.values()
            )
            available_total = sum(
                details["available_berth_hours"] for details in by_port.values()
            )
            overall = (occupied_total / available_total) * 100
            reason = None
        result = {"overall": overall, "by_port": by_port, "reason": reason}
        self.berth_occupancy = result
        return result

    def calculate_berth_occupancy_ratio(
        self,
        reporting_window: tuple[Any, Any] | None = None,
        berth_capacities: Mapping[str, int] | None = None,
    ) -> dict[str, float | None]:
        """Return per-port BOR percentages, preserving unavailable ports as None."""
        details = self.calculate_berth_occupancy(reporting_window, berth_capacities)
        return {
            port: row["ratio_percent"]
            for port, row in details["by_port"].items()
        }

    def calculate_arrival_intensity(
        self, reporting_window: tuple[Any, Any] | None = None
    ) -> float | None:
        """Return observed actual arrivals per day inside the reporting window."""
        window = self._window(reporting_window)
        if window is None or "actual_arrival" not in self.df:
            return None
        start, end = window
        arrivals = self._datetime_column(self.df, "actual_arrival")
        if not arrivals.notna().any():
            return None
        count = int(((arrivals >= start) & (arrivals < end)).sum())
        days = (end - start).total_seconds() / 86400
        return count / days if days > 0 else None

    def calculate_congestion(
        self,
        reporting_window: tuple[Any, Any] | None = None,
        berth_capacities: Mapping[str, int] | None = None,
        score_config: CongestionScoreConfig | None = None,
    ) -> float | None:
        """Calculate a configurable 0–100 severity score from three components.

        The score is unavailable rather than imputed when any positively
        weighted component lacks the required data.
        """
        config = score_config or self.score_config
        window = self._window(reporting_window)
        waiting_values = self.calculate_waiting_time().to_numpy(dtype=np.float64)
        waiting_values = waiting_values[np.isfinite(waiting_values)]
        average_wait = (
            float(np.mean(waiting_values)) if waiting_values.size else None
        )
        occupancy = self.calculate_berth_occupancy(window, berth_capacities)
        berth_ratio = occupancy["overall"]
        intensity = self.calculate_arrival_intensity(window)
        raw_components: dict[str, float | None] = {
            "waiting_time": average_wait,
            "berth_occupancy": berth_ratio,
            "arrival_intensity": intensity,
        }
        normalized: dict[str, float | None] = {
            "waiting_time": (
                float(np.clip(average_wait / config.max_waiting_hours, 0, 1) * 100)
                if average_wait is not None else None
            ),
            "berth_occupancy": (
                float(np.clip(berth_ratio, 0, 100))
                if berth_ratio is not None else None
            ),
            "arrival_intensity": (
                float(np.clip(
                    intensity / config.max_arrivals_per_day, 0, 1
                ) * 100)
                if intensity is not None else None
            ),
        }
        missing = [
            name for name, weight in config.weights.items()
            if weight > 0 and normalized[name] is None
        ]
        if missing:
            score = None
            reason = "Missing score inputs: " + ", ".join(missing)
        else:
            total_weight = sum(config.weights.values())
            score = float(np.clip(sum(
                config.weights[name] * float(normalized[name] or 0.0)
                for name in config.weights
            ) / total_weight, 0, 100))
            reason = None
        self.congestion_assessment = {
            "score": score,
            "severity": self.severity_label(score),
            "raw_components": raw_components,
            "normalized_components": normalized,
            "weights": dict(config.weights),
            "reason": reason,
        }
        return score

    @staticmethod
    def severity_label(score: float | None) -> str:
        """Map an available score to a readable low/moderate/high label."""
        if score is None:
            return "UNAVAILABLE"
        if score < 30:
            return "LOW"
        if score < 60:
            return "MODERATE"
        return "HIGH"

    def rolling_time_series(
        self,
        value_column: str = "arrival_delay_hours",
        timestamp_column: str = "actual_arrival",
        window: str = "7D",
        min_periods: int = 1,
        group_by: str | None = "port",
    ) -> pd.DataFrame:
        """Return a time-sorted Pandas rolling mean, optionally grouped by port."""
        if value_column == "arrival_delay_hours" and value_column not in self.df:
            self.calculate_arrival_delay()
        if value_column == "waiting_time_hours" and value_column not in self.df:
            self.calculate_waiting_time()
        if timestamp_column not in self.df or value_column not in self.df:
            return pd.DataFrame(
                columns=[timestamp_column, value_column, "rolling_mean"]
            )
        columns = [timestamp_column, value_column]
        if group_by and group_by in self.df:
            columns.append(group_by)
        frame = self.df[columns].copy()
        frame[timestamp_column] = pd.to_datetime(
            frame[timestamp_column], utc=True, errors="coerce"
        )
        frame[value_column] = pd.to_numeric(frame[value_column], errors="coerce")
        frame = frame.dropna(subset=[timestamp_column, value_column])
        if frame.empty:
            return pd.DataFrame(
                columns=[timestamp_column, value_column, "rolling_mean"]
            )
        frame = frame.sort_values(timestamp_column)
        rolling_parts: list[pd.DataFrame] = []
        groups = (
            frame.groupby(group_by, dropna=False, sort=False)
            if group_by and group_by in frame
            else [(None, frame)]
        )
        for group_name, part in groups:
            part = part.set_index(timestamp_column)
            part["rolling_mean"] = part[value_column].rolling(
                window=window, min_periods=min_periods
            ).mean()
            part = part.reset_index()
            if group_by and group_by in frame:
                part[group_by] = group_name
            rolling_parts.append(part)
        return pd.concat(rolling_parts, ignore_index=True).sort_values(
            timestamp_column
        ).reset_index(drop=True)

    def calculate_berth_utilization(
        self,
        reporting_window: tuple[Any, Any] | None = None,
        berth_capacities: Mapping[str, int] | None = None,
    ) -> dict[str, Any]:
        """Backward-compatible report method using actual interval BOR."""
        result = self.calculate_berth_occupancy(
            reporting_window, berth_capacities
        )
        print("\n===== BERTH OCCUPANCY RATIO =====")
        if result["overall"] is None:
            print("BOR unavailable:", result["reason"])
        for port, details in result["by_port"].items():
            ratio = details["ratio_percent"]
            if ratio is None:
                print(f"{port}: BOR unavailable ({details['reason']})")
            else:
                print(
                    f"{port}: {ratio:.2f}% "
                    f"({details['occupied_berth_hours']:.2f}/"
                    f"{details['available_berth_hours']:.2f} berth-hours)"
                )
        if result["overall"] is not None:
            print(f"Overall BOR: {result['overall']:.2f}%")
        return result

    def display_report(self) -> None:
        """Print delay, turnaround, and configured congestion summaries."""
        self.calculate_arrival_delay()
        self.calculate_turnaround()
        display_columns = [
            column for column in (
                "vessel_name", "port", "arrival_delay_hours",
                "turnaround_time_hours",
            ) if column in self.df
        ]
        print("\n===== PORT CONGESTION ANALYSIS =====")
        print(self.df[display_columns])
        average_delay = self.df["arrival_delay_hours"].mean()
        average_turnaround = self.calculate_average_turnaround_time()
        print("Average arrival delay:", average_delay, "hours")
        print("Average turnaround time:", average_turnaround, "hours")
        score = self.calculate_congestion()
        if score is None:
            print(
                "Congestion severity score unavailable:",
                self.congestion_assessment["reason"],
            )
        else:
            print(f"Congestion severity score: {score:.2f}/100")
            print("Congestion level:", self.severity_label(score))
