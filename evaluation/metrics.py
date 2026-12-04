"""Honest evaluation metrics with explicit data-availability reporting.

Formulas:

* Crawl success rate = successful fetches / total fetch attempts * 100.
* Regex precision for row mappings = valid, manually verified IMO+ETA rows /
  total raw rows * 100. A legacy field-mapping input remains available for
  field-level comparisons and has a different denominator.
* Average turnaround time = mean(actual departure - actual arrival).
* Berth occupancy ratio = occupied berth-hours / available berth-hours * 100.
* Wait-time RMSE = sqrt(mean((predicted wait - actual wait) ** 2)).
* Vectorization speedup = median loop time / median NumPy time. Both timings use
  ``time.perf_counter`` over repeated runs on the same deterministic workload.

Metrics that lack their required evidence return ``MetricResult(value=None)``
with a reason instead of a fabricated value.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import re
import statistics
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from analytics.congestion import CongestionAnalyzer


@dataclass(frozen=True, slots=True)
class MetricResult:
    """A metric value plus availability status, units, and audit details."""

    value: float | None
    available: bool
    reason: str | None = None
    unit: str | None = None
    details: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def unavailable(
        cls, reason: str, unit: str | None = None, **details: Any
    ) -> "MetricResult":
        """Construct a metric result that lacks required input data."""
        return cls(None, False, reason, unit, details)


def crawl_success_rate(
    successful_fetches: int | None,
    total_attempts: int | None,
) -> MetricResult:
    """Calculate successful fetch count divided by all request attempts."""
    if successful_fetches is None or total_attempts is None:
        return MetricResult.unavailable(
            "Successful fetch count and total attempt count are required", "%"
        )
    if total_attempts <= 0:
        return MetricResult.unavailable(
            "At least one fetch attempt is required", "%",
            successful_fetches=successful_fetches,
            total_attempts=total_attempts,
        )
    if successful_fetches < 0 or successful_fetches > total_attempts:
        return MetricResult.unavailable(
            "Fetch counts must satisfy 0 <= successful_fetches <= total_attempts",
            "%",
        )
    return MetricResult(
        (successful_fetches / total_attempts) * 100,
        True,
        unit="%",
        details={
            "successful_fetches": successful_fetches,
            "total_attempts": total_attempts,
        },
    )


def _is_missing(value: Any) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    try:
        result = pd.isna(value)
        return bool(result) if np.isscalar(result) else False
    except (TypeError, ValueError):
        return False


def _label_pairs(
    extracted: Any,
    verified: Any,
    path: str = "root",
) -> tuple[list[tuple[str, Any, Any]], list[str]]:
    """Flatten aligned extracted/verified values and identify missing labels."""
    pairs: list[tuple[str, Any, Any]] = []
    problems: list[str] = []
    if isinstance(extracted, Mapping):
        if not isinstance(verified, Mapping):
            return pairs, [f"Ground truth structure differs at {path}"]
        for key, value in extracted.items():
            if _is_missing(value):
                continue
            if key not in verified:
                problems.append(f"No ground-truth label for {path}.{key}")
                continue
            child_pairs, child_problems = _label_pairs(
                value, verified[key], f"{path}.{key}"
            )
            pairs.extend(child_pairs)
            problems.extend(child_problems)
        return pairs, problems
    if isinstance(extracted, (list, tuple, np.ndarray)):
        if not isinstance(verified, (list, tuple, np.ndarray)):
            return pairs, [f"Ground truth structure differs at {path}"]
        if len(extracted) != len(verified):
            return pairs, [f"Ground-truth count differs at {path}"]
        for index, (value, label) in enumerate(zip(extracted, verified)):
            child_pairs, child_problems = _label_pairs(
                value, label, f"{path}[{index}]"
            )
            pairs.extend(child_pairs)
            problems.extend(child_problems)
        return pairs, problems
    if _is_missing(extracted):
        return pairs, problems
    pairs.append((path.rsplit(".", 1)[-1], extracted, verified))
    return pairs, problems


def _equivalent(field_name: str, left: Any, right: Any) -> bool:
    """Compare normalized parser fields, with numeric tolerance when relevant."""
    if _is_missing(right):
        # With the caller's manual-verification flag, a null label means the
        # verifier confirmed that the extracted field should be absent.
        return _is_missing(left)
    field_key = field_name.casefold()
    if field_key in {"imo", "mmsi"}:
        prefix = "imo" if field_key == "imo" else "mmsi"

        def clean(value: Any) -> str:
            result = "".join(
                char for char in str(value).casefold() if char.isalnum()
            )
            return result.removeprefix(prefix)

        return clean(left) == clean(right)
    if field_key in {"eta", "etd", "scheduled_arrival", "scheduled_departure"}:
        left_time = pd.to_datetime(left, utc=True, errors="coerce")
        right_time = pd.to_datetime(right, utc=True, errors="coerce")
        return (
            not pd.isna(left_time)
            and not pd.isna(right_time)
            and left_time == right_time
        )
    if field_key in {"draft", "draft_m", "vessel_draft"}:
        def draft_metres(value: Any) -> float | None:
            match = re.fullmatch(
                r"^\s*([+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+))\s*"
                r"(m|metres?|meters?|ft|feet|foot)?\s*$",
                str(value),
                re.IGNORECASE,
            )
            if match is None:
                return None
            number = float(match.group(1).replace(",", "."))
            unit = (match.group(2) or "m").casefold()
            return number * 0.3048 if unit in {"ft", "feet", "foot"} else number

        left_draft = draft_metres(left)
        right_draft = draft_metres(right)
        return (
            left_draft is not None
            and right_draft is not None
            and bool(np.isclose(left_draft, right_draft, rtol=1e-9, atol=1e-9))
        )
    if isinstance(left, (int, float, np.number)) and isinstance(
        right, (int, float, np.number)
    ):
        return bool(np.isclose(float(left), float(right), rtol=1e-9, atol=1e-9))
    if isinstance(left, (datetime, pd.Timestamp)) and isinstance(
        right, (datetime, pd.Timestamp)
    ):
        left_time = pd.Timestamp(left)
        right_time = pd.Timestamp(right)
        if left_time.tzinfo is None:
            left_time = left_time.tz_localize(timezone.utc)
        if right_time.tzinfo is None:
            right_time = right_time.tz_localize(timezone.utc)
        return left_time.tz_convert("UTC") == right_time.tz_convert("UTC")
    return " ".join(str(left).casefold().split()) == " ".join(
        str(right).casefold().split()
    )


def load_verified_labels(path: str | Path) -> Any:
    """Load manually reviewed JSON labels for evaluation.

    The file can contain an aligned list of row mappings or a mapping matching
    the extracted-values structure. The caller must still explicitly confirm
    that the labels have been manually verified.
    """
    try:
        with Path(path).open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not load verified labels from {path}: {exc}") from exc


def regex_extraction_precision(
    extracted_values: Any,
    verified_ground_truth: Any,
    *,
    ground_truth_verified: bool = False,
) -> MetricResult:
    """Calculate regex precision, requiring explicit manual-label approval."""
    if not ground_truth_verified:
        return MetricResult.unavailable(
            "Manually verified ground-truth labels are required", "%"
        )
    if isinstance(extracted_values, (list, tuple)) and isinstance(
        verified_ground_truth, (list, tuple)
    ) and all(isinstance(row, Mapping) for row in extracted_values) and all(
        isinstance(row, Mapping) for row in verified_ground_truth
    ):
        if len(extracted_values) != len(verified_ground_truth):
            return MetricResult.unavailable(
                "Ground-truth row count differs from raw row count", "%"
            )
        valid_rows = 0
        for extracted, verified in zip(extracted_values, verified_ground_truth):
            if not all(field in extracted and field in verified for field in ("imo", "eta")):
                continue
            if _is_missing(extracted["imo"]) or _is_missing(extracted["eta"]):
                continue
            if _equivalent("imo", extracted["imo"], verified["imo"]) and _equivalent(
                "eta", extracted["eta"], verified["eta"]
            ):
                valid_rows += 1
        total_rows = len(extracted_values)
        if total_rows == 0:
            return MetricResult.unavailable("No raw rows were supplied", "%")
        return MetricResult(
            (valid_rows / total_rows) * 100,
            True,
            unit="%",
            details={"valid_imo_eta_records": valid_rows, "total_raw_rows": total_rows},
        )
    pairs, problems = _label_pairs(extracted_values, verified_ground_truth)
    if problems:
        return MetricResult.unavailable(
            "Ground truth is incomplete or misaligned",
            "%",
            problems=problems,
        )
    if not pairs:
        return MetricResult.unavailable(
            "No extracted non-missing values have matching ground-truth labels", "%"
        )
    correct = sum(
        _equivalent(field, extracted, truth)
        for field, extracted, truth in pairs
    )
    total = len(pairs)
    return MetricResult(
        (correct / total) * 100,
        True,
        unit="%",
        details={"correct_extracted_values": correct, "total_extracted_values": total},
    )


def average_turnaround_time(
    records: Sequence[Mapping[str, Any]] | pd.DataFrame | None,
) -> MetricResult:
    """Calculate mean actual departure minus actual arrival, in hours."""
    if records is None:
        return MetricResult.unavailable("Vessel records are required", "hours")
    analyzer = CongestionAnalyzer(records)
    durations = analyzer.calculate_turnaround().to_numpy(dtype=np.float64)
    finite = durations[np.isfinite(durations) & (durations >= 0)]
    if not finite.size:
        return MetricResult.unavailable(
            "Actual arrival and actual departure timestamps are required", "hours"
        )
    return MetricResult(
        float(np.mean(finite)),
        True,
        unit="hours",
        details={"valid_turnaround_records": int(finite.size)},
    )


def berth_occupancy_ratio(
    records: Sequence[Mapping[str, Any]] | pd.DataFrame | None,
    reporting_window: tuple[Any, Any] | None,
    berth_capacities: Mapping[str, int] | None,
) -> MetricResult:
    """Calculate overall interval-based occupied/available berth-hours."""
    if records is None:
        return MetricResult.unavailable("Vessel records are required", "%")
    if reporting_window is None:
        return MetricResult.unavailable("An explicit reporting window is required", "%")
    if not berth_capacities:
        return MetricResult.unavailable("Configured berth capacities are required", "%")
    analyzer = CongestionAnalyzer(
        records,
        berth_capacities=berth_capacities,
        reporting_window=reporting_window,
    )
    try:
        result = analyzer.calculate_berth_occupancy()
    except ValueError as exc:
        return MetricResult.unavailable(str(exc), "%")
    if result["overall"] is None:
        return MetricResult.unavailable(
            result["reason"] or "Actual berth intervals are unavailable",
            "%",
            by_port=result["by_port"],
        )
    return MetricResult(
        float(result["overall"]),
        True,
        unit="%",
        details=result,
    )


def wait_time_rmse(
    predicted_wait_hours: Sequence[float] | None,
    actual_wait_hours: Sequence[float] | None,
) -> MetricResult:
    """Calculate RMSE for aligned predicted and actual wait-hour values."""
    if predicted_wait_hours is None or actual_wait_hours is None:
        return MetricResult.unavailable(
            "Both predicted and actual waiting-time values are required", "hours"
        )
    predicted = np.asarray(predicted_wait_hours, dtype=np.float64)
    actual = np.asarray(actual_wait_hours, dtype=np.float64)
    if predicted.shape != actual.shape:
        return MetricResult.unavailable(
            "Predicted and actual waiting-time arrays must have equal shape", "hours"
        )
    if (
        predicted.size == 0
        or not np.isfinite(predicted).all()
        or not np.isfinite(actual).all()
    ):
        return MetricResult.unavailable(
            "Non-empty finite predicted and actual waiting times are required", "hours"
        )
    rmse = float(np.sqrt(np.mean(np.square(predicted - actual))))
    return MetricResult(
        rmse,
        True,
        unit="hours",
        details={"scored_predictions": int(predicted.size)},
    )


def vectorization_speedup(size: int = 1_000_000, repeats: int = 5) -> MetricResult:
    """Benchmark loop vs NumPy execution and report median-time speedup.

    This is a synthetic deterministic microbenchmark, not an application-wide
    performance claim. Both paths compute ``x*x + sqrt(x+1)`` on the same
    values, with repeated ``perf_counter`` timings and median aggregation.
    """
    if size <= 0 or repeats < 3:
        return MetricResult.unavailable(
            "size must be positive and at least three benchmark repeats are required",
            "ratio",
        )
    values = np.linspace(0.0, 100.0, num=size, dtype=np.float64)
    loop_values = values.tolist()
    loop_times: list[float] = []
    numpy_times: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        loop_result = [
            value * value + math.sqrt(value + 1.0) for value in loop_values
        ]
        loop_times.append(time.perf_counter() - start)

        start = time.perf_counter()
        numpy_result = values * values + np.sqrt(values + 1.0)
        numpy_times.append(time.perf_counter() - start)

        # Keep the loop result observably used without including check time.
        if len(loop_result) != numpy_result.size or not np.allclose(
            loop_result, numpy_result
        ):
            return MetricResult.unavailable(
                "Benchmark outputs were misaligned", "ratio"
            )

    loop_median = statistics.median(loop_times)
    numpy_median = statistics.median(numpy_times)
    if numpy_median <= 0:
        return MetricResult.unavailable(
            "NumPy benchmark duration was too small to measure", "ratio"
        )
    return MetricResult(
        loop_median / numpy_median,
        True,
        unit="ratio",
        details={
            "loop_median_seconds": loop_median,
            "numpy_median_seconds": numpy_median,
            "size": size,
            "repeats": repeats,
            "benchmark": "synthetic x*x + sqrt(x+1)",
        },
    )


def evaluate_all(
    *,
    crawl_stats: Mapping[str, Any] | None = None,
    extracted_values: Any = None,
    verified_ground_truth: Any = None,
    ground_truth_verified: bool = False,
    records: Sequence[Mapping[str, Any]] | pd.DataFrame | None = None,
    reporting_window: tuple[Any, Any] | None = None,
    berth_capacities: Mapping[str, int] | None = None,
    predicted_wait_hours: Sequence[float] | None = None,
    actual_wait_hours: Sequence[float] | None = None,
    benchmark_size: int = 1_000_000,
    benchmark_repeats: int = 5,
) -> dict[str, MetricResult]:
    """Evaluate all six metrics, marking metrics without input as unavailable."""
    crawl = crawl_success_rate(
        crawl_stats.get("successful_requests") if crawl_stats else None,
        crawl_stats.get("attempted_requests") if crawl_stats else None,
    )
    return {
        "crawl_success_rate": crawl,
        "regex_extraction_precision": regex_extraction_precision(
            extracted_values,
            verified_ground_truth,
            ground_truth_verified=ground_truth_verified,
        ),
        "average_turnaround_time": average_turnaround_time(records),
        "berth_occupancy_ratio": berth_occupancy_ratio(
            records, reporting_window, berth_capacities
        ),
        "wait_time_rmse": wait_time_rmse(
            predicted_wait_hours, actual_wait_hours
        ),
        "vectorization_speedup": vectorization_speedup(
            benchmark_size, benchmark_repeats
        ),
    }
