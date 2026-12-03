"""Descriptive congestion baselines and leakage-safe rolling wait prediction."""

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


class CongestionPredictor:
    """Provide a historical delay summary and an as-of rolling wait baseline.

    The historical average arrival delay is a descriptive baseline only. The
    rolling wait model predicts with wait labels whose observation time is
    strictly before the requested prediction timestamp. Explicit wait labels
    should include ``wait_observed_at``; otherwise ``actual_departure`` is
    used as the conservative time when a recorded wait is known. If waits are
    derived from arrival and berth-start timestamps, berth start is the label
    availability time.
    """

    WAIT_COLUMNS = (
        "waiting_time_hours",
        "actual_waiting_time_hours",
        "wait_time_hours",
    )

    def __init__(self, data: Sequence[Mapping[str, Any]] | pd.DataFrame) -> None:
        self.df = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        self.df["scheduled_arrival_utc"] = self._datetime_column(
            self.df, "scheduled_arrival"
        )
        self.df["actual_arrival_utc"] = self._datetime_column(
            self.df, "actual_arrival"
        )
        self.df["arrival_delay_hours"] = self._hours_between(
            self.df["actual_arrival_utc"], self.df["scheduled_arrival_utc"]
        )
        self._wait_frame = self._build_wait_frame()

    @staticmethod
    def _datetime_column(frame: pd.DataFrame, column: str) -> pd.Series:
        """Parse a column to UTC timestamps, making invalid cells NaT."""
        if column not in frame:
            return pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
        return pd.to_datetime(frame[column], utc=True, errors="coerce")

    @staticmethod
    def _hours_between(end: pd.Series, start: pd.Series) -> pd.Series:
        """Use NumPy vector operations to calculate elapsed hours."""
        end_ns = end.array.as_unit("ns").asi8
        start_ns = start.array.as_unit("ns").asi8
        nat_value = np.iinfo(np.int64).min
        valid = (end_ns != nat_value) & (start_ns != nat_value)
        output = np.full(len(start_ns), np.nan, dtype=np.float64)
        output[valid] = (
            np.subtract(end_ns[valid], start_ns[valid]).astype(np.float64)
            / 3_600_000_000_000
        )
        return pd.Series(output, index=start.index, dtype="float64")

    @staticmethod
    def _first_existing(frame: pd.DataFrame, names: tuple[str, ...]) -> str | None:
        return next((name for name in names if name in frame), None)

    def _build_wait_frame(self) -> pd.DataFrame:
        """Build valid wait labels with a timestamp at which each is knowable."""
        frame = self.df.copy()
        target_column = self._first_existing(frame, self.WAIT_COLUMNS)
        berth_start_column = self._first_existing(
            frame, ("actual_berth_start", "berth_start")
        )
        observed_columns: tuple[str, ...]
        if target_column is not None:
            wait_hours = pd.to_numeric(frame[target_column], errors="coerce")
            wait_hours = wait_hours.where(
                np.isfinite(wait_hours) & (wait_hours >= 0)
            )
            observed_columns = tuple(
                name
                for name in (
                    "wait_observed_at",
                    "actual_departure",
                    "observed_at",
                    "recorded_at",
                )
                if name in frame
            )
        else:
            wait_hours = pd.Series(np.nan, index=frame.index, dtype="float64")
            observed_columns = ()

        if berth_start_column is not None:
            berth_start = self._datetime_column(frame, berth_start_column)
            derived_wait = self._hours_between(
                berth_start, self.df["actual_arrival_utc"]
            )
            derived_wait = derived_wait.where(derived_wait >= 0)
            if target_column is None:
                wait_hours = derived_wait
                observed_columns = (berth_start_column,)
            else:
                wait_hours = wait_hours.fillna(derived_wait)

        observed_at = pd.Series(
            pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]"
        )
        for column in observed_columns:
            observed_at = observed_at.fillna(self._datetime_column(frame, column))
        if target_column is not None and berth_start_column is not None:
            observed_at = observed_at.fillna(
                self._datetime_column(frame, berth_start_column)
            )
        event_time = frame["scheduled_arrival_utc"].where(
            frame["scheduled_arrival_utc"].notna(), frame["actual_arrival_utc"]
        )
        ports = (
            frame["port"].astype("string")
            if "port" in frame
            else pd.Series("unknown", index=frame.index, dtype="string")
        )
        return pd.DataFrame({
            "port": ports,
            "event_time": event_time,
            "wait_hours": wait_hours,
            "available_at": observed_at,
        }, index=frame.index)

    def historical_average_arrival_delay_baseline(self) -> dict[str, Any]:
        """Summarize observed delays; this result is not a future forecast."""
        if "port" not in self.df:
            return {
                "method": "historical_average_arrival_delay",
                "is_forecast": False,
                "by_port": {},
                "reason": "Port labels are unavailable",
            }
        averages = self.df.groupby("port")["arrival_delay_hours"].mean()
        return {
            "method": "historical_average_arrival_delay",
            "is_forecast": False,
            "by_port": averages.dropna().to_dict(),
            "reason": (
                None
                if averages.notna().any()
                else "Arrival timestamps are unavailable"
            ),
        }

    def predict_waiting_time(
        self,
        prediction_timestamp: Any,
        port: str | None = None,
        lookback: str | pd.Timedelta | None = "30D",
    ) -> dict[str, Any] | dict[str, dict[str, Any]]:
        """Predict wait from labels known strictly before an as-of timestamp.

        Formula: arithmetic mean of valid historical waiting times observed in
        ``[prediction_timestamp - lookback, prediction_timestamp)``. Set
        ``lookback=None`` to use all prior history. No arrival delay or future
        target value is used as a wait-time proxy.
        """
        as_of = pd.to_datetime(prediction_timestamp, utc=True, errors="coerce")
        if pd.isna(as_of):
            raise ValueError("prediction_timestamp must be a valid timestamp")
        if port is None:
            ports = sorted(self._wait_frame["port"].dropna().astype(str).unique())
            return {
                name: self.predict_waiting_time(as_of, name, lookback)
                for name in ports
            }
        history = self._wait_frame[
            (self._wait_frame["port"].astype(str) == str(port))
            & self._wait_frame["wait_hours"].notna()
            & self._wait_frame["available_at"].notna()
            & (self._wait_frame["available_at"] < as_of)
        ]
        if lookback is not None:
            duration = pd.Timedelta(lookback)
            history = history[history["available_at"] >= as_of - duration]
        values = history["wait_hours"].to_numpy(dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size:
            predicted = float(np.mean(values))
            reason = None
        else:
            predicted = None
            reason = "No observed waiting-time labels precede the prediction timestamp"
        return {
            "port": str(port),
            "prediction_timestamp": pd.Timestamp(as_of),
            "predicted_wait_hours": predicted,
            "training_observations": int(values.size),
            "method": "rolling_historical_mean",
            "reason": reason,
        }

    def evaluate_chronological(
        self,
        test_fraction: float = 0.2,
        lookback: str | pd.Timedelta | None = "30D",
        prediction_time_column: str = "scheduled_arrival",
    ) -> dict[str, Any]:
        """Evaluate a walk-forward baseline with chronological train/test split.

        The model is fit on rows whose prediction event time is before the
        split. For every test prediction, it further filters training labels
        by their actual availability timestamp, strictly before that test
        timestamp. This prevents future wait labels from leaking into results.
        """
        if not 0 < test_fraction < 1:
            raise ValueError("test_fraction must be between zero and one")
        if prediction_time_column not in self.df:
            return {
                "predictions": pd.DataFrame(),
                "split_timestamp": None,
                "train_rows": 0,
                "test_rows": 0,
                "wait_rmse": None,
                "reason": (
                    "Missing prediction timestamp column "
                    f"{prediction_time_column!r}"
                ),
            }
        events = pd.to_datetime(
            self.df[prediction_time_column], utc=True, errors="coerce"
        )
        eligible = pd.DataFrame({"prediction_time": events}).dropna()
        eligible = eligible.sort_values("prediction_time")
        if len(eligible) < 2:
            return {
                "predictions": pd.DataFrame(),
                "split_timestamp": None,
                "train_rows": len(eligible),
                "test_rows": 0,
                "wait_rmse": None,
                "reason": "At least two timestamped wait observations are required",
            }

        split_index = int(np.floor(len(eligible) * (1 - test_fraction)))
        split_index = min(max(split_index, 1), len(eligible) - 1)
        split_timestamp = eligible.iloc[split_index]["prediction_time"]
        train_mask = events < split_timestamp
        test_mask = events >= split_timestamp
        train_data = self.df.loc[train_mask].copy()
        test_data = self.df.loc[test_mask].copy()
        if train_data.empty or test_data.empty:
            return {
                "predictions": pd.DataFrame(),
                "split_timestamp": split_timestamp,
                "train_rows": len(train_data),
                "test_rows": len(test_data),
                "wait_rmse": None,
                "reason": "Chronological split produced an empty train or test set",
            }

        train_predictor = CongestionPredictor(train_data)
        train_waits = train_predictor._wait_frame
        rows: list[dict[str, Any]] = []
        for index, row in test_data.iterrows():
            as_of = events.loc[index]
            port = str(row.get("port", "unknown"))
            prediction = train_predictor.predict_waiting_time(
                as_of, port=port, lookback=lookback
            )
            actual = self._wait_frame.loc[index, "wait_hours"]
            rows.append({
                "port": port,
                "prediction_timestamp": as_of,
                "predicted_wait_hours": prediction["predicted_wait_hours"],
                "actual_wait_hours": actual,
                "training_observations": prediction["training_observations"],
            })
        predictions = pd.DataFrame(rows)
        scored = predictions.dropna(
            subset=["predicted_wait_hours", "actual_wait_hours"]
        )
        rmse = None
        reason = None
        if not scored.empty:
            errors = (
                scored["predicted_wait_hours"].to_numpy(dtype=np.float64)
                - scored["actual_wait_hours"].to_numpy(dtype=np.float64)
            )
            rmse = float(np.sqrt(np.mean(np.square(errors))))
        else:
            reason = "No test predictions had prior training labels and actual waits"
        return {
            "predictions": predictions,
            "split_timestamp": split_timestamp,
            "train_rows": len(train_data),
            "test_rows": len(test_data),
            "training_wait_rows": len(train_waits),
            "wait_rmse": rmse,
            "reason": reason,
        }

    def predict_port_congestion(self) -> None:
        """Print the historical average delay as a descriptive baseline."""
        baseline = self.historical_average_arrival_delay_baseline()
        print("\n===== HISTORICAL ARRIVAL-DELAY BASELINE =====")
        print("Descriptive summary only; this is not a future forecast.")
        if not baseline["by_port"]:
            print("Unavailable:", baseline["reason"])
            return
        for port, delay in baseline["by_port"].items():
            if delay < 2:
                severity = "LOW"
            elif delay < 5:
                severity = "MODERATE"
            else:
                severity = "HIGH"
            print(f"{port}: historical mean delay {delay:.2f} hours ({severity})")
