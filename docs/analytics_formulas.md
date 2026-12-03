# Analytics formulas and data requirements

All timestamps are parsed as UTC. Invalid or missing timestamps do not produce
numeric results; calculations use only rows with the required observations.
The analytics code does not treat arrival delay as vessel waiting time.

## Congestion analysis

### Arrival delay

For each vessel call:

```text
arrival_delay_hours = (actual_arrival - scheduled_arrival) in hours
```

Early arrivals remain negative because this formula is not clipped.

### Average Turnaround Time

```text
turnaround_hours = (actual_departure - actual_arrival) in hours
ATT = mean(turnaround_hours over calls with both timestamps)
```

The separate `calculate_turnaround_delay()` method calculates actual
turnaround duration minus scheduled turnaround duration.

### Berth Occupancy Ratio

An explicit UTC-convertible `[window_start, window_end)` and port berth
capacities are required. For each `(port, berth)`, actual intervals are
clipped to that window, sorted, and overlapping or touching intervals merged.

```text
occupied_berth_hours = sum(duration of merged berth intervals)
available_berth_hours = configured berth capacity * reporting-window hours
BOR_percent = occupied_berth_hours / available_berth_hours * 100
```

`actual_berth_start` or `berth_start` is preferred for interval starts;
`actual_arrival` is the legacy fallback. `actual_berth_end` or `berth_end` is
preferred for ends; otherwise `actual_departure` is used. Ports without valid
intervals or capacity remain unavailable. Over-capacity results are not
clipped, so data/configuration problems remain visible.

### Congestion severity score

Default weights are 0.4 waiting time, 0.4 BOR, and 0.2 arrival intensity.
Weights are configurable and normalized to sum to one.

```text
waiting_component = clip(mean_waiting_hours / max_waiting_hours, 0, 1) * 100
BOR_component = clip(BOR_percent, 0, 100)
arrival_intensity = observed actual arrivals / window length in days
arrival_component = clip(arrival_intensity / max_arrivals_per_day, 0, 1) * 100
severity_score = sum(weight_i * component_i) / sum(weights)   # range 0–100
```

Waiting time comes from an explicit hours field, or from berth start minus
actual arrival. Arrival delay is not a wait-time substitute. A score is
unavailable if any positively weighted component is unavailable.

### Rolling time series

`rolling_time_series()` returns a Pandas time-based rolling mean, sorted by
UTC timestamp and optionally grouped by port. The default window is seven days;
the default value is arrival delay.

## Prediction

The historical average arrival-delay output is descriptive and explicitly
marked `is_forecast=False`.

The rolling wait baseline predicts the arithmetic mean of valid past wait
labels inside the configured lookback window. A label is eligible only when
its `wait_observed_at` is strictly earlier than the prediction timestamp. For
explicit wait fields, `actual_departure` is used as a conservative fallback
label-availability time; for wait derived from `berth_start`, berth start is
the availability time. Chronological evaluation splits by prediction event
time and further applies this as-of availability filter to each test row.

## Evaluation metrics

1. **Crawl Success Rate** = successful fetches / total fetch attempts × 100.
2. **Regex Extraction Precision** = correct extracted non-missing values /
   labeled extracted non-missing values × 100. The caller must explicitly
   confirm that ground-truth labels were manually verified. A verified null
   label counts an extracted value as incorrect.
3. **Average Turnaround Time** uses the ATT formula above.
4. **Berth Occupancy Ratio** uses the interval formula above.
5. **Wait-Time RMSE** = `sqrt(mean((predicted_wait - actual_wait) ** 2))` for
   aligned finite hour values.
6. **Vectorization Speedup** = median loop runtime / median NumPy runtime.
   Timings use repeated `time.perf_counter()` measurements on the same
   deterministic synthetic workload; this is a microbenchmark, not a
   whole-application performance claim.

Each metric returns an unavailable result and reason if the necessary source
data or labels are absent. The included sample JSON has no explicit waiting
time/berth-start observations, and a BOR calculation still requires a caller
supplied reporting window and berth capacities.
