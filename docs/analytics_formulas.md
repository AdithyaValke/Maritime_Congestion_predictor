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

`actual_berth_start` or `berth_start` is required for interval starts;
`actual_arrival` does not establish berth occupancy. `actual_berth_end` or `berth_end` is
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

1. **Crawl Success Rate** = successful HTTP fetches / total HTTP attempts ×
   100. Counters include robots.txt checks and retries.
2. **Regex Extraction Precision** for aligned row-list inputs = rows with both
   IMO and ETA present and matching manually verified labels / total raw rows
   × 100. The legacy field-mapping input instead compares correct extracted
   non-missing values against labeled extracted non-missing values. The caller
   must explicitly confirm manual verification; a verified null counts as an
   incorrect extraction when the parser produced a value.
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

## Recorded evaluation evidence

These results reflect the project's recorded live run on 2026-12-03 and the
included demonstration JSON. They are not a target-achievement assessment.

| Metric | Current result | Source and evidence class |
|---|---|---|
| Crawl Success Rate | JNPA: 4 successful / 4 attempts = 100%. Chennai: 0 / 4 = 0% for its timed-out robots.txt requests. Keep the source runs separate; they occurred at different times. | Live request counters, including robots.txt and retries. |
| Regex Extraction Precision | Unavailable; manually verified labels are missing. JNPA's 13 valid rows from 22 raw rows is extraction yield only, not precision. | No ground-truth source supplied. |
| Average Turnaround Time | Live: unavailable because the verified JNPA observations lack both actual arrival and actual departure. Included demonstration JSON: 8.6 hours across 5 calls. | Live source plus `data/vessel_data.json` demonstration data. |
| Berth Occupancy Ratio | Unavailable on live and included demonstration records. Actual berth intervals, configured capacity, and reporting-window inputs are not all available. Expected completion is not actual berth-end time. | No qualifying complete live or demonstration input set. |
| Wait-Time RMSE | Unavailable; there are no aligned real wait predictions and observed wait labels. The included JSON also lacks wait labels. | No real wait ground truth; test values are formula checks only. |
| Vectorization Speedup | 11.27× in the recorded 1,000,000-value, five-repeat run. | Synthetic microbenchmark measured on 2026-12-04; not live or application-wide performance. |

JNPA live measurements are limited to the captured report observations and
request counters. Historical snapshots preserve earlier collected data but do
not provide additional ground truth. Fixture and mocked integration tests
verify code paths only. The vectorization run is synthetic by design.
