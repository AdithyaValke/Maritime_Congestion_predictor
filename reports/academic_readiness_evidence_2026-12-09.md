# Academic readiness evidence — 9 December 2026

This report distinguishes persisted live observations from a read-only check of additional official PDFs. It is a snapshot of local storage and request status, not a claim about continuously available port service.

## Reproduce the stored evidence

From the repository root, run:

```bash
venv/bin/python -m live_engine.scheduler --export-crawl-metrics /tmp/maritime-crawl-counters.json
venv/bin/python -m unittest tests.test_storage tests.test_live_engine tests.test_paradip -q
venv/bin/python -c 'from collections import Counter; from live_engine.config import load_config; from live_engine.live_collector import LiveCollector; from dashboard.call_records import derive_paradip_calls; from evaluation.metrics import average_turnaround_time; from analytics.prediction import CongestionPredictor; c=LiveCollector(load_config()); s=[x for x in c.storage.read_history() if isinstance(x.get("source"),dict) and x["source"].get("kind")=="live"]; r=[y for x in s for y in x.get("records",[])]; p=[y for y in r if y.get("port")=="Paradip"]; calls=derive_paradip_calls(p); print("snapshots",Counter(x["source"].get("port") for x in s)); print("observations",Counter(y.get("port") for y in r)); print("calls",len(calls)); print("ATT",average_turnaround_time(calls)); print("RMSE",CongestionPredictor(calls).evaluate_chronological(prediction_time_column="actual_arrival")["wait_rmse"])'
```

The checked-in [counter export](crawl_counters_2026-12-09.json) was produced by the first command at `2026-12-09T09:38:50Z`, with its output path changed to `reports/crawl_counters_2026-12-09.json`. The export reads persisted per-port status; it does not initiate a crawl. Request-level HTTP statuses are in `logs/live_scraping.jsonl`. Successful fetches include robots.txt checks; a JNPT robots.txt HTTP 404 is accepted as absence of a policy. The rate is successful HTTP fetches / attempted HTTP fetches, not a vessel-extraction success rate.

| Latest persisted port run (UTC) | HTTP result | Extraction and persistence |
| --- | --- | --- |
| JNPT, 09:36:47 | 4/4 successful attempts, 0 failed; robots.txt 404, schedule HTML 200, status HTML 200, PDF 200; no retry in this run | 14 valid rows, 9 rejected rows, 28 duplicate observations, 0 new rows |
| Paradip, 09:36:45 | 2/2 successful attempts, 0 failed; robots.txt 200, archive HTML 200; no retry in this run | 0 parsed rows and 0 new rows because the latest PDF URL was already stored; this does not measure parser yield |
| Chennai | Disabled and excluded from current collection | Historical failure counters in its status file are not current-run results |

Current configured request bounds are 15 seconds per request, three retries after the first attempt, 0.5-second initial exponential backoff, and at least one second between requests. The common scraper checks robots.txt before content and fails closed if robots cannot be checked. Existing HTTP tests cover blocked robots paths, an unreachable robots endpoint, timeout, HTTP 403, and retry after HTTP 503. Tests use mocked responses; live evidence is the persisted log and snapshots above.

## Source-backed observations already in storage

Only snapshots whose source metadata says `kind=live` were counted. They contain 6 JNPT snapshots with 109 observations and 3 Paradip snapshots with 67 observations. The Paradip observations come from the official [3 December PDF](https://www.paradipport.gov.in/uploads/2026/12/dtr0312.pdf) (26), [4 December PDF](https://www.paradipport.gov.in/uploads/2026/12/dtr0412-2.pdf) (20), and [9 December PDF](https://www.paradipport.gov.in/uploads/2026/12/dtr0912.pdf) (21). These are observations, not unique calls. Existing matching by vessel name **and actual arrival time** derives 48 Paradip calls from the 67 observations. Their raw snapshots remain intact.

| Stored Paradip field | Observations with value |
| --- | ---: |
| Vessel, terminal, berth, actual arrival, ready time, actual berth start, scheduled departure | 67 each |
| Draft | 53 |
| Confirmed actual departure | 13 |
| IMO, scheduled arrival/ETA | 0 |

Stored JNPT observations have 109 actual berth starts, but no actual port arrivals or actual departures. The JNPT report calls its other time “Expected Completion”; it is an estimate. The current [official JNPT daily berthing page](https://www.jnport.gov.in/page/daily-berthing-report/M2VlS0pwUXZ3akhSV0E0RDFUVlhxQT09) independently displays berth, vessel, terminal, “Berthed on,” and “Expected Completion.”

## Additional Paradip report check

The official [Paradip traffic archive](https://paradipport.gov.in/traffic/) listed daily reports for 5–8 December 2026. On 9 December, the existing robots-aware client fetched each listed PDF from the official `www.paradipport.gov.in` domain. Robots permission was checked first. All four PDFs returned HTTP 200, began with a PDF signature, were below the scraper's 2 MB limit, and had an internal report date matching the archive listing. Existing parsing yielded:

| Report | Working-vessel rows recognized | Valid | Rejected | Rows with explicit SLD mapped to actual departure |
| --- | ---: | ---: | ---: | ---: |
| [5 Dec](https://www.paradipport.gov.in/uploads/2026/12/dtr0512.pdf) | 22 | 22 | 0 | 2 |
| [6 Dec](https://www.paradipport.gov.in/uploads/2026/12/dtr0612.pdf) | 22 | 22 | 0 | 6 |
| [7 Dec](https://www.paradipport.gov.in/uploads/2026/12/dtr0712.pdf) | 22 | 22 | 0 | 4 |
| [8 Dec](https://www.paradipport.gov.in/uploads/2026/12/dtr0812-2.pdf) | 21 | 21 | 0 | 4 |

The read-only check used five successful HTTP attempts, including robots.txt, and zero failed attempts. **These 87 rows were not inserted into live storage or included in the metrics below.** They can extend coverage if imported through a controlled historical backfill that retains PDF URL and report timestamp and applies existing cross-snapshot deduplication. Normal Paradip collection currently selects the newest report only; using the archive to import older reports would require a separately tested backfill path. The parser's `rows_seen` counts rows matching its working-vessel pattern, so zero rejected rows does not prove that every visual PDF row was captured.

## Evaluation evidence

Using only stored Paradip analytical calls, average turnaround time is **66.45 hours across 13 calls** with both actual arrival and confirmed departure. Chronological waiting-time evaluation yields **43.16 hours RMSE across 10 scored predictions**, with observed arrival-to-berth waiting labels. Both are small, coverage-limited historical samples, not port-wide performance claims.

The latest persisted request counters yield **100% crawl success** for each active port's latest run (JNPT 4/4, Paradip 2/2); this includes robots checks and does not prove future reliability. Berth Occupancy Ratio remains **unavailable** because an authoritative berth capacity and defensible complete reporting window are absent. Required IMO/ETA regex precision remains **unavailable** because the current live sources do not supply both IMO and ETA and there is no manually verified aligned ground truth. NumPy vectorization speedup can be measured with the existing deterministic benchmark, but no benchmark result is asserted here.

Manual source comparison can verify vessel name, terminal, berth, draft, report date, ARRVL/READY/BERTH/ETD labels, and explicitly marked SLD events for sampled Paradip rows. For JNPT, it can verify vessel, terminal, berth, berthed time, and expected completion against the page. Such field-level checks do **not** establish the assignment's IMO-plus-ETA row precision; they have different fields and denominators.

## Recovery and limits

`tests.test_storage` uses disposable temporary directories to verify missing-checkpoint repair, fallback to the latest readable completed snapshot, interrupted writes, and cleanup of stale temporary files. `tests.test_live_engine` verifies per-port status recovery from checkpoint. These tests do not modify production live snapshots.

Neither source provides current AIS observations. JNPT cannot support actual turnaround or observed waiting without actual port arrival/departure events. Paradip actual departure is sparse and depends on explicit SLD evidence. No berth capacity was inferred. Streamlit Community Cloud local storage is ephemeral, so its live counters and snapshots may differ from this local report after restart.
