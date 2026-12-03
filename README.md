# Supply Chain & Maritime Port Congestion Predictor

## Project overview

This Python project demonstrates a modular workflow for collecting publicly
available port schedule tables, normalizing vessel calls, retaining historical
snapshots, and analyzing port congestion indicators. It supports JNPT and
Chennai scraper classes, JSON and PyArrow Parquet storage, Pandas/NumPy
analytics, a leakage-aware historical waiting-time baseline, evaluation
helpers, and a Streamlit dashboard.

The supplied JSON records and HTML fixtures are demonstration data. JNPA's
official Daily Berthing Report is configured as a live static-HTML source;
Chennai remains unconfigured because the official vessel-position report found
during review is distributed as PDF. Neither endpoint has been exercised by
this project's live scraper, and no AIS feed or authoritative ground truth is
included.

## Problem statement

Port congestion affects vessel waiting, turnaround, berth planning, and supply
chain schedules. Public schedules can present different table structures, and
historical analyses need consistent records and explicit assumptions. This
project provides a small, extensible foundation for those tasks while keeping
missing evidence visible.

## Objectives

- Model vessel calls and terminal configurations with validation.
- Provide polymorphic JNPT and Chennai scrapers for configured static HTML
  schedules.
- Extract and validate maritime identifiers and schedule values from text.
- Preserve raw crawl snapshots and processed historical data, with manifest,
  checkpoint, and recovery support.
- Calculate arrival delay, Average Turnaround Time (ATT), interval-based Berth
  Occupancy Ratio (BOR), rolling time series, and configurable severity scores.
- Produce a historical wait-time baseline using only labels available before
  each prediction timestamp.
- Expose six evaluation metrics and a dashboard that marks unavailable metrics
  clearly.

## System architecture

```text
Configured public HTML URL
        |
        v
BasePortScraper -> JNPTScraper / ChennaiScraper
        |
        v
BeautifulSoup + pandas.read_html -> normalized vessel-call records
        |                                  |
        v                                  v
SnapshotFileManager                 CongestionAnalyzer
raw JSON + manifest +                NumPy/Pandas metrics
checkpoint + Parquet                        |
        |                                    v
        +--------------------------> CongestionPredictor
                                             |
                                             v
                                Streamlit dashboard + evaluation
```

Scraping is only attempted when a user configures a URL. The scraper checks
`robots.txt`, uses request timeouts/retries and a minimum delay, and supports
static HTML tables. A JavaScript-rendered schedule or a PDF schedule is outside
the current scraper capability and is reported as such.

## Folder structure

```text
.
├── analytics/
│   ├── congestion.py
│   ├── prediction.py
│   └── visualization.py
├── dashboard/
│   ├── charts.py
│   └── data_service.py
├── data/
│   ├── vessel_data.json
│   └── history/                 # supplied legacy snapshots
├── docs/
│   └── analytics_formulas.md
├── evaluation/
│   └── metrics.py
├── live_engine/
│   ├── config.py
│   ├── live_collector.py
│   └── scheduler.py
├── config/
│   └── live_sources.json
├── models/
│   ├── port_terminal.py
│   └── vessel.py
├── parser/
│   └── regex_parser.py
├── scrapers/
│   └── port_scraper.py
├── storage/
│   └── file_manager.py
├── tests/
│   ├── fixtures/
│   └── test_*.py
├── app.py                       # Streamlit entry point, including Live Monitoring
├── main.py                      # sample CLI demonstration
└── requirements.txt
```

Runtime storage adds `data/manifest.json`, `data/checkpoint.json`,
`data/processed/port=<port>/year=<year>/month=<month>/`, and uniquely named
raw JSON files under `data/history/`. Live status is kept per port under
`data/live_status/`; scheduler controls use `data/live_control/`.

## Technologies used

- Python 3.10 or newer
- Requests, BeautifulSoup4, Pandas `read_html`, and lxml for static HTML
- Pandas and NumPy for data preparation and vectorized calculations
- PyArrow for partitioned Parquet output
- Streamlit and Matplotlib for the dashboard
- Python standard-library threads, process locks, and file controls for the
  independent scheduler (no extra scheduling dependency)
- Python standard library for regex parsing, JSON, HTTP-independent models,
  atomic file replacement, logging, and tests

## Installation

Create and activate a virtual environment, then install declared dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate       # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Execution

Launch the dashboard:

```bash
streamlit run app.py
```

The dashboard starts with the included JSON dataset. Use **Data Management**
to load it again, generate clearly marked synthetic test data, save a
historical snapshot, download processed CSV data, or enter a public static
schedule URL. Confirm the website's public access terms and `robots.txt` rules
before scraping. The **Live Monitoring** tab exposes manual collection and
scheduler start/stop controls. Its scheduler runs in a detached process, so it
continues when the dashboard browser closes, provided the host remains running.
Restart the scheduler after changing its interval.

Run the command-line demonstration (it prints reports, saves a snapshot, and
opens Matplotlib charts):

```bash
python main.py
```

Run tests:

```bash
python -m unittest discover -s tests -v
```

Run the independent scheduler (immediate first collection, then every five
minutes by default; each port has its own non-overlapping worker):

```bash
python -m live_engine.scheduler
```

Control commands:

```bash
python -m live_engine.scheduler --status
python -m live_engine.scheduler --stop
python -m live_engine.scheduler --once
```

## Live source setup

`config/live_sources.json` is the central configuration. Copy `.env.example`
to `.env` for local overrides; `.env` is ignored by Git. `JNPT_SCHEDULE_URL`
and `CHENNAI_SCHEDULE_URL` override the configured URLs. Other settings include
scrape interval, HTTP timeout/retries/backoff, request spacing, user agent,
storage/log directories, and dashboard refresh interval. No credentials are
currently required. Use credentialed sources only with explicit authorization.

The configured JNPT URL is the official [JNPA Daily Berthing Report](https://www.jnport.gov.in/page/daily-berthing-report/M2VlS0pwUXZ3akhSV0E0RDFUVlhxQT09).
Its public HTML currently provides terminal, berth, vessel, berthed-on time,
and expected completion. These values are not ETA/ETD. IMO, MMSI, draft, and
schedule fields remain missing when the report does not provide them. The
scraper will refuse access if `robots.txt` disallows it; users must also
confirm current website terms.

The [Chennai Port Authority vessel-position report](https://chennaiport.gov.in/api/static/default/vessel_report/pos.pdf)
is published as PDF. PDF parsing is unsupported, so Chennai is unconfigured by
default and the dashboard marks it unavailable. Configure an authorized
static-HTML URL or API only after verifying access and parser compatibility.

Live snapshots carry source metadata (`kind=live`, port, URL, collection time)
and each record includes `scraped_at` and `source_url`. Duplicate observations
are filtered per port. Bundled and synthetic data remain separate from the
live view. JSON and Parquet use the existing manifest/checkpoint store, with
cross-process file locking. Per-port checkpoints retain last success/failure;
structured rotating logs go to `logs/live_scraping.jsonl`.

## Dataset and normalized vessel-call schema

`data/vessel_data.json` contains five demonstration vessel calls across JNPT
and Chennai. Each supplied record contains:

| Field | Meaning / representation |
|---|---|
| `vessel_name` | Vessel name |
| `port` | Port name |
| `imo` | IMO identifier, supplied with an `IMO ` prefix |
| `mmsi` | Nine-digit MMSI string |
| `draft` | Draft expressed as text in metres |
| `scheduled_arrival`, `actual_arrival` | Arrival timestamps |
| `scheduled_departure`, `actual_departure` | Departure timestamps |
| `berth` | Assigned berth label |

The stable `Vessel.to_dict()` core has these ten keys and uses `None` for
missing values. Scraper records add `terminal_name`, `scraped_at`, and
`source_url` as optional provenance fields. The live source object is stored
in snapshot metadata, not added to the legacy vessel dictionary. Analytics can also consume
optional fields such as `waiting_time_hours`, `wait_observed_at`,
`actual_berth_start`/`actual_berth_end`, and `berth_start`/`berth_end` when a
source provides them. The supplied sample does not contain these explicit wait
or berth-start fields. Identifier strings from the sample are illustrative,
not independently verified vessel identity data.

`MaritimeRegexParser.parse()` is an extraction result rather than a stored
vessel-call row: it returns `imo` and `mmsi` digit strings, `draft` as metres,
and `eta`/`etd` as timezone-aware UTC `datetime` objects. Map ETA/ETD to
`scheduled_arrival`/`scheduled_departure` when constructing a vessel call.

Raw JSON snapshots retain the records as received. Processed data is deduplicated
within a crawl and written as Parquet under port/year/month partitions. The
manifest records whether Parquet or a configured JSON fallback was actually
written. Legacy list-shaped JSON history files remain readable.

## Evaluation metrics

All metrics are returned as available or unavailable with a reason. No
evaluation target or performance score is assumed by this project.

1. **Crawl Success Rate** = successful HTTP fetches / total HTTP attempts × 100.
   A scrape session's counters include `robots.txt` and retried requests.
2. **Regex Extraction Precision** = correct extracted values / manually
   verified extracted values × 100. The caller must explicitly provide
   verified ground-truth labels. This is precision, not recall.
3. **Average Turnaround Time** = mean(actual departure − actual arrival), in
   hours, over records with both timestamps.
4. **Berth Occupancy Ratio** = merged occupied berth-hours / (configured berth
   capacity × reporting-window hours) × 100. Actual intervals are clipped to
   the explicit window and overlapping intervals on the same berth are merged.
5. **Wait-Time RMSE** = `sqrt(mean((predicted wait hours − actual wait hours)^2))`
   on aligned finite labels.
6. **NumPy Vectorization Speedup** = median loop runtime / median NumPy runtime
   over repeated `time.perf_counter()` measurements on a synthetic numeric
   workload. It is a microbenchmark, not an end-to-end application speedup.

Arrival delay is `actual_arrival − scheduled_arrival`. Waiting time is never
substituted with arrival delay: it requires an explicit waiting-time field or
actual berth-start minus actual arrival. A baseline prediction is an arithmetic
mean of available historical waits whose observation time is strictly before
the prediction timestamp. The historical average arrival delay is descriptive,
not a future forecast.

## Requirement-to-implementation mapping

| Objective | Implementation |
|---|---|
| OOP scraping, shared HTTP, JNPT/Chennai polymorphism | `scrapers/port_scraper.py` |
| Source configuration and environment overrides | `config/live_sources.json`, `.env.example`, `live_engine/config.py` |
| Independent scheduling, controls, recovery and collection | `live_engine/scheduler.py`, `live_engine/live_collector.py` |
| Identifier, draft, ETA and ETD extraction | `parser/regex_parser.py` |
| Vessel validation and dictionary conversion | `models/vessel.py` |
| Port/terminal capacity configuration | `models/port_terminal.py` |
| Raw JSON, Parquet partitions, manifest, checkpoint and recovery | `storage/file_manager.py` |
| Arrival delay, ATT, BOR, severity, rolling analysis | `analytics/congestion.py` |
| Descriptive delay baseline and leakage-aware wait baseline | `analytics/prediction.py` |
| Six core metrics and availability reasons | `evaluation/metrics.py` |
| Streamlit sections, user actions, filtering and data display | `app.py` |
| Dashboard loading/scrape/storage orchestration | `dashboard/data_service.py` |
| Dashboard visualizations | `dashboard/charts.py` |
| Formula details | `docs/analytics_formulas.md` |
| Regression and integration checks | `tests/` |

## Limitations

- JNPA's Daily Berthing Report URL is configured, but live scraper execution
  has not been performed. Its parser is tested with a local fixture reflecting
  the observed columns. Markup may change. Chennai is unset because the
  official vessel-position report observed during review is PDF.
- No AIS integration is implemented.
- MMSI validation checks nine-digit format only; it does not verify allocation
  or vessel identity. IMO validation checks its format and check digit, not an
  authoritative registry.
- Current example data is small and lacks explicit waiting-time labels and
  berth-start/end intervals. Wait RMSE, wait predictions, and some severity
  results are therefore unavailable on that data. Synthetic test records are
  useful for code-path demonstrations, not operational findings.
- Prediction is a rolling historical mean baseline. No trained machine
  learning model, real forecast accuracy, or predictive target has been
  established.
- BOR requires the user to configure berth capacity and a reporting window.
  Legacy actual arrival/departure timestamps serve as berth interval fallbacks;
  these may not equal actual berth-on/berth-off times.
- Precision requires manually verified labels. A benchmark is synthetic and
  machine-dependent.
- The storage manager uses a process-wide Singleton. Configure its base
  directory on first construction when embedding it in another application.

## Future enhancements

- Add source-specific selectors or adapters for verified official schedule
  pages, while monitoring terms, robots rules, and markup changes.
- Integrate an authorized AIS provider and retain provenance and observation
  timestamps.
- Collect verified wait labels, actual berth-on/berth-off times, terminal
  capacities, and historical snapshots at useful operational scale.
- Add an authorized Chennai HTML/API source and monitor public report formats.
- Compare the rolling baseline with chronological, walk-forward ML models only
  after sufficient labeled history is available.
- Add schema versioning, data-quality summaries, and richer timezone handling
  for ports with local schedule conventions.
