# Supply Chain & Maritime Port Congestion Predictor

## Project overview

This Python project demonstrates a modular workflow for collecting publicly
available port schedule tables, normalizing vessel calls, retaining historical
snapshots, and analyzing port congestion indicators. It supports JNPT, Chennai,
and Paradip scraper classes, JSON and PyArrow Parquet storage, Pandas/NumPy
analytics, a leakage-aware historical waiting-time baseline, evaluation
helpers, and a Streamlit dashboard.

The supplied JSON records and HTML fixtures are demonstration data. The
official JNPA Daily Berthing Report and Daily Status Report PDF were retrieved
and parsed in a robots-aware live verification on 2026-12-03. That run saved 13
new PDF observations; the history then contained 14 stored snapshots. The
Paradip's official daily traffic reports dated 2026-11-28, 2026-12-01, and
2026-12-03 were downloaded and parsed during source verification. Paradip is
enabled for collection. A controlled collector run on 2026-12-04 saved 26
observations from the 2026-12-03 report in one live JSON/Parquet snapshot.
Chennai scraper/parser exists, but Chennai is not live-verified. Collection is
disabled until an official, accessible schedule source is verified. No AIS provider
endpoint or credentials, nor manually verified extraction labels, are
included.

## Problem statement

Port congestion affects vessel waiting, turnaround, berth planning, and supply
chain schedules. Public schedules can present different table structures, and
historical analyses need consistent records and explicit assumptions. This
project provides a small, extensible foundation for those tasks while keeping
missing evidence visible.

## Objectives

- Model vessel calls and terminal configurations with validation.
- Provide polymorphic JNPT, Chennai, and Paradip scraper implementations.
  JNPA and Paradip sources are live-verified; Chennai is fixture-tested only.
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
Configured public port source (HTML or supported PDF)
        |
        v
Port registry -> BasePortScraper -> JNPTScraper / ChennaiScraper / ParadipScraper
        |
        v
BeautifulSoup + pandas.read_html / pypdf -> normalized vessel observations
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

Scraping checks `robots.txt`, uses request timeouts/retries and a minimum
delay. The existing scrapers handle static HTML tables; the JNPA Daily Status
Report is a supported PDF source using `pypdf`. JavaScript-rendered pages and
other unconfigured PDF report layouts are not assumed to be supported.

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
- pypdf for JNPA Status Report PDF text extraction
- Streamlit and Plotly for the dashboard; Matplotlib for existing static charts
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

The dashboard uses a navy and teal theme with five tabs:

- **Overview**: existing congestion assessment, four contextual KPI cards,
  collection freshness per port, and a map of configured and unavailable ports.
- **Vessels**: searchable observations with terminal, berth and status filters,
  readable UTC timestamps, and full record/history inspection.
- **Analytics**: interactive Plotly terminal counts, daily actual berth starts,
  waiting-time distribution, and average turnaround by terminal, in a responsive
  two-column layout.
- **Evaluation**: five visible metrics, sample evidence, formulas and explicit
  explanations for unavailable results.
- **Admin**: Collection & Scheduler, Storage & Recovery,
  Data Tools, and Evaluation Tools. Existing controls for source selection,
  manual scraping, scheduling, recovery, snapshots, exports, label uploads,
  prediction settings and on-demand benchmarks remain available here.

IMO/ETA Regex Extraction Precision is currently unavailable due to missing
source fields and manually verified labels, so it is hidden from the main
Evaluation tab. Its calculation, tests and academic documentation are retained;
label uploads and detailed results remain in Admin → Evaluation Tools.
The dashboard no longer displays AIS controls or diagnostics. The optional
backend adapter, collection behavior, tests and complete archive exports remain
unchanged.

The sidebar selects the port and **Live / Demo / Synthetic** dataset, runs one
controlled collection per click, and shows source health. Live is selected
initially when stored live observations exist; otherwise the included Demo
is selected. Demo and Synthetic views are prominently labeled. Chennai's live
collection is unavailable until configured and verified; historical and demo
records remain viewable. An empty Live selection never falls back to demo data.

Use **Stale after (hours)** in the sidebar to configure freshness (default 24
hours). Freshness uses each source's persisted `last_success_at`, including
successful collections with no new records. Missing/future timestamps show
"Freshness unknown". A recent collection does not guarantee a recent report.
All displayed timestamps use UTC.

Vessel status describes evidence in each stored observation, not current vessel
location. Actual departure supports Departed; an actual berth start without an
end/departure supports At berth. Waiting requires an explicit source waiting
status plus actual arrival evidence and no berth/departure events. Missing or
contradictory evidence stays Unknown. Estimated dates never establish status or
actual berth intervals. Existing Paradip call matching still supplies analytical
metrics without rewriting the observation table.

Fully empty table columns are hidden; partial missing cells display an em dash
without changing stored nulls. Observation counts include repeat sightings and
do not establish congestion or occupancy. Berth starts count distinct vessel,
port and actual berth-start events. Waiting and terminal ATT charts reuse the
existing analytical calls (including Paradip matching) and existing formulas.
They require actual timestamp pairs, collapse repeated call evidence, and
exclude conflicting event pairs or terminal assignments. No incomplete records
are joined by the chart helpers. Sample counts describe eligible calls only;
unsupported charts show a missing-evidence explanation. Missing metrics display Unavailable. Benchmarks run only on demand.

Saved dashboard copies remain archives and are never counted as new live
observations. Map markers indicate collection configuration, not vessel activity.
Coordinates are documented in `dashboard/ui_charts.py` and linked beneath the map
from JNPA, Paradip Port Authority and Chennai Port Authority publications.

The dashboard-refresh interval remains separate from scraping cadence.
The scheduler runs in a detached process, so it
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

### Streamlit Community Cloud

Set these root-level values in the app's **Secrets** settings (or put them
under a `[maritime]` TOML section):

```toml
MARITIME_DEPLOYMENT = "cloud"
JNPT_SCHEDULE_URL = "https://www.jnport.gov.in/page/daily-berthing-report/M2VlS0pwUXZ3akhSV0E0RDFUVlhxQT09"
PARADIP_SCHEDULE_URL = "https://paradipport.gov.in/traffic/"
```

The official URLs are already defaults in `config/live_sources.json`; Secrets
are useful for deployment overrides. After saving Secrets, reboot the app and
select **Live** and a configured port. **Collect Live Data** runs one bounded,
robots-aware collection for the selected active port, or for all active ports
when **All registered ports** is selected. Source errors appear on the page.
JNPT and Paradip are enabled by default; Chennai remains disabled. Active-port
selection is available under **Collection and scheduler settings**.

The detached scheduler is disabled in cloud mode. The cloud default storage
directory is a writable temporary directory; JSON/Parquet files and selection
settings there are **not guaranteed to persist** across app restarts or
redeployments. Export needed records from the dashboard. Cloud outbound access
to an official website must be confirmed by a collection run and its displayed
error/status; accessibility from a local machine does not prove cloud access.

## Live source setup

`config/live_sources.json` is the central configuration. Copy `.env.example`
to `.env` for local overrides; `.env` is ignored by Git. `JNPT_SCHEDULE_URL`
and `CHENNAI_SCHEDULE_URL` override the configured URLs. Other settings include
scrape interval, HTTP timeout/retries/backoff, request spacing, user agent,
storage/log directories, and dashboard refresh interval. The verified JNPA
pages required no credentials during the recorded run. AIS remains optional
and requires an operator-authorized endpoint and any credentials required by
that provider.

The configured JNPT URL is the official [JNPA Daily Berthing Report](https://www.jnport.gov.in/page/daily-berthing-report/M2VlS0pwUXZ3akhSV0E0RDFUVlhxQT09).
Its public HTML currently provides terminal, berth, vessel, berthed-on time,
and expected completion. These values are not ETA/ETD. IMO, MMSI, draft, and
schedule fields remain missing when the report does not provide them. The
scraper will refuse access if `robots.txt` disallows it; users must also
confirm current website terms.

The official [Chennai Daily Berth Allotment Details](https://www.chennaiport.gov.in/daily-birth-allotment-details)
page is present in configuration and the scraper has fixture-tested parsing
for vessel name, movement time, from/to berth, movement type, and berthing
status. **Collection is disabled and no live Chennai records are stored.** The
configured URL returned a JavaScript application shell on 2026-12-04. The
authority also advertises Daily Vessels Expected, Daily Vessels Position, and
Vessel Position After BM PDF reports. On 2026-12-04 the tested position PDF
paths returned HTTP 503 from the reachable non-www hostname; its `robots.txt`
path returned HTML rather than a readable policy, while the configured www
hostname refused connections. Indexed 2025 PDFs show berth, vessel, draft,
arrived/berthed and ETD columns, but do not verify a current downloadable
report or an actual departure field. Collection remains disabled until current
access, policy, report layout, and field meanings are verified.

The [Paradip traffic archive](https://paradipport.gov.in/traffic/) links official
daily traffic PDFs. Its robots policy permits the archive and PDF paths. Reports
from [28 November](https://www.paradipport.gov.in/uploads/2026/11/dtr2811.pdf),
[1 December](https://www.paradipport.gov.in/uploads/2026/12/dtr0112.pdf), and
[3 December 2026](https://www.paradipport.gov.in/uploads/2026/12/dtr0312.pdf)
were downloaded and checked for report date, layout, and event fields. The
scraper records vessel, berth, draft, port arrival (ARRVL), ready time (READY),
berth start (BERTH), estimated departure (ETD/SLD column), and actual departure
only when an explicit `SLD:` remark confirms sailing before the report's 06:00
snapshot. The separate movement table mixes planned and past entries and is
excluded from actual-event claims. Repeated daily observations are preserved
raw and joined for analytics using vessel name plus exact arrival timestamp.
No authoritative berth capacity is configured, so live BOR remains unavailable.

JNPA's official [Daily Status Report page](https://www.jnport.gov.in/page/jnpa-daily-status-report-/UzRnRVNDdXAzUHlmcm5jbGM3dHVPdz09)
is configured as an additional source. Its linked PDF is parsed with `pypdf`
when available; failure to retrieve or parse it does not discard the Daily
Berthing Report observation. The PDF dependency is declared in
`requirements.txt`. In the 2026-12-03 live run, the correct `Daily_Status_...`
PDF returned HTTP 200 and yielded 13 observations. The collection added 13
new PDF observations; the Daily Berthing rows were duplicates and were not
written again. The stored history contained 14 snapshots after that run.

Evidence types in this repository are distinct: the 2026-12-03 JNPA fetches
are live measurements; the 14-snapshot count includes earlier/legacy
historical observations; `data/vessel_data.json` and generated demo records
are demonstration data; fixture and mocked tests validate parser and adapter
behavior only. The vectorization result is a synthetic benchmark. None of
those demonstration/test results is live extraction precision, BOR, or wait
prediction accuracy.

## Optional AIS collection

`ais.AISDataAdapter` is called by `LiveCollector` and the scheduler when
`AIS_API_URL` is configured. AIS runs in its own scheduler worker and writes
separate `kind=ais` snapshots, so an AIS outage does not stop port scrapes and
port errors do not stop AIS collection. The provider URL must be supplied by
the user; this project does not select a provider or claim live AIS operation.
Set `AIS_API_PROVIDER` to `generic`, `aishub`, `datalastic`, or `vesselfinder`
for provider response mapping. `AIS_API_URL` is always supplied by the
operator; `AIS_API_TOKEN` is optional or required according to the selected
account. The adapter normalizes available identifiers, position, speed,
course, navigation status, draft, destination, ETA, and actual departure.
Tests use mocked responses only; no provider is configured as a live service.

## Evaluation evidence workflow

For regex precision, prepare a JSON file with parser-extracted rows, manually
verified expected values in matching order, and an explicit verification flag:

```json
{
  "manually_verified": true,
  "extracted": [
    {"imo": "IMO 9876543", "eta": "2026-12-01T08:00:00+00:00"}
  ],
  "verified": [
    {"imo": "9876543", "eta": "2026-12-01T08:00:00Z"}
  ]
}
```

Upload this JSON in the Evaluation section. Its row-list calculation is valid
IMO+ETA records divided by total raw rows; retain the source rows and review
record with the submitted results. The flag is an operator attestation, not
automatic verification.

After live collector runs, export the persisted request counters without
starting another crawl:

```bash
python -m live_engine.scheduler --export-crawl-metrics reports/crawl-metrics.json
```

The export includes success/attempt counts, source URL, status and counter
scope. The counts include `robots.txt` requests and retries, so state this
scope when comparing with a rubric that counts unique schedule URLs.
Dashboard evaluation identifies its selected dataset; included/synthetic data
are demonstrations. Vectorization results are synthetic microbenchmarks and
must not be described as live performance.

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

## Evaluation metrics and evidence

All metrics are returned as available or unavailable with a reason. No
evaluation target or performance score is assumed by this project.

| Metric and formula | Current result | Data source and evidence status |
|---|---|---|
| **Crawl Success Rate** = successful HTTP requests / total HTTP attempts × 100 | JNPA latest collection: **4/4 = 100%**. Chennai latest attempt: **0/4 = 0%** (robots requests timed out). These are separate source runs, not a pooled score. | Live request counters. Includes robots.txt and retries; JNPA’s four successful requests covered robots check, schedule page, status page and PDF. |
| **Regex Extraction Precision** = manually verified valid IMO+ETA rows / total raw rows × 100 | **Unavailable**; no manually verified ground-truth labels were provided. JNPA’s 13 valid rows out of 22 raw rows is extraction yield, **not precision**. | Requires source-aligned manually verified labels loaded with `evaluation.metrics.load_verified_labels()` and `ground_truth_verified=True`. |
| **Average Turnaround Time (ATT)** = mean(actual departure − actual arrival), hours | The stored Paradip live snapshot yields **69.82 hours across 6 complete analytical calls**. A separate three-report local check yielded 125.72 hours across 17 calls. The included demonstration JSON yields 8.6 hours across 5 calls. | The live value is source-backed but limited to one stored report; none of these values establish completeness. The 8.6-hour value is demonstration data. |
| **Berth Occupancy Ratio (BOR)** = merged occupied berth-hours / (berth capacity × reporting-window hours) × 100 | **Unavailable on live data**: verified actual berth-end/departure, configured terminal capacity and an explicit reporting window are not available together. Included JSON BOR is also unavailable because it lacks actual berth intervals. | Requires real berth intervals and capacity/window inputs. Expected completion is a schedule estimate, not an actual berth-end event. |
| **Wait-Time RMSE** = `sqrt(mean((predicted wait hours − actual wait hours)^2))` on aligned finite labels | The stored Paradip live snapshot yields **44.11 hours RMSE on 5 chronologically scored calls**. A separate three-report local check yielded 35.15 hours on 13 predictions. | Source-backed checks on a small number of reports, not representative operational accuracy claims. The predictor uses only labels available before each prediction time. |
| **NumPy Vectorization Speedup** = median loop runtime / median NumPy runtime | **11.27×** in the recorded run. | Synthetic one-million-value microbenchmark, five repetitions, measured 2026-12-04. Not live performance or end-to-end application speedup. |

For row-list inputs, regex precision is correct manually verified IMO+ETA
records divided by total raw rows. The legacy field-mapping input uses a
field-level denominator. Neither mode can be reported as ground-truth
precision without verified labels. Crawl counters include `robots.txt` and
retries.

Arrival delay is `actual_arrival − scheduled_arrival`. Waiting time is never
substituted with arrival delay: it requires an explicit waiting-time field or
actual berth-start minus actual arrival. A baseline prediction is an arithmetic
mean of available historical waits whose observation time is strictly before
the prediction timestamp. The historical average arrival delay is descriptive,
not a future forecast.

## Requirement-to-implementation mapping

| Objective | Implementation |
|---|---|
| OOP scraping, shared HTTP, JNPT/Chennai/Paradip polymorphism | `scrapers/port_scraper.py`, `scrapers/paradip_scraper.py` |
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
| Dashboard visualizations | `dashboard/ui_charts.py` (interactive), `dashboard/charts.py` (static) |
| Formula details | `docs/analytics_formulas.md` |
| Regression and integration checks | `tests/` |

## Limitations

- JNPA Daily Berthing and Daily Status Report were live-verified on
  2026-12-03. The run saved 13 new PDF observations and the history contained
  14 snapshots afterward. This is limited to the captured reports; it does not
  establish completeness or extraction accuracy against ground truth.
- Chennai remains disabled and unverified. Parser results in tests are
  fixture/mock evidence only; current official PDFs could not be verified.
- Paradip extraction is validated against three official reports and is enabled.
  The checked reports are a small local sample, not proof of archive-wide layout
  stability or completeness. The archive may later become inaccessible or stale.
- Other Chennai PDF reports are not individually configured; the provider's
  live robots policy and report access still need operational verification.
- No AIS provider URL or credentials are supplied. The adapter and independent
  scheduler path require an authorized provider configuration before live use.
- MMSI validation checks nine-digit format only; it does not verify allocation
  or vessel identity. IMO validation checks its format and check digit, not an
  authoritative registry.
- The included example JSON lacks waiting-time labels and berth-start/end
  intervals. Paradip reports provide observed arrival-to-berth waits; the
  three-report RMSE check is too small to establish operational accuracy.
  Synthetic test records are useful for code-path demonstrations only.
- Prediction is a rolling historical mean baseline. No trained machine
  learning model, real forecast accuracy, or predictive target has been
  established.
- BOR requires observed berth-start data (with actual departure as a possible
  interval end), configured berth capacity, and a reporting window. Port
  arrival alone does not establish berth occupancy.
- Precision requires manually verified labels. A benchmark is synthetic and
  machine-dependent.
- The storage manager uses a process-wide Singleton. Configure its base
  directory on first construction when embedding it in another application.

## Future enhancements

- Verify official source access and monitor terms, robots rules, and markup
  changes during deployment.
- Configure an authorized AIS provider and retain its credentials outside Git.
- Collect verified wait labels, actual berth-on/berth-off times, terminal
  capacities, and historical snapshots at useful operational scale.
- Compare the rolling baseline with chronological, walk-forward ML models only
  after sufficient labeled history is available.
- Add schema versioning, data-quality summaries, and richer timezone handling
  for ports with local schedule conventions.
