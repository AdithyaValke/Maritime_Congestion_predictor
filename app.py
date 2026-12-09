"""Streamlit entry point for the maritime port congestion dashboard.

Run with ``streamlit run app.py`` after installing ``requirements.txt``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any
from urllib.parse import urlsplit

import pandas as pd
import streamlit as st

from analytics.congestion import CongestionAnalyzer
from analytics.prediction import CongestionPredictor
from dashboard.data_service import (
    configured_capacities,
    generate_synthetic_data,
    filter_records_by_port,
    load_included_data,
    prepare_dataframe,
    reporting_window as inferred_reporting_window,
    scrape_configured_port,
    terminal_capacity_form_defaults,
)
from dashboard.live_metrics import summarize_live_observations
from dashboard.presentation import (
    activity_charts, live_records,
    meaningful_values, snapshot_kind, vessel_table,
)
from dashboard.call_records import derive_paradip_calls
from evaluation.metrics import (
    MetricResult,
    average_turnaround_time,
    berth_occupancy_ratio,
    crawl_success_rate,
    regex_extraction_precision,
    vectorization_speedup,
    wait_time_rmse,
)
from exceptions import ScrapingError, StorageError
from ais.matching import merge_vessel_records
from live_engine.config import PROJECT_ROOT, load_config
from live_engine.live_collector import LiveCollector
from live_engine.scheduler import SchedulerService
from storage.file_manager import SnapshotFileManager


st.set_page_config(
    page_title="Maritime Port Congestion Predictor", page_icon="⚓", layout="wide",
    initial_sidebar_state="collapsed",
)


def _app_config():
    """Read Streamlit secrets without requiring a local secrets file."""
    try:
        secrets = dict(st.secrets)
    except (FileNotFoundError, KeyError, OSError):
        secrets = {}
    try:
        host = urlsplit(st.context.url).hostname or ""
    except (AttributeError, RuntimeError, ValueError):
        host = ""
    return load_config(secrets=secrets, cloud_mode=host.endswith(".streamlit.app"))


def _launch_live_scheduler(interval_seconds: int) -> None:
    """Launch the independent scheduler process without tying it to a rerun."""
    config = _app_config()
    if config.cloud_mode:
        raise RuntimeError("Continuous scheduling is unavailable on Streamlit Community Cloud")
    environment = os.environ.copy()
    environment["MARITIME_SCRAPE_INTERVAL_SECONDS"] = str(interval_seconds)
    settings_dir = config.storage_dir / "data" / "live_control"
    settings_dir.mkdir(parents=True, exist_ok=True)
    (settings_dir / "scheduler_settings.json").write_text(
        json.dumps({"interval_seconds": interval_seconds}, indent=2),
        encoding="utf-8",
    )
    log_dir = config.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "scheduler_process.log").open("a", encoding="utf-8") as output:
        subprocess.Popen(
            [sys.executable, "-m", "live_engine.scheduler"],
            cwd=PROJECT_ROOT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )


def _collection_settings(config: Any) -> None:
    """Advanced source, scheduler, and AIS controls."""
    collector = LiveCollector(config)
    service = SchedulerService(config)
    scheduler_status = service.status()
    port_states = collector.read_status()
    ais_state = collector.read_ais_status()

    st.markdown("**AIS adapter**")
    st.caption(f"Configured: {'yes' if config.ais_endpoint else 'no'} · provider mapping: {config.ais_provider}")
    st.caption(f"Endpoint: {config.ais_endpoint or 'Unavailable'}")
    st.caption(f"Status: {ais_state.get('status', 'idle')} · last success: {ais_state.get('last_success_at') or 'Unavailable'}")
    if ais_state.get("message"):
        st.caption(f"AIS source failure/status: {ais_state['message']}")
    for failed_source, failure in (ais_state.get("source_failures") or {}).items():
        st.caption(f"{failed_source}: {failure}")
    st.markdown("**Scheduler configuration**")
    if config.cloud_mode:
        st.info("Continuous scheduling is local only. Use Collect Live Data for one controlled cloud run.")
    configured_sources = {
        key: source for key, source in config.sources.items() if source.enabled
    }
    active_now = collector.read_active_ports()
    selected_active = st.multiselect(
        "Active collection ports",
        options=list(configured_sources),
        default=[key for key in active_now if key in configured_sources],
        format_func=lambda key: configured_sources[key].port,
        help="Only selected configured ports will be scheduled. Selection is applied on scheduler start.",
        key="active_collection_ports",
    )
    if st.button(
        "Save active port selection",
        key="save_active_ports",
    ):
        collector.save_active_ports(selected_active)
        st.success("Active port selection saved. Existing histories are unchanged.")
    with st.expander("Source registry and diagnostics", expanded=False):
        registry = pd.DataFrame([{
            "Port": source.port,
            "Scraper": source.scraper_class or "Not registered",
            "Configuration": "configured" if source.enabled else source.configuration_status,
            "Latest status": port_states.get(key, {}).get("status", "idle"),
            "Last success": port_states.get(key, {}).get("last_success_at"),
            "Next run": port_states.get(key, {}).get("next_scheduled_at"),
            "New records": port_states.get(key, {}).get("records_collected"),
            "Source": source.endpoint or source.discovery_url,
            "Failure": port_states.get(key, {}).get("message"),
        } for key, source in config.sources.items()])
        st.dataframe(registry, width="stretch", hide_index=True)
    st.caption(
        f"Scheduler process: {'running' if scheduler_status['running'] else 'stopped'} · "
        f"interval: {int(scheduler_status['interval_seconds'])} seconds · "
        f"dashboard refresh: {config.dashboard_refresh_seconds} seconds"
    )
    interval = st.number_input(
        "Scraping interval (seconds)", min_value=30, max_value=86400,
        value=int(scheduler_status["interval_seconds"]), step=30,
        key="live_scrape_interval",
    )
    controls = st.columns(2)
    if controls[0].button(
        "Start scheduled scraping", disabled=config.cloud_mode or scheduler_status["running"] or not selected_active,
        key="start_live_scheduler",
    ):
        try:
            collector.save_active_ports(selected_active)
            _launch_live_scheduler(int(interval))
            st.success("Scheduler process start requested.")
            st.rerun()
        except OSError as exc:
            st.error(f"Could not start scheduler: {exc}")
    if controls[1].button(
        "Stop scheduled scraping", disabled=config.cloud_mode or not scheduler_status["running"],
        key="stop_live_scheduler",
    ):
        if service.request_stop():
            st.success("Graceful scheduler shutdown requested.")
            st.rerun()
        else:
            st.info("Scheduler is not running.")

    manual_actions = [(f"Scrape {source.port} now", source.port)
                      for key, source in configured_sources.items()
                      if key in collector.read_active_ports()]
    manual_columns = st.columns(max(1, len(manual_actions)))
    for column, (label, target) in zip(manual_columns, manual_actions):
        if column.button(label, key=f"manual_{target.casefold().replace(' ', '_')}"):
            with st.spinner("Collecting configured public schedules…"):
                try:
                    results = (
                        collector.collect_all() if target == "both"
                        else {target.casefold(): collector.collect_port(target)}
                    )
                    st.session_state.live_manual_results = results
                    for result in results.values():
                        if result.get("port"):
                            st.session_state.crawl_evidence[result["port"]] = result
                    st.rerun()
                except Exception as exc:
                    st.error(f"Manual scrape could not complete: {exc}")



def _initialize_state() -> None:
    if "sample_records" not in st.session_state:
        try:
            st.session_state.sample_records = load_included_data()
        except (OSError, ValueError) as exc:
            st.session_state.sample_records = []
            st.session_state.load_error = str(exc)
    st.session_state.setdefault("crawl_evidence", {})


def _select_dataset(dataset: str) -> None:
    st.session_state.dataset = dataset
    for key in ("vessel_search", "terminal_filter", "berth_filter", "vessel_details"):
        st.session_state.pop(key, None)


def _reload_sample() -> None:
    try:
        st.session_state.sample_records = load_included_data()
        st.session_state.pop("load_error", None)
        _select_dataset("Sample")
    except (OSError, ValueError) as exc:
        st.session_state.load_error = str(exc)


def _generate_demo() -> None:
    st.session_state.synthetic_records = generate_synthetic_data(
        int(st.session_state.get("synthetic_count", 40))
    )
    _select_dataset("Synthetic")


def _format_time(value: Any) -> str:
    timestamp = pd.to_datetime(value, utc=True, errors="coerce")
    return timestamp.strftime("%d %b %Y, %H:%M UTC") if pd.notna(timestamp) else "No timestamp recorded"


def _vessel_activity(frame: pd.DataFrame) -> None:
    st.subheader("3. Vessel Activity")
    controls = st.columns([2, 1, 1])
    search = controls[0].text_input("Search vessel, IMO or MMSI", key="vessel_search")
    visible = frame.copy()
    for control, field, label, key in (
        (controls[1], "terminal_name", "Terminal", "terminal_filter"),
        (controls[2], "berth", "Berth", "berth_filter"),
    ):
        values = meaningful_values(frame[field]) if field in frame else pd.Series(index=frame.index, dtype="object")
        options = ["All", *sorted(values.dropna().unique())]
        if values.isna().any():
            options.append("Not recorded")
        if st.session_state.get(key) not in options:
            st.session_state[key] = "All"
        selected = control.selectbox(label, options, key=key, disabled=len(options) == 1)
        if selected != "All":
            visible = visible[values.loc[visible.index].isna() if selected == "Not recorded"
                              else values.loc[visible.index].eq(selected)]
    if search.strip():
        fields = [field for field in ("vessel_name", "imo", "mmsi") if field in visible]
        mask = pd.Series(False, index=visible.index)
        for field in fields:
            mask |= visible[field].fillna("").astype(str).str.contains(search.strip(), case=False, regex=False)
        visible = visible[mask]
    table = vessel_table(visible)
    if visible.empty:
        st.caption("No observations match these filters.")
    elif table.empty:
        st.caption("These observations contain no displayable vessel fields.")
    else:
        st.dataframe(table, width="stretch", hide_index=True,
                     height=min(315, 36 + 35 * len(table)))
    st.caption(f"{len(visible):,} of {len(frame):,} observations · Times UTC · ETD is scheduled; actual departure requires a confirmed event.")
    with st.expander("Vessel history and details", expanded=False):
        st.caption("History is limited to the selected dataset, port and table filters. Names may refer to more than one vessel.")
        if not visible.empty:
            labels = {index: f"{row.get('vessel_name') or 'Unnamed vessel'} · {row.get('port') or 'Port not recorded'} · observation {position + 1}"
                      for position, (index, row) in enumerate(visible.iterrows())}
            if st.session_state.get("vessel_details") not in labels:
                st.session_state.pop("vessel_details", None)
            selected = st.selectbox("Observation details", list(labels),
                                    format_func=labels.get, key="vessel_details")
            row = visible.loc[selected]
            identifier = next((field for field in ("imo", "mmsi", "vessel_name")
                               if field in visible and meaningful_values(pd.Series([row.get(field)])).notna().any()), None)
            if identifier:
                matches = meaningful_values(visible[identifier]).eq(meaningful_values(pd.Series([row[identifier]])).iloc[0])
                st.caption(f"{int(matches.sum())} matching observations in this view.")
                st.json(visible.loc[matches].to_dict(orient="records"), expanded=False)
            else:
                st.json(row.dropna().to_dict(), expanded=False)


def _wait_evaluation(records: list[dict[str, Any]], dataset: str):
    walk_forward = CongestionPredictor(records).evaluate_chronological(
        prediction_time_column="actual_arrival" if dataset == "Live" else "scheduled_arrival"
    )
    if walk_forward["wait_rmse"] is None:
        return MetricResult.unavailable(walk_forward["reason"], "hours")
    scored = walk_forward["predictions"].dropna(
        subset=["predicted_wait_hours", "actual_wait_hours"]
    )
    return wait_time_rmse(scored["predicted_wait_hours"].tolist(),
                          scored["actual_wait_hours"].tolist())


def _headline_metrics(records: list[dict[str, Any]], analytical_records: list[dict[str, Any]],
                      rmse: MetricResult, dataset: str) -> None:
    st.subheader("2. Key Metrics")
    summary = summarize_live_observations(records)
    att = average_turnaround_time(analytical_records)
    columns = st.columns(4)
    columns[0].metric("Stored vessel observations", f"{len(records):,}")
    columns[1].metric("Recorded berth starts", f"{summary['actual_berth_start_count']:,}"
                      if summary["actual_berth_start_count"] else "Unavailable")
    columns[2].metric("Average Turnaround Time", f"{att.value:.2f} h" if att.available else "Unavailable")
    columns[3].metric("Waiting-Time Prediction RMSE", f"{rmse.value:.2f} h" if rmse.available else "Unavailable")
    st.caption(
        f"Turnaround: {att.details.get('valid_turnaround_records', 0)} complete calls · "
        f"RMSE: {rmse.details.get('scored_predictions', 0)} scored predictions. "
        "Unavailable means the selected data lacks the required events."
    )
    if dataset == "Live":
        calls = derive_paradip_calls(records)
        st.caption(f"{len(records):,} raw observations can include repeat sightings; "
                   f"{len(calls):,} Paradip calls can be matched from verified arrival events." if calls else
                   "Raw observations can include repeat sightings; a unique vessel call needs matching event evidence.")


def _charts(frame: pd.DataFrame) -> None:
    charts = activity_charts(frame)
    if not charts:
        return
    for column, (title, data, x, y) in zip(st.columns(len(charts)), charts):
        with column:
            st.markdown(f"**{title}**")
            st.bar_chart(data, x=x, y=y, height=200, width="stretch", color="#45b8ba")
    st.caption("Charts count recorded observations and berth starts, not berth occupancy.")


def _analysis_inputs(records: list[dict[str, Any]], config: Any, dataset: str):
    defaults = configured_capacities(records) if dataset != "Live" else {
        source.port: source.berth_capacity for source in config.sources.values()
        if source.berth_capacity is not None
    }
    ports = sorted({str(row['port']) for row in records if row.get('port')})
    capacities = {}
    st.caption("Analysis inputs apply only to the selected dataset and port. Live BOR requires a source-verified configured berth capacity.")
    for port in ports:
        if dataset == "Live" and port not in defaults:
            st.caption(f"{port}: no source-verified berth capacity; live BOR remains unavailable.")
            continue
        capacity = st.number_input(f"{port} berth capacity (0 = not supplied)", min_value=0,
                                   max_value=1000, value=defaults.get(port, 0),
                                   key=f"capacity_{dataset}_{port}")
        if capacity:
            capacities[port] = int(capacity)
    window = inferred_reporting_window(records)
    if st.checkbox("Set a custom reporting window", key=f"custom_window_{dataset}"):
        start = window[0] if window else pd.Timestamp.now(tz="UTC").floor("D")
        end = window[1] if window else start + pd.Timedelta(days=1)
        columns = st.columns(2)
        start_date = columns[0].date_input("Reporting window start", value=start.date(), key=f"window_start_{dataset}")
        end_date = columns[1].date_input("Reporting window end", value=end.date(), key=f"window_end_{dataset}")
        window = (pd.Timestamp(start_date, tz="UTC"), pd.Timestamp(end_date, tz="UTC")) if end_date > start_date else None
        if window is None:
            st.error("Reporting-window end must be after start.")
    if window:
        st.caption(f"Reporting window: {_format_time(window[0])} to {_format_time(window[1])}.")
    return capacities, window


def _analytics(records, frame, capacities, window, dataset) -> None:
    analyzer = CongestionAnalyzer(frame, berth_capacities=capacities, reporting_window=window)
    delays = analyzer.calculate_arrival_delay().dropna()
    score = analyzer.calculate_congestion()
    if not delays.empty:
        st.caption(f"Mean arrival delay: {delays.mean():.2f} h (scheduled versus actual arrival).")
    if score is not None:
        st.caption(f"Congestion severity: {analyzer.congestion_assessment['severity']} ({score:.1f}/100).")
    else:
        st.caption("Congestion severity needs supported delay, waiting and berth-occupancy inputs.")
    predictor = CongestionPredictor(records)
    predictions = predictor.predict_waiting_time(pd.Timestamp.now(tz="UTC"))
    available = [result for result in predictions.values() if result["predicted_wait_hours"] is not None]
    if available:
        st.caption("Predicted waiting time: " + " · ".join(f"{r['port']}: {r['predicted_wait_hours']:.2f} h" for r in available)
                   + ". Historical baseline, not an actual turnaround time.")
    else:
        st.caption("Predicted waiting time is unavailable without recent observed arrival-to-berth waits.")


def _evaluation_dashboard(records, capacities, window, dataset, selected_port, rmse) -> None:
    with st.expander("Evaluation inputs and benchmark", expanded=False):
        upload = st.file_uploader("Upload manually verified extraction labels (JSON)", type=["json"], key="truth_upload")
        if st.button("Run vectorization benchmark", key="run_benchmark"):
            st.session_state.speedup = vectorization_speedup()
        prediction_date = st.date_input("Prediction date (as-of UTC)", key="prediction_date")
        lookback = st.slider("Historical lookback (days)", 1, 90, 30)
        predictions = CongestionPredictor(records).predict_waiting_time(
            pd.Timestamp(prediction_date, tz="UTC"), lookback=f"{lookback}D"
        )
        st.dataframe(pd.DataFrame([{
            "Port": row["port"], "Predicted wait (h)": row["predicted_wait_hours"],
            "Training observations": row["training_observations"], "Explanation": row["reason"],
        } for row in predictions.values()]), hide_index=True)
        st.caption("The baseline uses only observed wait labels known before the selected date.")
    extracted, verified, manually_verified = None, None, False
    if upload is not None:
        try:
            payload = json.loads(upload.getvalue())
            if not isinstance(payload, dict):
                raise ValueError("Expected extracted and verified objects")
            extracted, verified = payload.get("extracted"), payload.get("verified")
            manually_verified = payload.get("manually_verified") is True
        except (ValueError, UnicodeDecodeError) as exc:
            st.error(f"Could not read extraction labels: {exc}")
    config = load_config()
    states = LiveCollector(config).read_status()
    session_stats = st.session_state.get("crawl_evidence", {})
    stats = [session_stats.get(source.port, states.get(key, {})) for key, source in config.sources.items()
             if source.enabled and (selected_port is None or source.port == selected_port)
             and session_stats.get(source.port, states.get(key, {})).get("attempted_requests")]
    if dataset != "Live":
        stats = []
    crawl = crawl_success_rate(
        sum(value.get("successful_requests", 0) for value in stats) if stats else None,
        sum(value.get("attempted_requests", 0) for value in stats) if stats else None,
    )
    precision = regex_extraction_precision(extracted, verified, ground_truth_verified=manually_verified)
    speedup = st.session_state.get("speedup", MetricResult.unavailable("Run the synthetic microbenchmark to measure speedup", "×"))
    precision_formula = ("Verified IMO + ETA rows / total raw rows × 100"
                         if isinstance(extracted, list) else "Correct extracted fields / compared extracted fields × 100 (legacy field mapping)")
    evidence_type = "Observed live history" if dataset == "Live" else f"{dataset} demonstration"
    metrics = [
        ("Crawl Success Rate", crawl, "Successful fetches / total attempts × 100", "Latest persisted crawl per selected live port"),
        ("Regex Extraction Precision", precision, precision_formula, "Uploaded manually verified labels (independent dataset)"),
        ("Average Turnaround Time", average_turnaround_time(records), "Mean(actual departure − actual arrival)", evidence_type),
        ("Berth Occupancy Ratio", berth_occupancy_ratio(records, window, capacities), "Occupied berth-hours / available berth-hours × 100", evidence_type + "; configured capacity and reporting window"),
        ("Waiting-Time Prediction RMSE", rmse, "√mean((predicted wait − observed wait)²)", evidence_type + "; chronological holdout"),
        ("NumPy Vectorization Speedup", speedup, "Median loop time / median NumPy time", "Synthetic microbenchmark; independent of selected dataset"),
    ]
    st.dataframe(pd.DataFrame([{
        "Metric": label, "Value": f"{metric.value:,.2f} {metric.unit or ''}" if metric.available else "Unavailable",
        "Formula": formula, "Evidence type": evidence, "Missing data / explanation": metric.reason or "Required inputs available",
    } for label, metric, formula, evidence in metrics]), hide_index=True, width="stretch")
    st.caption("Measured values use the selected records. Unavailable means required evidence is missing; ETD and expected completion never count as actual departure.")


def _data_management(records, snapshots, manager, config, dataset) -> None:
    st.caption(f"Exports and saved snapshots use {dataset} and the selected port. Historical archives retain their original provenance.")
    columns = st.columns(2)
    columns[0].button("Load included JSON dataset", on_click=_reload_sample)
    columns[1].number_input("Synthetic vessel count", min_value=5, max_value=500, value=40, step=5, key="synthetic_count")
    columns[1].button("Generate synthetic test data", on_click=_generate_demo)
    source_label = st.text_input("Snapshot source label", value="Dashboard snapshot")
    if st.button("Save historical snapshot", disabled=not records):
        try:
            # Copies of live history are archives, not additional observations.
            path = manager.save_snapshot(records, source={"kind": "dashboard_export", "dataset": dataset, "label": source_label})
            st.success(f"Saved {path.name}. JSON and processed history retained.")
        except (StorageError, OSError) as exc:
            st.error(f"Could not save snapshot: {exc}")
    columns = st.columns(2)
    columns[0].download_button("Download processed CSV", prepare_dataframe(records).to_csv(index=False).encode(),
                               file_name=f"maritime_{dataset.lower()}.csv", mime="text/csv", disabled=not records)
    columns[1].download_button("Download selected records (JSON)", json.dumps(records, indent=2, default=str),
                               file_name=f"maritime_{dataset.lower()}.json", mime="application/json", disabled=not records)
    st.markdown("**Historical snapshots**")
    st.dataframe(pd.DataFrame([{
        "Snapshot": snapshot.get("snapshot_id"), "Recorded at (UTC)": _format_time(snapshot.get("snapshot_timestamp")),
        "Dataset / evidence": snapshot_kind(snapshot), "Records": len(snapshot.get("records", [])),
        "Processed format": snapshot.get("processed_format"),
    } for snapshot in snapshots]), hide_index=True, width="stretch", height=180)
    st.download_button("Download historical archive (all datasets)", json.dumps(snapshots, indent=2, default=str),
                       file_name="maritime_history.json", mime="application/json", disabled=not snapshots)
    if st.button("Recover last successful snapshot"):
        try:
            recovered = manager.recover_last_successful_crawl()
            if recovered:
                st.success("Recovered the last successful snapshot and repaired the checkpoint.")
                st.json(recovered, expanded=False)
            else:
                st.info("No completed snapshot is available for recovery.")
        except (StorageError, OSError) as exc:
            st.error(f"Recovery failed: {exc}")
    if st.checkbox("Scrape a configured public schedule"):
        port = st.selectbox("Port", ["JNPT", "Chennai"], key="scrape_port")
        terminal_default, capacity_default = terminal_capacity_form_defaults(port)
        terminal = st.text_input("Terminal name", value=terminal_default)
        capacity = st.number_input("Berth capacity", min_value=1, max_value=500, value=capacity_default)
        endpoint = st.text_input("Public schedule URL", placeholder="https://public-site.example/schedule")
        if st.button("Fetch schedule", type="primary"):
            if not endpoint.strip():
                st.error("Enter a public schedule URL first.")
            else:
                try:
                    rows, stats = scrape_configured_port(port, terminal, endpoint.strip(), int(capacity))
                    manager.save_snapshot(rows, source={"kind": "live", "port": port, "endpoint": endpoint.strip()})
                    st.session_state.crawl_evidence[port] = stats
                    st.session_state.pending_dataset = "Live"
                    st.rerun()
                except (ScrapingError, StorageError, OSError, ValueError) as exc:
                    st.error(f"Schedule fetch failed: {exc}")
    if st.checkbox("Show technical diagnostics"):
        collector = LiveCollector(config)
        st.json({"Collection": collector.read_status(), "AIS": collector.read_ais_status(),
                 "Scheduler": SchedulerService(config).status(),
                 "Last manual collection": st.session_state.get("live_manual_results"),
                 "Storage error": st.session_state.get("storage_error"),
                 "Sample load error": st.session_state.get("load_error")})
        ais_rows = [row for snapshot in snapshots if snapshot_kind(snapshot) == "ais" for row in snapshot.get("records", [])]
        if ais_rows:
            st.caption("AIS estimates and matching diagnostics; independent from demonstration datasets.")
            st.json(merge_vessel_records(live_records(snapshots), ais_rows), expanded=False)


def main() -> None:
    """Render one dataset-scoped page with three collapsed advanced sections."""
    _initialize_state()
    config = _app_config()
    try:
        manager = SnapshotFileManager(base_dir=config.storage_dir)
    except (StorageError, OSError) as exc:
        st.error(f"Live storage is unavailable at {config.storage_dir}: {exc}")
        return
    try:
        snapshots = manager.read_history()
        st.session_state.pop("storage_error", None)
    except (StorageError, OSError) as exc:
        snapshots = []
        st.session_state.storage_error = str(exc)
    live = live_records(snapshots)
    if "pending_dataset" in st.session_state:
        _select_dataset(st.session_state.pop("pending_dataset"))
    st.session_state.setdefault("dataset", "Live" if live else "Sample")
    st.markdown("""<style>
        .block-container {padding-top: 1.3rem; padding-bottom: 1rem; max-width: 1500px;}
        h1 {font-size: 1.9rem !important;} h2 {font-size: 1.25rem !important;}
        [data-testid="stMetric"] {background: #152333; border: 1px solid #284052;
            border-radius: 9px; padding: .65rem .9rem;}
        [data-testid="stMetricValue"] {font-size: 1.65rem;}
        [data-testid="stVerticalBlock"] {gap: .65rem;}
        </style>""", unsafe_allow_html=True)
    st.title("Maritime Port Congestion Predictor")
    st.caption("Official port observations and evidence-based congestion analysis.")
    st.subheader("1. Live Port Monitoring")
    selectors = st.columns([1.3, 1, 2])
    port_options = ["All registered ports", *sorted({source.port for source in config.sources.values()} |
                    {str(row['port']) for row in live + st.session_state.sample_records + st.session_state.get('synthetic_records', []) if row.get('port')})]
    selected_label = selectors[0].selectbox("Selected port", port_options, key="dashboard_selected_port")
    selected_port = None if selected_label == "All registered ports" else selected_label
    dataset = selectors[1].selectbox("Dataset", ["Live", "Sample", "Synthetic"], key="dataset",
                                     format_func=lambda value: "Demo (included sample)" if value == "Sample" else value)
    scope = (dataset, selected_port)
    if st.session_state.get("view_scope") != scope:
        for key in ("vessel_search", "terminal_filter", "berth_filter", "vessel_details"):
            st.session_state.pop(key, None)
        st.session_state.view_scope = scope
    if dataset == "Synthetic" and "synthetic_records" not in st.session_state:
        st.session_state.synthetic_records = generate_synthetic_data()
    all_records = live if dataset == "Live" else st.session_state.sample_records if dataset == "Sample" else st.session_state.synthetic_records
    records = filter_records_by_port(all_records, selected_port)
    try:
        collector = LiveCollector(config, manager)
        states = collector.read_status()
    except (StorageError, OSError) as exc:
        st.error(f"Live collection storage is unavailable at {config.storage_dir}: {exc}")
        return
    status = " · ".join(
        f"{source.port}: " + (
            "Disabled" if not source.enabled else
            "Failed" if states.get(key, {}).get("status") == "error" else
            "Collected" if states.get(key, {}).get("status") == "success" else
            "Configured"
        ) for key, source in config.sources.items()
    )
    updated = [snapshot.get("snapshot_timestamp") for snapshot in snapshots
               if snapshot_kind(snapshot) == "live" and filter_records_by_port(snapshot.get("records", []), selected_port)]
    updated = pd.to_datetime(pd.Series(updated, dtype="object"), utc=True, errors="coerce").dropna()
    with selectors[2]:
        st.caption(status or "No registered collection source")
        st.caption(f"Last stored live observation: {_format_time(updated.max()) if not updated.empty else 'None yet'}")
    active_ports = set(collector.read_active_ports())
    targets = [key for key, source in config.sources.items()
               if key in active_ports and (selected_port is None or source.port == selected_port)]
    if not targets:
        st.caption("No active configured source is selected. Choose JNPT or Paradip in Collection and scheduler settings.")
    if st.button("Collect Live Data", key="collect_live_data", disabled=not targets):
        with st.spinner("Collecting selected official port sources…"):
            try:
                results = {key: collector.collect_port(config.sources[key].port) for key in targets}
            except Exception as exc:
                st.session_state.collection_error = str(exc)
            else:
                st.session_state.pop("collection_error", None)
                st.session_state.live_manual_results = results
                for result in results.values():
                    if result.get("port"):
                        st.session_state.crawl_evidence[result["port"]] = result
                st.session_state.pending_dataset = "Live"
        st.rerun()
    if config.cloud_mode:
        st.caption("Cloud collection runs once per click. Local JSON/Parquet history may disappear when the app restarts.")
    if st.session_state.get("collection_error"):
        st.error(f"Live collection could not finish: {st.session_state.collection_error}")
    for key in targets:
        state = states.get(key, {})
        if state.get("status") == "error":
            st.error(f"{config.sources[key].port} collection failed: {state.get('message') or 'Unknown source error'}")
    if dataset != "Live":
        st.warning(f"DEMONSTRATION DATA — {dataset}. These records do not represent real port operations.")
    else:
        st.caption("LIVE DATA · Stored source observations, not a real-time vessel census.")
    if st.session_state.get("storage_error"):
        st.warning("Historical storage could not be read. See Data, exports and recovery diagnostics.")
    if not records:
        st.info(f"No {dataset.lower()} observations for this port. Choose another dataset or use the collection and data controls below.")
    frame = prepare_dataframe(records)
    # Keep the observation table and counts raw; only derived calls feed live
    # calculations. Unmatched movements never become fabricated vessel calls.
    analytical_records = (
        [row for row in records if row.get("port") != "Paradip"]
        + derive_paradip_calls(records)
        if dataset == "Live" else records
    )
    analytical_frame = prepare_dataframe(analytical_records)
    rmse = _wait_evaluation(analytical_records, dataset)
    _headline_metrics(records, analytical_records, rmse, dataset)
    _vessel_activity(frame)
    st.subheader("4. Port Analytics")
    _charts(frame)
    summary_container = st.container()
    st.subheader("5. Project Evaluation")
    with st.expander("Analysis settings", expanded=False):
        capacities, window = _analysis_inputs(analytical_records, config, dataset)
    _evaluation_dashboard(analytical_records, capacities, window, dataset, selected_port, rmse)
    with summary_container:
        _analytics(analytical_records, analytical_frame, capacities, window, dataset)
    with st.expander("Collection and scheduler settings", expanded=False):
        _collection_settings(config)
    with st.expander("Data, exports and recovery", expanded=False):
        _data_management(records, snapshots, manager, config, dataset)


if __name__ == "__main__":
    st.fragment(run_every=_app_config().dashboard_refresh_seconds)(main)()
