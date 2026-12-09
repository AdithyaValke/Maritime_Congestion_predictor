"""Advanced dashboard controls using the existing collection and data services."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any

import pandas as pd
import streamlit as st

from analytics.prediction import CongestionPredictor
from dashboard.data_service import (
    configured_capacities, generate_synthetic_data, load_included_data,
    prepare_dataframe, reporting_window as inferred_reporting_window,
    scrape_configured_port, terminal_capacity_form_defaults,
)
from dashboard.presentation import format_time as _format_time, safe_diagnostics, snapshot_kind
from dashboard.verification_upload import CSV_COLUMNS, CSV_TEMPLATE
from evaluation import metrics
from exceptions import ScrapingError, StorageError
from live_engine.config import PROJECT_ROOT
from live_engine.live_collector import LiveCollector
from live_engine.scheduler import SchedulerService
from storage.file_manager import SnapshotFileManager


def _launch_live_scheduler(config, interval_seconds: int) -> None:
    """Launch the independent scheduler process without tying it to a rerun."""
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
    """Advanced source and scheduler controls."""
    collector = LiveCollector(config)
    service = SchedulerService(config)
    scheduler_status = service.status()
    port_states = collector.read_status()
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
        st.rerun()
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
            _launch_live_scheduler(config, int(interval))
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


def _reload_sample() -> None:
    try:
        st.session_state.sample_records = load_included_data()
        st.session_state.pop("load_error", None)
        st.session_state.pending_dataset = "Sample"
    except (OSError, ValueError) as exc:
        st.session_state.load_error = str(exc)


def _generate_demo() -> None:
    st.session_state.synthetic_records = generate_synthetic_data(
        int(st.session_state.get("synthetic_count", 40))
    )
    st.session_state.pending_dataset = "Synthetic"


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


def _evaluation_tools(records):
    upload = st.file_uploader("Upload manually verified extraction labels (CSV or JSON)", type=["csv", "json"], key="truth_upload")
    st.caption("Verify each label against the original official report, not a copy of scraper output. Keep every source row in matching order; do not remove failed extractions to improve the score.")
    st.caption("Required CSV columns: " + ", ".join(CSV_COLUMNS) + ". Optional record_note is for review notes. Set manually_verified to true only after independent review of each row.")
    st.download_button("Download fictional verification CSV template", CSV_TEMPLATE,
                       file_name="fictional_verification_template.csv", mime="text/csv", key="verification_template")
    st.caption("The template contains a FICTIONAL EXAMPLE, not source evidence. Replace it with reviewed report records; its verification flag is false by default. Existing JSON uploads and legacy field mappings remain supported.")
    if st.button("Run vectorization benchmark", key="run_benchmark"):
        st.session_state.speedup = metrics.vectorization_speedup()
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
    return upload


def _data_management(records, snapshots, manager, config, dataset) -> None:
    st.caption(f"Exports and saved snapshots use {dataset} and the selected port. Historical archives retain their original provenance.")
    columns = st.columns(2)
    columns[0].button("Load included JSON dataset", on_click=_reload_sample)
    columns[1].number_input("Synthetic vessel count", min_value=5, max_value=500, value=40, step=5, key="synthetic_count")
    columns[1].button("Generate synthetic test data", on_click=_generate_demo)
    columns = st.columns(2)
    columns[0].download_button("Download processed CSV", prepare_dataframe(records).to_csv(index=False).encode(),
                               file_name=f"maritime_{dataset.lower()}.csv", mime="text/csv", disabled=not records)
    columns[1].download_button("Download selected records (JSON)", json.dumps(records, indent=2, default=str),
                               file_name=f"maritime_{dataset.lower()}.json", mime="application/json", disabled=not records)


def _storage_management(snapshots, manager, config, records, dataset) -> None:
    source_label = st.text_input("Snapshot source label", value="Dashboard snapshot")
    if st.button("Save historical snapshot", disabled=not records):
        try:
            # Copies of live history are archives, not additional observations.
            path = manager.save_snapshot(records, source={"kind": "dashboard_export", "dataset": dataset, "label": source_label})
            st.success(f"Saved {path.name}. JSON and processed history retained.")
        except (StorageError, OSError) as exc:
            st.error(f"Could not save snapshot: {exc}")
    st.markdown("**Historical snapshots**")
    st.dataframe(pd.DataFrame([{
        "Snapshot": snapshot.get("snapshot_id"), "Recorded at (UTC)": _format_time(snapshot.get("snapshot_timestamp")),
        "Dataset / evidence": snapshot_kind(snapshot), "Records": len(snapshot.get("records", [])),
        "Processed format": snapshot.get("processed_format"),
    } for snapshot in snapshots if snapshot_kind(snapshot) != "ais"]), hide_index=True, width="stretch", height=180)
    st.download_button("Download historical archive (all datasets)", json.dumps(snapshots, indent=2, default=str),
                       file_name="maritime_history.json", mime="application/json", disabled=not snapshots)
    if st.button("Recover last successful snapshot"):
        try:
            recovered = manager.recover_last_successful_crawl()
            if recovered:
                st.success("Recovered the last successful snapshot and repaired the checkpoint.")
                st.json(_port_diagnostics(recovered), expanded=False)
            else:
                st.info("No completed snapshot is available for recovery.")
        except (StorageError, OSError) as exc:
            st.error(f"Recovery failed: {exc}")
    st.caption(f"Storage location: {config.storage_dir}")
    try:
        checkpoint = manager.read_checkpoint()
        st.caption("Checkpoint available" if checkpoint else "No checkpoint recorded")
        st.json(_port_diagnostics(checkpoint or {}), expanded=False)
    except (StorageError, OSError) as exc:
        st.error(f"Checkpoint unavailable: {exc}")


def _custom_collection(config) -> None:
    manager = SnapshotFileManager(base_dir=config.storage_dir)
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


def _port_diagnostics(value):
    """Keep only port information in displayed diagnostics; storage is unchanged."""
    if isinstance(value, dict):
        source = value.get("source")
        if (isinstance(source, str) and source.casefold() == "ais") or (isinstance(source, dict) and source.get("kind") == "ais"):
            return {"ports": _port_diagnostics(value.get("ports", {}))}
        return safe_diagnostics({key: _port_diagnostics(item) for key, item in value.items()
                if key.casefold() != "ais" and not key.casefold().startswith("ais_")})
    if isinstance(value, list):
        return [_port_diagnostics(item) for item in value]
    return safe_diagnostics(value)


def _collection_diagnostics(config) -> None:
    if st.checkbox("Show technical diagnostics"):
        collector = LiveCollector(config)
        st.json(_port_diagnostics({"Collection": collector.read_status(),
                 "Scheduler": SchedulerService(config).status(),
                 "Last manual collection": st.session_state.get("live_manual_results"),
                 "Storage error": st.session_state.get("storage_error"),
                 "Sample load error": st.session_state.get("load_error")}))


def render_admin(records, analytical_records, snapshots, manager, config, dataset):
    st.subheader("Administration")
    with st.expander("Collection & Scheduler"):
        _collection_settings(config)
        _custom_collection(config)
        _collection_diagnostics(config)
    with st.expander("Storage & Recovery"):
        _storage_management(snapshots, manager, config, records, dataset)
    with st.expander("Data Tools"):
        _data_management(records, snapshots, manager, config, dataset)
    with st.expander("Evaluation Tools"):
        with st.expander("Analysis settings"):
            capacities, window = _analysis_inputs(analytical_records, config, dataset)
        upload = _evaluation_tools(analytical_records)
        diagnostics = st.container()
    return capacities, window, upload, diagnostics
