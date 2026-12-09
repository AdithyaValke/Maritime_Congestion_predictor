"""Streamlit entry point for the maritime port congestion dashboard.

Run with ``streamlit run app.py`` after installing ``requirements.txt``.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit

import pandas as pd
import streamlit as st

from analytics.congestion import CongestionAnalyzer
from analytics.prediction import CongestionPredictor
from dashboard.data_service import (
    generate_synthetic_data,
    filter_records_by_port,
    load_included_data,
    prepare_dataframe,
)
from dashboard.presentation import (
    live_records, meaningful_values, vessel_table,
    vessel_statuses, freshness, format_time as _format_time,
)
from dashboard.call_records import derive_paradip_calls
from dashboard.admin import render_admin
from dashboard.verification_upload import parse_verification_upload
from dashboard.ui_charts import (
    terminal_activity, berth_start_activity, waiting_distribution, terminal_turnaround,
    port_map, PORT_LOCATIONS,
)
from evaluation.metrics import (
    MetricResult,
    average_turnaround_time,
    berth_occupancy_ratio,
    crawl_success_rate,
    regex_extraction_precision,
    wait_time_rmse,
)
from exceptions import StorageError
from live_engine.config import load_config
from live_engine.live_collector import LiveCollector
from storage.file_manager import SnapshotFileManager


st.set_page_config(
    page_title="Maritime Port Congestion Predictor", page_icon="⚓", layout="wide",
    initial_sidebar_state="expanded",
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
    for key in ("vessel_search", "terminal_filter", "berth_filter", "status_filter", "vessel_details"):
        st.session_state.pop(key, None)


def _vessel_activity(frame: pd.DataFrame) -> None:
    st.subheader("Vessel observations")
    controls = st.columns([2, 1, 1, 1])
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
    statuses = vessel_statuses(frame)
    selected_status = controls[3].selectbox("Vessel status", ["All", "Waiting", "At berth", "Departed", "Unknown"], key="status_filter")
    if selected_status != "All":
        visible = visible[statuses.loc[visible.index].eq(selected_status)]
    table = vessel_table(visible).fillna("—")
    icons = {"Waiting": "◷", "At berth": "⚓", "Departed": "↗", "Unknown": "?"}
    table.insert(1 if len(table.columns) else 0, "Status", statuses.loc[visible.index].map(lambda status: f"{icons[status]} {status}"))
    if visible.empty:
        st.caption("No observations match these filters.")
    elif table.empty:
        st.caption("These observations contain no displayable vessel fields.")
    else:
        st.dataframe(table, width="stretch", hide_index=True,
                     height=min(550, 36 + 35 * len(table)),
                     column_config={name: st.column_config.TextColumn(name, width="large" if name == "Vessel name" else "medium") for name in table.columns})
    st.caption(f"{len(visible):,} of {len(frame):,} observations · Times UTC · ETD is scheduled; actual departure requires a confirmed event.")
    st.caption("Status describes evidence in each stored observation, not current vessel location. Arrival alone does not prove waiting; missing events remain Unknown.")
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


def render_kpi_card(column, label, value, context) -> None:
    with column:
        with st.container(border=True):
            st.metric(label, value)
            st.caption(context)


def _headline_metrics(records, analytical_records, rmse, dataset) -> None:
    att = average_turnaround_time(analytical_records)
    complete = att.details.get("valid_turnaround_records")
    columns = st.columns(4)
    render_kpi_card(columns[0], "Stored vessel observations", f"{len(records):,}",
                    f"{len(records):,} stored observations · repeat sightings may occur")
    render_kpi_card(columns[1], "Average Turnaround Time", f"{att.value:.2f} h" if att.available else "Unavailable",
                    f"Based on {complete:,} complete vessel calls" if complete is not None else att.reason)
    scored = rmse.details.get("scored_predictions")
    render_kpi_card(columns[2], "Waiting-Time Prediction RMSE", f"{rmse.value:.2f} h" if rmse.available else "Unavailable",
                    f"Based on {scored:,} scored predictions" if scored is not None else rmse.reason)
    render_kpi_card(columns[3], "Complete vessel calls", f"{complete:,}" if complete is not None else "Unavailable",
                    "Valid actual arrival and departure pairs in analytical records")
    if dataset == "Live":
        st.caption("Paradip metrics use the existing matched calls. Other sources retain their existing analytical records; counts are not a census of unique vessels.")


def render_analytics(frame, analytical_frame) -> None:
    st.subheader("Port activity")
    charts = [
        ("terminal", terminal_activity(frame),
         "Terminal activity is unavailable: no terminal labels were recorded.",
         "Counts stored observations, including repeat sightings. Observation count is not equivalent to congestion."),
        ("starts", berth_start_activity(frame),
         "Berth-start activity is unavailable: identifiable vessels and actual berth-start events are required.",
         "Repeated observations of the same vessel, port and actual berth-start timestamp count once. Missing dates do not establish zero activity."),
        ("waiting", waiting_distribution(analytical_frame),
         "Waiting-time distribution is unavailable: eligible calls need valid actual port arrival and actual berth-start timestamps.",
         "Uses existing analytical calls with actual arrival-to-berth evidence. Repeated or conflicting call evidence is filtered for this chart only."),
        ("turnaround", terminal_turnaround(analytical_frame),
         "Terminal turnaround is unavailable: eligible complete calls need a terminal, actual arrival and actual departure.",
         "Uses the existing ATT calculation on eligible complete calls. Terminals without complete calls are excluded."),
    ]
    # Streamlit stacks these columns on narrow screens.
    for offset in (0, 2):
        for column, (key, figure, explanation, context) in zip(st.columns(2), charts[offset:offset + 2]):
            with column:
                if figure is None:
                    st.info(explanation)
                else:
                    st.plotly_chart(figure, width="stretch", key=f"chart_{key}")
                    if key == "waiting":
                        st.caption(f"{figure.layout.meta['eligible_calls']:,} eligible vessel calls")
                st.caption(context)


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


def _evaluation_dashboard(records, capacities, window, dataset, selected_port, rmse, upload, config, diagnostics) -> None:
    extracted, verified, manually_verified = None, None, False
    upload_error = None
    if upload is not None:
        try:
            payload = parse_verification_upload(upload.getvalue(), getattr(upload, "name", "labels.json"))
            extracted, verified = payload.get("extracted"), payload.get("verified")
            manually_verified = payload.get("manually_verified") is True
        except ValueError as exc:
            upload_error = f"Could not read extraction labels: {exc}"
            with diagnostics:
                st.error(upload_error)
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
    precision = (MetricResult.unavailable(upload_error, "%") if upload_error else
                 regex_extraction_precision(extracted, verified, ground_truth_verified=manually_verified))
    speedup = st.session_state.get("speedup", MetricResult.unavailable("Run the synthetic microbenchmark to measure speedup", "×"))
    precision_formula = ("Verified IMO + ETA rows / total raw rows × 100"
                         if not isinstance(extracted, dict) else "Correct extracted fields / compared extracted fields × 100 (legacy field mapping)")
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
        "Sample size / evidence": _metric_evidence(metric),
        "Status": "Available" if metric.available else "Unavailable",
        "Formula": formula, "Evidence type": evidence, "Missing data / explanation": metric.reason or "Required inputs available",
    } for label, metric, formula, evidence in metrics]), hide_index=True, width="stretch",
        column_order=["Metric", "Value", "Sample size / evidence", "Status"],
        column_config={"Metric": st.column_config.TextColumn(width=250),
                       "Sample size / evidence": st.column_config.TextColumn(width=390),
                       "Value": st.column_config.TextColumn("Result", width=140),
                       "Status": st.column_config.TextColumn(width=120)})
    st.markdown("**Regex Extraction Precision** compares uploaded extractions with labels independently checked against original official reports. Do not copy scraper output into the verified fields.")
    st.caption(f"Calculation: {precision_formula}. For row uploads, both IMO and ETA must match for a row to count as correct. The sample size comes from the uploaded evidence, independently of the selected port dataset.")
    if not precision.available:
        st.info(f"Regex Extraction Precision — Unavailable: {precision.reason}")
    unavailable = [(label, metric.reason) for label, metric, _, _ in metrics if not metric.available]
    if unavailable:
        with st.expander("Why are some metrics unavailable?"):
            for label, reason in unavailable:
                st.markdown(f"**{label}:** {reason}")
            st.caption("Live BOR requires authoritative capacity and valid occupancy intervals. RMSE requires observed waits and eligible historical predictions.")
    with diagnostics:
        for label, metric, formula, evidence in metrics:
            st.markdown(f"**{label}** · {formula}")
            st.caption(evidence)
            st.caption(f"Result: {metric.value:,.2f} {metric.unit or ''}" if metric.available else "Result: Unavailable")
            if metric.reason:
                st.caption(metric.reason)
            st.json(dict(metric.details), expanded=False)
    st.caption("Additional formula and evidence columns are available from the table column menu and Admin metric diagnostics. Measured values use the selected records. Unavailable means required evidence is missing; ETD and expected completion never count as actual departure.")


def _metric_evidence(metric) -> str:
    """Use sample sizes reported by the metric, not a guessed denominator."""
    details = metric.details
    if "valid_imo_eta_records" in details:
        return f"{details['total_raw_rows']:,} verified rows · {details['valid_imo_eta_records']:,} matching IMO/ETA rows"
    for key, label in (("valid_turnaround_records", "complete vessel calls"),
                       ("scored_predictions", "scored predictions"),
                       ("total_attempts", "HTTP attempts"),
                       ("total_raw_rows", "manually labeled raw rows"),
                       ("total_extracted_values", "compared fields")):
        if key in details:
            return f"{details[key]:,} {label}"
    if "by_port" in details:
        available = [row for row in details["by_port"].values() if row.get("ratio_percent") is not None]
        if available:
            return f"{sum(row['occupied_berth_hours'] for row in available):,.2f} occupied / {sum(row['available_berth_hours'] for row in available):,.2f} available berth-hours"
    if "size" in details:
        return f"{details['size']:,} elements × {details['repeats']} measured runs"
    return metric.reason or "See metric diagnostics"


def _source_status(config, selected_port) -> None:
    states = LiveCollector(config).read_status()
    for key, source in config.sources.items():
        if selected_port is not None and source.port != selected_port:
            continue
        state = states.get(key, {})
        status = ("Disabled" if not source.enabled else "Failed" if state.get("status") == "error"
                  else "Collected" if state.get("status") == "success" else "Configured")
        st.caption(f"{source.port}: {status}")
        st.caption(f"Last successful collection: {_format_time(state.get('last_success_at'))}")
        if state.get("status") == "error":
            st.error(f"{source.port} collection failed: {state.get('message') or 'Unknown source error'}")


def render_sidebar(config, live):
    with st.sidebar:
        st.markdown('<div class="brand">⚓ MARITIME MONITOR</div>', unsafe_allow_html=True)
        st.caption("Port Congestion Predictor")
        port_options = ["All registered ports", *sorted({source.port for source in config.sources.values()} |
                        {str(row['port']) for row in live + st.session_state.sample_records + st.session_state.get('synthetic_records', []) if row.get('port')})]
        selected_label = st.selectbox("Selected port", port_options, key="dashboard_selected_port")
        selected_port = None if selected_label == "All registered ports" else selected_label
        dataset = st.selectbox("Dataset", ["Live", "Sample", "Synthetic"], key="dataset",
                               format_func=lambda value: "Demo (included sample)" if value == "Sample" else value)
        for source in config.sources.values():
            if not source.enabled and (selected_port is None or source.port == selected_port):
                st.caption(f"{source.port} live collection unavailable. Stored history and demo records remain viewable.")
        collector = LiveCollector(config)
        active_ports = set(collector.read_active_ports())
        targets = [key for key, source in config.sources.items() if source.enabled
                   and key in active_ports and (selected_port is None or source.port == selected_port)]
        if st.button("Collect Live Data", type="primary", key="collect_live_data", disabled=not targets, width="stretch"):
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
        if not targets:
            st.caption("No active configured source selected. Manage active ports in Admin.")
        if st.session_state.get("collection_error"):
            st.error(f"Live collection could not finish: {st.session_state.collection_error}")
        if config.cloud_mode:
            st.caption("Cloud collection runs once per click. Local JSON/Parquet history may disappear when the app restarts.")
        st.divider()
        st.markdown("**Source health**")
        # Invoked inside the sidebar, so Streamlit can refresh it safely.
        st.fragment(run_every=config.dashboard_refresh_seconds)(_source_status)(config, selected_port)
        st.divider()
        st.number_input("Stale after (hours)", min_value=1, max_value=720, value=24,
                        key="stale_hours", help="Flags a source whose last successful collection is older than this threshold.")
        st.caption("All displayed timestamps use UTC.")
    return dataset, selected_port


def render_overview(records, analytical_records, frame, rmse, config, dataset, selected_port, capacities, window):
    st.subheader("Congestion overview")
    analyzer = CongestionAnalyzer(frame, berth_capacities=capacities, reporting_window=window)
    score = analyzer.calculate_congestion()
    assessment = analyzer.congestion_assessment
    if score is None:
        st.info(f"**Insufficient data** · {assessment['reason'].replace('_', ' ')}. No congestion classification can be supported.")
    else:
        severity = assessment["severity"].title()
        display = {"Low": st.success, "Moderate": st.warning, "High": st.error}[severity]
        display(f"**{severity} congestion** · {score:.1f}/100 · existing weighted congestion score")
    _headline_metrics(records, analytical_records, rmse, dataset)
    st.info("These results represent stored vessel observations from official port reports, not a complete real-time census of all vessels.")
    left, right = st.columns([1, 1.5])
    with left:
        st.subheader("Data freshness")
        if dataset != "Live":
            st.caption("Demo and Synthetic records are demonstration data. Live collection times below do not describe their freshness.")
        states = LiveCollector(config).read_status()
        for key, source in config.sources.items():
            if selected_port is not None and source.port != selected_port:
                continue
            timestamp = states.get(key, {}).get("last_success_at")
            label = freshness(timestamp, st.session_state.stale_hours)
            text = f"**{source.port} · {label}**\n\nLast successful collection: {_format_time(timestamp)}"
            if not source.enabled:
                text += " · Live collection disabled"
            if label == "Stale":
                st.warning(text)
            elif label == "Fresh":
                st.success(text)
            else:
                st.info(text)
        st.caption("Collection freshness does not guarantee that the source report itself is recent. Report and observation timestamps are available in vessel details.")
    with right:
        render_port_map(config)


def render_port_map(config):
    st.subheader("Port network")
    st.plotly_chart(port_map(config.sources), width="stretch", key="port_network")
    st.caption("Markers show source configuration, not vessel counts or live activity. Disabled ports are shown with a gray ×.")
    st.caption("Coordinate sources: " + " · ".join(f"[{row['Port']}]({row['source']})" for row in PORT_LOCATIONS))


def _read_snapshots(manager):
    try:
        snapshots = manager.read_history()
        st.session_state.pop("storage_error", None)
        return snapshots
    except (StorageError, OSError) as exc:
        st.session_state.storage_error = str(exc)
        return []


def render_dashboard(config, dataset, selected_port):
    """Refresh stored views only; scraping is always triggered by a button."""
    if "pending_dataset" in st.session_state:
        st.rerun()  # Dataset changes from Admin also refresh sidebar controls.
    manager = SnapshotFileManager(base_dir=config.storage_dir)
    snapshots = _read_snapshots(manager)
    if dataset == "Synthetic" and "synthetic_records" not in st.session_state:
        st.session_state.synthetic_records = generate_synthetic_data()
    all_records = (live_records(snapshots) if dataset == "Live" else st.session_state.sample_records
                   if dataset == "Sample" else st.session_state.synthetic_records)
    records = filter_records_by_port(all_records, selected_port)
    scope = (dataset, selected_port)
    if st.session_state.get("view_scope") != scope:
        for key in ("vessel_search", "terminal_filter", "berth_filter", "status_filter", "vessel_details"):
            st.session_state.pop(key, None)
        st.session_state.view_scope = scope
    if dataset != "Live":
        st.warning(f"DEMONSTRATION DATA — {'Demo (included sample)' if dataset == 'Sample' else dataset}. These records do not represent real port operations.")
    else:
        st.caption("LIVE DATA · Stored source observations, not a real-time vessel census.")
    if st.session_state.get("storage_error"):
        st.warning("Historical storage could not be read. See Admin → Collection & Scheduler diagnostics.")
    if st.session_state.get("load_error") and dataset == "Sample":
        st.error(f"Included demo data could not be read: {st.session_state.load_error}")
    if not records:
        st.info(f"No {dataset.lower()} observations for this port. Choose another dataset or use Admin data controls.")
    frame = prepare_dataframe(records)
    # Existing matching is exclusively responsible for Paradip analytical calls.
    analytical_records = ([row for row in records if row.get("port") != "Paradip"] + derive_paradip_calls(records)
                          if dataset == "Live" else records)
    analytical_frame = prepare_dataframe(analytical_records)
    rmse = _wait_evaluation(analytical_records, dataset)
    overview, vessels, analytics, evaluation, admin = st.tabs(["Overview", "Vessels", "Analytics", "Evaluation", "Admin"])
    # Render controls first so every tab uses the same settings on this rerun.
    with admin:
        capacities, window, upload, diagnostics = render_admin(records, analytical_records, snapshots, manager, config, dataset)
    with overview:
        render_overview(records, analytical_records, analytical_frame, rmse, config, dataset, selected_port, capacities, window)
    with vessels:
        _vessel_activity(frame)
    with analytics:
        render_analytics(frame, analytical_frame)
        _analytics(analytical_records, analytical_frame, capacities, window, dataset)
    with evaluation:
        st.subheader("Project evaluation")
        _evaluation_dashboard(analytical_records, capacities, window, dataset, selected_port, rmse, upload, config, diagnostics)


def main() -> None:
    _initialize_state()
    config = _app_config()
    try:
        manager = SnapshotFileManager(base_dir=config.storage_dir)
        snapshots = _read_snapshots(manager)
        # Check collection storage before rendering its controls.
        LiveCollector(config, manager)
    except (StorageError, OSError) as exc:
        st.error(f"Live storage is unavailable at {config.storage_dir}: {exc}")
        return
    if "pending_dataset" in st.session_state:
        _select_dataset(st.session_state.pop("pending_dataset"))
    live = live_records(snapshots)
    st.session_state.setdefault("dataset", "Live" if live else "Sample")
    st.markdown("""<style>
        .brand {color: #14B8A6; font-size: 1rem; font-weight: 700;
                letter-spacing: .08em; padding: .5rem 0;}
        h1 {letter-spacing: -.025em;} h2, h3 {letter-spacing: -.015em;}
        [data-testid="stMetric"] {background: #162235; border-radius: 12px; padding: .5rem;}
        [data-testid="stMetricValue"] {font-size: 1.7rem;}
        </style>""", unsafe_allow_html=True)
    dataset, selected_port = render_sidebar(config, live)
    st.title("Maritime Port Congestion Predictor")
    st.caption(f"{selected_port or 'All registered ports'} · {'Demo' if dataset == 'Sample' else dataset} · Official port observations and evidence-based analysis")
    st.fragment(run_every=config.dashboard_refresh_seconds)(render_dashboard)(config, dataset, selected_port)


if __name__ == "__main__":
    main()
