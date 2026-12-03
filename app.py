"""Streamlit entry point for the maritime port congestion dashboard.

Run with ``streamlit run app.py`` after installing ``requirements.txt``.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from analytics.congestion import CongestionAnalyzer
from analytics.prediction import CongestionPredictor
from dashboard.charts import (
    arrival_delay_chart,
    berth_occupancy_chart,
    delay_time_series_chart,
    port_congestion_chart,
    waiting_comparison_chart,
)
from dashboard.data_service import (
    configured_capacities,
    generate_synthetic_data,
    load_included_data,
    prepare_dataframe,
    reporting_window as inferred_reporting_window,
    save_records,
    scrape_configured_port,
    terminal_capacity_form_defaults,
)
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
from storage.file_manager import SnapshotFileManager


st.set_page_config(
    page_title="Maritime Congestion Predictor",
    page_icon="⚓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _initialize_state() -> None:
    """Load the included project dataset once into Streamlit session state."""
    if "records" not in st.session_state:
        try:
            st.session_state.records = load_included_data()
            st.session_state.data_source = "Included JSON dataset"
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            st.session_state.records = []
            st.session_state.data_source = "Unavailable"
            st.session_state.load_error = str(exc)
    st.session_state.setdefault("crawl_stats", None)
    st.session_state.setdefault("last_snapshot", None)
    st.session_state.setdefault("verified_ground_truth", None)
    st.session_state.setdefault("ground_truth_verified", False)


def _format_metric(value: float | None, suffix: str = "") -> str:
    """Display a numeric metric or a clear unavailable marker."""
    if value is None or pd.isna(value):
        return "Unavailable"
    return f"{value:,.2f}{suffix}"


def _metric_card(label: str, result: MetricResult) -> None:
    """Render one evaluation result with its availability reason."""
    if result.available:
        suffix = f" {result.unit}" if result.unit else ""
        st.metric(label, _format_metric(result.value, suffix))
    else:
        st.metric(label, "Unavailable")
        if result.reason:
            st.caption(result.reason)


def _overview(
    records: list[dict[str, Any]],
    frame: pd.DataFrame,
    capacities: dict[str, int],
    window: tuple[pd.Timestamp, pd.Timestamp] | None,
) -> tuple[CongestionAnalyzer, dict[str, Any]]:
    """Render headline metrics and return shared analyzer/occupancy objects."""
    analyzer = CongestionAnalyzer(
        frame,
        berth_capacities=capacities,
        reporting_window=window,
    )
    delays = analyzer.calculate_arrival_delay().dropna()
    average_delay = float(delays.mean()) if not delays.empty else None
    average_turnaround = analyzer.calculate_average_turnaround_time()
    occupancy = analyzer.calculate_berth_occupancy()
    score = analyzer.calculate_congestion()
    ports = frame["port"].nunique() if "port" in frame else 0

    columns = st.columns(6)
    columns[0].metric("Total vessels", f"{len(records):,}")
    columns[1].metric("Ports", f"{ports:,}")
    columns[2].metric("Average arrival delay", _format_metric(average_delay, " h"))
    columns[3].metric("Average turnaround", _format_metric(average_turnaround, " h"))
    columns[4].metric(
        "Berth occupancy ratio",
        _format_metric(occupancy["overall"], "%"),
    )
    columns[5].metric("Congestion severity", _format_metric(score, "/100"))
    if occupancy["overall"] is None:
        st.caption(f"Berth occupancy unavailable: {occupancy['reason']}")
    if score is None:
        st.caption(
            "Congestion score unavailable: "
            "{}".format(
                analyzer.congestion_assessment.get(
                    "reason", "required data is missing"
                )
            )
        )
    else:
        st.caption(
            f"Severity classification: {analyzer.congestion_assessment['severity']}"
        )
    return analyzer, occupancy


def _vessel_information(frame: pd.DataFrame) -> None:
    """Render searchable vessel details with simple port/terminal filters."""
    st.subheader("Vessel information")
    search = st.text_input("Search vessel, IMO or MMSI", key="vessel_search")
    ports = (
        sorted(frame["port"].dropna().astype(str).unique())
        if "port" in frame else []
    )
    terminals = (
        sorted(frame["terminal_name"].dropna().astype(str).unique())
        if "terminal_name" in frame else []
    )
    filters = st.columns(2)
    selected_ports = filters[0].multiselect("Ports", ports, default=ports)
    selected_terminals = filters[1].multiselect(
        "Terminals", terminals, default=terminals
    )
    visible = frame.copy()
    if "port" in visible and ports:
        visible = visible[visible["port"].astype(str).isin(selected_ports)]
    if "terminal_name" in visible and terminals:
        visible = visible[
            visible["terminal_name"].astype(str).isin(selected_terminals)
        ]
    if search.strip():
        searchable = [
            column for column in ("vessel_name", "imo", "mmsi")
            if column in visible
        ]
        if searchable:
            mask = visible[searchable].fillna("").astype(str).apply(
                lambda column: column.str.contains(search, case=False, regex=False)
            ).any(axis=1)
            visible = visible[mask]
    display_fields = {
        "vessel_name": "Vessel name",
        "imo": "IMO",
        "mmsi": "MMSI",
        "port": "Port",
        "terminal_name": "Terminal",
        "berth": "Berth",
        "draft": "Draft (m)",
        "scheduled_arrival": "ETA",
        "scheduled_departure": "ETD",
        "arrival_delay_hours": "Arrival delay (h)",
    }
    fields = [column for column in display_fields if column in visible]
    st.dataframe(
        visible[fields].rename(columns=display_fields),
        width="stretch",
        hide_index=True,
    )
    st.caption(f"Showing {len(visible):,} of {len(frame):,} vessel records.")


def _port_congestion(
    frame: pd.DataFrame,
    capacities: dict[str, int],
    window: tuple[pd.Timestamp, pd.Timestamp] | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Render port-level delay, traffic, BOR and severity table."""
    analyzer = CongestionAnalyzer(
        frame,
        berth_capacities=capacities,
        reporting_window=window,
    )
    delay = analyzer.calculate_arrival_delay()
    occupancy = analyzer.calculate_berth_occupancy()
    rows: list[dict[str, Any]] = []
    if "port" not in frame:
        return pd.DataFrame(), occupancy
    for port, group in frame.assign(_delay=delay).groupby("port", dropna=False):
        port_name = str(port)
        average_delay = group["_delay"].mean()
        port_bor = occupancy["by_port"].get(port_name, {}).get("ratio_percent")
        port_analyzer = CongestionAnalyzer(
            group.drop(columns=["_delay"], errors="ignore"),
            berth_capacities={port_name: capacities[port_name]}
            if port_name in capacities else {},
            reporting_window=window,
        )
        score = port_analyzer.calculate_congestion()
        rows.append({
            "port": port_name,
            "average_arrival_delay_hours": average_delay,
            "vessel_traffic": len(group),
            "berth_occupancy_ratio_percent": port_bor,
            "severity_score": score,
            "severity": CongestionAnalyzer.severity_label(score),
        })
    summary = pd.DataFrame(rows).sort_values("port").reset_index(drop=True)
    st.subheader("Port congestion analysis")
    st.dataframe(summary, width="stretch", hide_index=True)
    if occupancy["overall"] is None:
        st.caption(f"Berth utilization unavailable: {occupancy['reason']}")
    return summary, occupancy


def _prediction_dashboard(records: list[dict[str, Any]]) -> None:
    """Show observed waits, as-of wait estimates, and chronological evaluation."""
    st.subheader("Prediction dashboard")
    predictor = CongestionPredictor(records)
    descriptive = predictor.historical_average_arrival_delay_baseline()
    st.info(
        "Historical average arrival delay is a descriptive baseline, not a "
        "future forecast."
    )
    if descriptive["by_port"]:
        baseline_frame = pd.DataFrame(
            [
                {"port": port, "historical average delay (h)": value}
                for port, value in descriptive["by_port"].items()
            ]
        )
        st.dataframe(baseline_frame, width="stretch", hide_index=True)
    else:
        st.caption(f"Arrival-delay baseline unavailable: {descriptive['reason']}")

    frame = predictor._wait_frame.copy()
    observed = frame.dropna(subset=["wait_hours"])
    if observed.empty:
        st.warning(
            "No historical waiting-time labels or berth-start intervals are in "
            "the current data. Load synthetic data or add verified wait fields "
            "to enable wait-time estimates."
        )
    else:
        st.markdown("**Historical waiting-time observations**")
        st.dataframe(
            observed[["port", "event_time", "wait_hours", "available_at"]],
            width="stretch",
            hide_index=True,
        )
        default_time = pd.Timestamp.now(tz="UTC").ceil("h")
        prediction_time = st.date_input(
            "Prediction date (as-of)", value=default_time.date(), key="prediction_date"
        )
        as_of = pd.Timestamp(prediction_time, tz="UTC")
        lookback_days = st.slider("Historical lookback (days)", 1, 90, 30)
        prediction = predictor.predict_waiting_time(
            as_of, lookback=f"{lookback_days}D"
        )
        predictions = pd.DataFrame(list(prediction.values()))
        if not predictions.empty:
            st.markdown("**Rolling historical wait estimates (baseline, not ML)**")
            st.dataframe(predictions, width="stretch", hide_index=True)

    st.markdown("**Chronological model performance**")
    evaluation = predictor.evaluate_chronological()
    if evaluation["wait_rmse"] is None:
        st.caption(f"Wait-time RMSE unavailable: {evaluation['reason']}")
    else:
        st.metric("Walk-forward wait-time RMSE", f"{evaluation['wait_rmse']:.2f} h")
        chart = waiting_comparison_chart(evaluation["predictions"])
        if chart is not None:
            st.pyplot(chart, width="stretch")
        else:
            st.caption("No test rows had both a prior estimate and actual wait label.")


def _evaluation_dashboard(
    records: list[dict[str, Any]],
    capacities: dict[str, int],
    window: tuple[pd.Timestamp, pd.Timestamp] | None,
) -> None:
    """Show all six core metrics and their data availability reasons."""
    st.subheader("Evaluation metrics")
    st.caption("No metric is filled with a placeholder value when evidence is missing.")
    truth_upload = st.file_uploader(
        "Upload manually verified extraction labels (JSON)",
        type=["json"],
        key="truth_upload",
    )
    extracted_values = None
    verified_labels = None
    manually_verified = False
    if truth_upload is not None:
        try:
            truth_payload = json.load(truth_upload)
            if isinstance(truth_payload, dict):
                extracted_values = truth_payload.get("extracted")
                verified_labels = truth_payload.get("verified")
                manually_verified = bool(truth_payload.get("manually_verified", False))
            else:
                st.error("Ground-truth JSON must have extracted/verified objects.")
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            st.error(f"Could not read ground-truth JSON: {exc}")

    crawl_stats = st.session_state.crawl_stats
    crawl = crawl_success_rate(
        crawl_stats.get("successful_requests") if crawl_stats else None,
        crawl_stats.get("attempted_requests") if crawl_stats else None,
    )
    precision = regex_extraction_precision(
        extracted_values,
        verified_labels,
        ground_truth_verified=manually_verified,
    )
    walk_forward = CongestionPredictor(records).evaluate_chronological()
    if walk_forward["wait_rmse"] is None:
        wait_prediction = MetricResult.unavailable(
            walk_forward["reason"] or "Chronological wait labels are unavailable",
            "hours",
        )
    else:
        scored_predictions = walk_forward["predictions"].dropna(
            subset=["predicted_wait_hours", "actual_wait_hours"]
        )
        wait_prediction = wait_time_rmse(
            scored_predictions["predicted_wait_hours"].tolist(),
            scored_predictions["actual_wait_hours"].tolist(),
        )
    turnaround = average_turnaround_time(records)
    bor = berth_occupancy_ratio(records, window, capacities)
    speedup = vectorization_speedup()
    metrics = [
        ("Crawl Success Rate", crawl),
        ("Regex Extraction Precision", precision),
        ("Average Turnaround Time", turnaround),
        ("Berth Occupancy Ratio", bor),
        ("Wait-Time RMSE", wait_prediction),
        ("NumPy Vectorization Speedup", speedup),
    ]
    for offset in range(0, len(metrics), 3):
        columns = st.columns(3)
        for column, (label, metric) in zip(columns, metrics[offset:offset + 3]):
            with column:
                _metric_card(label, metric)
    if not manually_verified:
        st.caption(
            "Precision remains unavailable until verified labels are uploaded with "
            '"manually_verified": true.'
        )
    if crawl_stats is None:
        st.caption("Crawl Success Rate requires a scrape run in this session.")


def _visualizations(
    frame: pd.DataFrame,
    summary: pd.DataFrame,
    occupancy: dict[str, Any],
    prediction_result: dict[str, Any] | None = None,
) -> None:
    """Render the requested operational charts with missing-data guidance."""
    st.subheader("Visualizations")
    left, right = st.columns(2)
    with left:
        chart = arrival_delay_chart(frame)
        if chart is None:
            st.info("Arrival-delay chart needs scheduled and actual arrival values.")
        else:
            st.pyplot(chart, width="stretch")
    with right:
        chart = port_congestion_chart(summary)
        if chart is None:
            st.info("Port comparison needs port labels and arrival-delay values.")
        else:
            st.pyplot(chart, width="stretch")
    left, right = st.columns(2)
    with left:
        chart = berth_occupancy_chart(occupancy.get("by_port", {}))
        if chart is None:
            st.info(
                "Berth occupancy chart needs capacities, a reporting window, "
                "and actual berth intervals."
            )
        else:
            st.pyplot(chart, width="stretch")
    with right:
        chart = delay_time_series_chart(frame)
        if chart is None:
            st.info("Time-series chart needs timestamped arrival-delay observations.")
        else:
            st.pyplot(chart, width="stretch")
    if prediction_result is not None:
        chart = waiting_comparison_chart(
            prediction_result.get("predictions", pd.DataFrame())
        )
        if chart is not None:
            st.pyplot(chart, width="stretch")
        else:
            st.info(
                "Actual versus predicted wait chart needs chronological test labels."
            )


def _data_management(records: list[dict[str, Any]]) -> None:
    """Provide sample, synthetic, scraping, snapshot, and CSV actions."""
    st.subheader("Data management")
    st.write(f"Current source: **{st.session_state.data_source}**")
    actions = st.columns(2)
    if actions[0].button("Load included JSON dataset", width="stretch"):
        try:
            st.session_state.records = load_included_data()
            st.session_state.data_source = "Included JSON dataset"
            st.success(f"Loaded {len(st.session_state.records)} vessel records.")
            st.rerun()
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            st.error(f"Could not load included dataset: {exc}")
    synthetic_count = actions[1].number_input(
        "Synthetic vessel count", min_value=5, max_value=500, value=40, step=5
    )
    if st.button("Generate synthetic test data", width="content"):
        st.session_state.records = generate_synthetic_data(int(synthetic_count))
        st.session_state.data_source = "Synthetic demonstration data"
        st.success(f"Generated {len(st.session_state.records)} synthetic records.")
        st.rerun()

    with st.expander("Scrape a configured public schedule"):
        st.caption(
            "Enter a public static HTML schedule URL only after confirming site "
            "terms and robots.txt permit access. JavaScript-rendered pages and "
            "PDF schedules are not supported by these scrapers."
        )
        port = st.selectbox("Port", ["JNPT", "Chennai"], key="scrape_port")
        terminal_default, capacity_default = terminal_capacity_form_defaults(port)
        terminal = st.text_input("Terminal name", value=terminal_default)
        capacity = st.number_input(
            "Berth capacity", min_value=1, max_value=500,
            value=capacity_default, step=1,
        )
        endpoint = st.text_input(
            "Public schedule URL", placeholder="https://public-site.example/schedule"
        )
        if st.button("Fetch schedule", type="primary"):
            if not endpoint.strip():
                st.error("Enter a configured public schedule URL first.")
            else:
                with st.spinner(f"Fetching the {port} schedule…"):
                    try:
                        scraped, stats = scrape_configured_port(
                            port, terminal, endpoint.strip(), int(capacity)
                        )
                        st.session_state.records = scraped
                        st.session_state.data_source = f"Public schedule: {port}"
                        st.session_state.crawl_stats = stats
                        st.success(
                            f"Fetched {len(scraped)} vessel rows. "
                            f"Request success rate: "
                            f"{stats['crawl_success_rate'] * 100:.1f}%"
                        )
                        st.rerun()
                    except (ScrapingError, ValueError) as exc:
                        st.error(f"Schedule fetch failed: {exc}")
                    except Exception as exc:
                        st.error(f"Unexpected scrape error: {exc}")

    source_name = st.text_input(
        "Snapshot source label", value=st.session_state.data_source
    )
    if st.button("Save historical snapshot", disabled=not records):
        try:
            path, metadata = save_records(records, source_name.strip() or "dashboard")
            st.session_state.last_snapshot = metadata
            st.success(
                f"Saved snapshot {metadata.get('snapshot_id', path.stem)} "
                f"({metadata.get('processed_format', 'unknown format')})."
            )
        except StorageError as exc:
            st.error(f"Could not save snapshot: {exc}")

    manager = SnapshotFileManager()
    try:
        processed = manager.read_history_dataframe()
    except (StorageError, OSError) as exc:
        processed = pd.DataFrame()
        st.warning(f"Historical processed data could not be loaded: {exc}")
    download_frame = processed if not processed.empty else prepare_dataframe(records)
    st.download_button(
        "Download processed CSV",
        data=download_frame.to_csv(index=False).encode("utf-8"),
        file_name="maritime_congestion_processed.csv",
        mime="text/csv",
        disabled=download_frame.empty,
    )
    if not processed.empty:
        st.caption(f"Historical processed rows available: {len(processed):,}.")


def main() -> None:
    """Run the modular Streamlit dashboard."""
    _initialize_state()
    records: list[dict[str, Any]] = st.session_state.records
    if not records:
        st.error(st.session_state.get("load_error", "No vessel records are loaded."))
        if st.button("Retry loading project dataset"):
            st.session_state.pop("records", None)
            st.rerun()
        return

    frame = prepare_dataframe(records)
    ports = (
        sorted(frame["port"].dropna().astype(str).unique())
        if "port" in frame else []
    )
    default_capacities = configured_capacities(records)
    capacities = dict(default_capacities)
    st.sidebar.title("⚓ Maritime Predictor")
    st.sidebar.caption("Supply Chain & Port Congestion Analytics")
    st.sidebar.write(f"**Data source:** {st.session_state.data_source}")
    if st.session_state.get("last_snapshot"):
        st.sidebar.caption(
            "Latest snapshot: "
            f"{st.session_state.last_snapshot.get('snapshot_id', 'saved')}"
        )
    with st.sidebar.expander("Analysis configuration", expanded=False):
        for port in ports:
            capacities[port] = int(st.number_input(
                f"{port} berth capacity",
                min_value=1,
                max_value=1000,
                value=default_capacities.get(port, 1),
                key=f"capacity_{port}",
            ))
        inferred = inferred_reporting_window(records)
        if inferred is None:
            start_default = pd.Timestamp.now(tz="UTC").floor("D")
            end_default = start_default + pd.Timedelta(days=1)
        else:
            start_default, end_default = inferred
        start_date = st.date_input("Reporting window start", value=start_default.date())
        end_date = st.date_input("Reporting window end", value=end_default.date())
        if end_date <= start_date:
            st.error("Reporting-window end must be after start.")
            window = None
        else:
            window = (
                pd.Timestamp(start_date, tz="UTC"),
                pd.Timestamp(end_date, tz="UTC"),
            )
        st.caption("BOR uses the selected window and configured berth capacities.")

    st.title("Maritime Port Congestion Predictor")
    st.caption(
        "Operational visibility for vessel arrivals, turnaround, berth occupancy "
        "and historical waiting-time estimates."
    )
    tabs = st.tabs([
        "Overview",
        "Vessels",
        "Port congestion",
        "Predictions",
        "Evaluation",
        "Visualizations",
        "Data management",
    ])

    with tabs[0]:
        st.subheader("Dashboard overview")
        analyzer, occupancy = _overview(records, frame, capacities, window)
        if st.session_state.get("crawl_stats"):
            stats = st.session_state.crawl_stats
            st.caption(
                f"Latest crawl: {stats['successful_requests']} successful of "
                f"{stats['attempted_requests']} attempted HTTP requests."
            )
        st.markdown("#### Recent vessel calls")
        preview_columns = [
            name for name in (
                "vessel_name", "port", "scheduled_arrival", "arrival_delay_hours"
            ) if name in frame
        ]
        st.dataframe(
            frame[preview_columns].head(8),
            width="stretch",
            hide_index=True,
        )

    with tabs[1]:
        _vessel_information(frame)

    with tabs[2]:
        summary, occupancy = _port_congestion(frame, capacities, window)
        chart = port_congestion_chart(summary)
        if chart is not None:
            st.pyplot(chart, width="stretch")
        chart = berth_occupancy_chart(occupancy.get("by_port", {}))
        if chart is not None:
            st.pyplot(chart, width="stretch")
        else:
            st.info(
                "Berth utilization needs actual berth intervals, berth capacity, "
                "and an explicit reporting window."
            )

    with tabs[3]:
        _prediction_dashboard(records)

    with tabs[4]:
        _evaluation_dashboard(records, capacities, window)

    with tabs[5]:
        summary, occupancy = _port_congestion(frame, capacities, window)
        _visualizations(frame, summary, occupancy)
        walk_forward = CongestionPredictor(records).evaluate_chronological()
        chart = waiting_comparison_chart(walk_forward["predictions"])
        if chart is not None:
            st.pyplot(chart, width="stretch")
        else:
            st.info(
                "Actual versus predicted waiting-time plot requires chronological "
                "test records with observed wait labels."
            )

    with tabs[6]:
        _data_management(records)


if __name__ == "__main__":
    main()
