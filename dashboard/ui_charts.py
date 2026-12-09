"""Interactive presentation only; calculations remain in the existing services."""

import pandas as pd
import plotly.express as px

from analytics.congestion import CongestionAnalyzer
from evaluation.metrics import average_turnaround_time

from dashboard.presentation import meaningful_values, actual_event_times

TEAL = "#14B8A6"

# Port-authority coordinates, converted from degrees/minutes/seconds.
PORT_LOCATIONS = [
    {"Port": "JNPT", "State": "Maharashtra", "lat": 18 + 56/60 + 43/3600,
     "lon": 72 + 56/60 + 24/3600,
     "source": "https://www.jnport.gov.in/page/location/c3VwbldzMHkvRjQ1d0R5TWltVkpKQT09"},
    {"Port": "Paradip", "State": "Odisha", "lat": 20 + 15/60 + 58.63/3600,
     "lon": 86 + 40/60 + 27.34/3600,
     "source": "https://paradipport.gov.in/know-your-port/"},
    {"Port": "Chennai", "State": "Tamil Nadu", "lat": 13.1, "lon": 80.3,
     "source": "https://mail.chennaiport.gov.in/api/static/default/inner_content/mp2022.pdf#page=23"},
]


def style_chart(figure, height=360):
    figure.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font={"color": "#F1F5F9", "size": 13},
        margin={"l": 20, "r": 25, "t": 50, "b": 45},
        title_font_size=16, legend_title_text="", transition_duration=0,
    )
    figure.update_xaxes(automargin=True)
    figure.update_yaxes(automargin=True)
    return figure


def terminal_activity(frame):
    if "terminal_name" not in frame:
        return None
    counts = meaningful_values(frame["terminal_name"]).dropna().value_counts().sort_values()
    if counts.empty:
        return None
    data = counts.rename_axis("Terminal").rename("Observations").reset_index()
    figure = px.bar(data, x="Observations", y="Terminal", orientation="h",
                    title="Observations per terminal", color_discrete_sequence=[TEAL])
    figure.update_traces(texttemplate="%{x:,}", textposition="auto",
                         hovertemplate="%{y}<br>%{x:,} observations<extra></extra>")
    return style_chart(figure)


def _event_rows(frame, fields, *, terminal=False):
    """Select actual evidence on a copy; never join or fill incomplete records.

    Call charts receive the app's existing analytical calls. This projection
    only collapses repeat evidence, ignoring snapshot timestamps and URLs.
    Vessel names are always paired with a port and an actual event timestamp.
    """
    data = pd.DataFrame(index=frame.index)
    for field in ("port", "vessel_name"):
        values = frame.get(field, pd.Series(index=frame.index, dtype=object))
        data[field] = meaningful_values(values).str.casefold()
    for field in fields:
        data[field] = actual_event_times(frame, field)
    if terminal:
        data["terminal_name"] = meaningful_values(
            frame.get("terminal_name", pd.Series(index=frame.index, dtype=object)))
    return data.dropna().drop_duplicates().reset_index(drop=True)


def _eligible_calls(frame, end_field, *, terminal=False):
    data = _event_rows(frame, ["actual_arrival", end_field], terminal=terminal)
    data = data[data[end_field] >= data["actual_arrival"]]
    # Conflicting event pairs/terminal assignments are ambiguous. Exclude them
    # rather than introduce another matching algorithm or choose a snapshot.
    identity = ["port", "vessel_name", "actual_arrival"]
    return data.loc[~data.duplicated(identity, keep=False)].reset_index(drop=True)


def berth_start_activity(frame):
    events = _event_rows(frame, ["actual_berth_start"])
    if events.empty:
        return None
    counts = events["actual_berth_start"].dt.floor("D").value_counts().sort_index()
    data = counts.rename_axis("Date (UTC)").rename("Recorded starts").reset_index()
    figure = px.line(data, x="Date (UTC)", y="Recorded starts", markers=True,
                     title="Berth starts over time", color_discrete_sequence=[TEAL])
    figure.update_traces(hovertemplate="%{x|%d %b %Y} UTC<br>%{y:,} distinct recorded starts<extra></extra>")
    figure.update_yaxes(rangemode="tozero", dtick=1 if counts.max() < 10 else None)
    return style_chart(figure)


def waiting_distribution(analytical_frame):
    calls = _eligible_calls(analytical_frame, "actual_berth_start")
    if calls.empty:
        return None
    # Pass only actual timestamp pairs: explicit wait labels and estimates
    # cannot override the existing analyzer's arrival-to-berth calculation.
    waits = CongestionAnalyzer(calls).calculate_waiting_time().dropna()
    if waits.empty:
        return None
    data = waits.rename("Waiting time (hours)").to_frame()
    figure = px.histogram(data, x="Waiting time (hours)", nbins=20,
                          title="Waiting-time distribution", color_discrete_sequence=[TEAL])
    figure.update_traces(hovertemplate="Waiting time: %{x} hours<br>%{y:,} vessel calls<extra></extra>")
    figure.update_yaxes(title="Eligible vessel calls", rangemode="tozero")
    figure.update_layout(bargap=0.06, meta={"eligible_calls": len(waits)})
    return style_chart(figure)


def terminal_turnaround(analytical_frame):
    calls = _eligible_calls(analytical_frame, "actual_departure", terminal=True)
    rows = []
    for (port, terminal), group in calls.groupby(["port", "terminal_name"]):
        result = average_turnaround_time(group)
        if result.available:
            rows.append({"Terminal": f"{terminal} ({port.upper()})",
                         "ATT (hours)": result.value,
                         "Complete calls": result.details["valid_turnaround_records"]})
    if not rows:
        return None
    data = pd.DataFrame(rows).sort_values("ATT (hours)")
    figure = px.bar(data, x="ATT (hours)", y="Terminal", orientation="h",
                    title="Average turnaround by terminal", color_discrete_sequence=[TEAL],
                    custom_data=["Complete calls"])
    figure.update_traces(texttemplate="%{x:.2f} h · n=%{customdata[0]}", textposition="auto",
                         hovertemplate="%{y}<br>ATT: %{x:.2f} hours<br>%{customdata[0]:,} complete calls<extra></extra>")
    return style_chart(figure)


def port_map(sources):
    enabled = {source.port: source.enabled for source in sources.values()}
    data = pd.DataFrame(PORT_LOCATIONS)
    data["Collection"] = data["Port"].map(lambda port: "Enabled" if enabled.get(port) else "Disabled / unavailable")
    figure = px.scatter_geo(
        data, lat="lat", lon="lon", text="Port", hover_name="Port",
        hover_data={"State": True, "Collection": True, "lat": ":.4f", "lon": ":.4f"},
        color="Collection", symbol="Collection",
        color_discrete_map={"Enabled": TEAL, "Disabled / unavailable": "#94A3B8"},
        symbol_map={"Enabled": "circle", "Disabled / unavailable": "x"},
    )
    figure.update_traces(marker_size=13, textposition="top center")
    figure.update_geos(lataxis_range=[7, 25], lonaxis_range=[67, 93],
                      showland=True, landcolor="#25364C", oceancolor="#0B1220",
                      showocean=True, showcountries=True, countrycolor="#64748B",
                      coastlinecolor="#64748B", bgcolor="rgba(0,0,0,0)")
    figure.update_layout(legend={"orientation": "h", "y": -0.05})
    return style_chart(figure, 400)
