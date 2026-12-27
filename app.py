"""Streamlit dashboard for Lake Michigan meteotsunami monitoring."""

from __future__ import annotations

from datetime import timedelta

import folium
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from streamlit_autorefresh import st_autorefresh
from streamlit_folium import st_folium

from data_fetcher import (
    NOAADataError,
    STATIONS,
    StationObservations,
    fetch_station_data,
)
from detection import analyze_station, simulate_squall_line, strongest_alert

ALERT_COLORS = {
    "Normal": "#2ca25f",
    "Watch": "#f0ad4e",
    "Warning": "#d62728",
    "Unavailable": "#808080",
}


@st.cache_data(ttl=300, show_spinner=False)
def load_station(station_id: str, start: pd.Timestamp, end: pd.Timestamp):
    observations: StationObservations = fetch_station_data(
        station_id, start.to_pydatetime(), end.to_pydatetime()
    )
    return observations.data, observations.warnings


def _make_station_map(statuses: dict[str, str]) -> folium.Map:
    station_map = folium.Map(
        location=[43.3, -87.0], zoom_start=6, tiles="OpenStreetMap"
    )
    for station_id, station in STATIONS.items():
        status = statuses.get(station_id, "Unavailable")
        folium.CircleMarker(
            location=[station["latitude"], station["longitude"]],
            radius=9,
            color=ALERT_COLORS[status],
            fill=True,
            fill_color=ALERT_COLORS[status],
            fill_opacity=0.9,
            tooltip=f'{station["name"]} ({station_id}): {status}',
            popup=f'<b>{station["name"]}</b><br>Alert: {status}',
        ).add_to(station_map)
    return station_map


def _make_timeseries(analysis: pd.DataFrame, station_name: str) -> go.Figure:
    figure = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=(
            "Observed water level",
            "High-pass meteotsunami residual",
            "Barometric pressure",
        ),
    )
    figure.add_trace(
        go.Scatter(
            x=analysis.index,
            y=analysis["water_level"],
            name="Water level",
            line={"color": "#2878b5"},
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=analysis.index,
            y=analysis["residual"],
            name="Filtered residual",
            line={"color": "#d62728"},
        ),
        row=2,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=analysis.index,
            y=analysis["air_pressure"],
            name="Air pressure",
            line={"color": "#6a51a3"},
        ),
        row=3,
        col=1,
    )
    figure.update_yaxes(title_text="Water level (m)", row=1, col=1)
    figure.update_yaxes(title_text="Residual (m)", row=2, col=1)
    figure.update_yaxes(title_text="Pressure (hPa)", row=3, col=1)
    figure.update_xaxes(title_text="Time (UTC)", row=3, col=1)
    figure.update_layout(
        height=760,
        title=f"{station_name} — observations and meteotsunami signal",
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.04, "x": 1, "xanchor": "right"},
        margin={"l": 25, "r": 25, "t": 85, "b": 30},
    )
    return figure


def main() -> None:
    st.set_page_config(
        page_title="Lake Michigan Meteotsunami Monitor",
        page_icon="🌊",
        layout="wide",
    )
    st.title("Lake Michigan Meteotsunami Monitor")
    st.caption(
        "Experimental situational-awareness dashboard. Alerts are threshold-based "
        "and are not official warnings or forecasts."
    )
    st_autorefresh(interval=5 * 60 * 1000, key="noaa-observation-refresh")

    simulate = st.sidebar.toggle(
        "Simulate Meteotsunami Event",
        help="Replace live observations with synthetic squall-line data to test alerts.",
    )
    station_ids = list(STATIONS)
    station_names = {
        station_id: STATIONS[station_id]["name"] for station_id in station_ids
    }
    selected_id = st.sidebar.selectbox(
        "Selected station",
        station_ids,
        format_func=lambda station_id: (
            f'{station_names[station_id]} ({station_id})'
        ),
    )

    end = pd.Timestamp.now(tz="UTC").floor("6min")
    start = end - timedelta(hours=48)
    observations: dict[str, pd.DataFrame] = {}
    statuses = {station_id: "Unavailable" for station_id in station_ids}
    fetch_errors: dict[str, str] = {}
    fetch_warnings: dict[str, list[str]] = {}

    if simulate:
        for station_id in station_ids:
            observations[station_id] = simulate_squall_line(
                pd.date_range(start, end, freq="6min", tz="UTC"), station_id
            )
    else:
        with st.spinner("Fetching the latest NOAA CO-OPS observations..."):
            for station_id in station_ids:
                try:
                    frame, warnings = load_station(station_id, start, end)
                    observations[station_id] = frame
                    fetch_warnings[station_id] = warnings
                except NOAADataError as error:
                    fetch_errors[station_id] = str(error)

    analyses: dict[str, pd.DataFrame] = {}
    for station_id, frame in observations.items():
        analysis = analyze_station(frame)
        analyses[station_id] = analysis
        statuses[station_id] = strongest_alert(analysis)

    map_column, summary_column = st.columns([1.2, 1])
    with map_column:
        st.subheader("Station alerts")
        st_folium(
            _make_station_map(statuses),
            height=440,
            use_container_width=True,
            returned_objects=[],
            key="lake-michigan-station-map",
        )
    with summary_column:
        st.subheader("Current status")
        for station_id in station_ids:
            status = statuses[station_id]
            st.markdown(
                f'<span style="color:{ALERT_COLORS[status]}">'
                f"●</span> **{station_names[station_id]}** — {status}",
                unsafe_allow_html=True,
            )
        if simulate:
            st.info("Synthetic event active across the five demonstration gauges.")
        if fetch_errors:
            with st.expander("NOAA data errors", expanded=True):
                for station_id, message in fetch_errors.items():
                    st.error(f'{station_names[station_id]}: {message}')
        if fetch_warnings:
            with st.expander("Observation warnings"):
                for station_id, messages in fetch_warnings.items():
                    for message in messages:
                        st.warning(f'{station_names[station_id]}: {message}')

    selected_analysis = analyses.get(selected_id)
    if selected_analysis is None:
        st.warning(
            f"No water-level observations are available for "
            f"{station_names[selected_id]}; see NOAA data errors above."
        )
        return

    status = statuses[selected_id]
    latest = selected_analysis.iloc[-1]
    metric_wave, metric_pressure, metric_alert = st.columns(3)
    metric_wave.metric(
        "Peak filtered wave (30 min)",
        f'{selected_analysis["wave_amplitude"].max():.3f} m',
    )
    metric_pressure.metric(
        "Peak pressure jump (15 min)",
        f'{selected_analysis["pressure_jump_15m"].max():.2f} hPa',
    )
    metric_alert.metric("Station alert", status)
    st.caption(
        f"Latest pressure jump: {latest['pressure_jump_15m']:.2f} hPa/15 min. "
        f"Window: {start:%Y-%m-%d %H:%M}–{end:%Y-%m-%d %H:%M} UTC."
    )
    st.plotly_chart(
        _make_timeseries(selected_analysis, station_names[selected_id]),
        use_container_width=True,
    )

    with st.expander("Alert thresholds and method"):
        st.markdown(
            "- **Watch:** filtered wave amplitude ≥ 0.10 m or pressure jump "
            "≥ 1.0 hPa/15 min.\n"
            "- **Warning:** filtered wave amplitude ≥ 0.20 m, or wave amplitude "
            "≥ 0.10 m together with pressure jump ≥ 2.0 hPa/15 min.\n"
            "- Water-level residual uses a fourth-order Butterworth high-pass "
            "filter with a 2-hour cutoff; shorter-period energy is retained.\n"
            "- Pressure jump is the absolute pressure change over 15 minutes."
        )


if __name__ == "__main__":
    main()
