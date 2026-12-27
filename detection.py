"""Signal filtering and threshold-based meteotsunami alerting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

SAMPLE_MINUTES = 6
HIGH_PASS_PERIOD_MINUTES = 120
FILTER_ORDER = 4
WAVE_AMPLITUDE_WATCH_M = 0.10
WAVE_AMPLITUDE_WARNING_M = 0.20
PRESSURE_JUMP_WATCH_HPA = 1.0
PRESSURE_JUMP_WARNING_HPA = 2.0

ALERT_SEVERITY = {"Normal": 0, "Watch": 1, "Warning": 2}


def _high_pass_residual(water_level: pd.Series) -> pd.Series:
    values = water_level.astype(float).to_numpy()
    result = np.full(values.shape, np.nan, dtype=float)
    valid = np.isfinite(values)
    if valid.sum() < 3:
        return pd.Series(result, index=water_level.index, name="residual")

    # Do not filter across observation gaps; only interpolate short internal gaps.
    filled = pd.Series(values, index=water_level.index).interpolate(
        method="linear", limit=2, limit_area="inside"
    ).to_numpy()
    valid = np.isfinite(filled)
    cutoff = 2 * SAMPLE_MINUTES / HIGH_PASS_PERIOD_MINUTES
    sos = butter(FILTER_ORDER, cutoff, btype="highpass", output="sos")

    starts = np.flatnonzero(valid & np.r_[True, ~valid[:-1]])
    ends = np.flatnonzero(valid & np.r_[~valid[1:], True]) + 1
    for start, end in zip(starts, ends):
        segment = filled[start:end]
        if segment.size > 3 * (2 * FILTER_ORDER + 1):
            result[start:end] = sosfiltfilt(sos, segment)

    return pd.Series(result, index=water_level.index, name="residual")


def _pressure_jump_15m(pressure: pd.Series) -> pd.Series:
    """Return absolute pressure change over 15 minutes in hPa."""
    minute_index = pressure.resample("1min").mean().interpolate(
        method="time", limit=10, limit_area="inside"
    )
    jump = minute_index.diff(15).abs()
    return jump.reindex(pressure.index).interpolate(method="time", limit=15)


def alert_level(wave_amplitude_m: float, pressure_jump_hpa_15m: float) -> str:
    """Classify a wave/pressure observation using the configured thresholds."""
    wave = wave_amplitude_m if np.isfinite(wave_amplitude_m) else 0.0
    pressure = (
        pressure_jump_hpa_15m
        if np.isfinite(pressure_jump_hpa_15m)
        else 0.0
    )
    if (
        wave >= WAVE_AMPLITUDE_WARNING_M
        or (
            wave >= WAVE_AMPLITUDE_WATCH_M
            and pressure >= PRESSURE_JUMP_WARNING_HPA
        )
    ):
        return "Warning"
    if wave >= WAVE_AMPLITUDE_WATCH_M or pressure >= PRESSURE_JUMP_WATCH_HPA:
        return "Watch"
    return "Normal"


def analyze_station(data: pd.DataFrame) -> pd.DataFrame:
    """Add filtered wave, rolling amplitudes, pressure jumps, and alert levels."""
    required = {"water_level", "air_pressure"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required observation columns: {sorted(missing)}")
    if not isinstance(data.index, pd.DatetimeIndex):
        raise TypeError("Station observations must use a DatetimeIndex.")

    result = data.copy()
    result["residual"] = _high_pass_residual(result["water_level"])
    result["wave_amplitude"] = result["residual"].abs().rolling(
        "30min", min_periods=3
    ).max()
    result["pressure_jump_15m"] = _pressure_jump_15m(result["air_pressure"])
    result["alert_level"] = [
        alert_level(wave, pressure)
        for wave, pressure in zip(
            result["wave_amplitude"], result["pressure_jump_15m"]
        )
    ]
    return result


def strongest_alert(analysis: pd.DataFrame) -> str:
    """Return the highest alert level observed in the most recent 30 minutes."""
    if analysis.empty or "alert_level" not in analysis:
        return "Normal"
    recent = analysis.loc[analysis.index >= analysis.index[-1] - pd.Timedelta(minutes=30)]
    return max(recent["alert_level"], key=ALERT_SEVERITY.get)


def simulate_squall_line(
    index: pd.DatetimeIndex,
    station_id: str,
) -> pd.DataFrame:
    """Create reproducible tide, wave, and pressure observations for the demo."""
    if len(index) == 0:
        return pd.DataFrame(
            columns=["water_level", "air_pressure"], index=index, dtype=float
        )

    station_scale = {
        "9087044": 0.80,
        "9087031": 1.00,
        "9087023": 0.90,
        "9087068": 0.70,
        "9087057": 0.85,
    }.get(station_id)
    if station_scale is None:
        raise ValueError(f"Unknown Lake Michigan station: {station_id}")

    minutes = (index - index[-1]).total_seconds().to_numpy() / 60.0
    event_center = -12.0
    envelope = np.exp(-0.5 * ((minutes - event_center) / 22.0) ** 2)
    tide = 0.35 * np.sin(2.0 * np.pi * minutes / (12.42 * 60.0))
    wave = 0.32 * station_scale * envelope * np.sin(
        2.0 * np.pi * minutes / 24.0
    )
    pressure_step = 1.50 * (
        1.0 + np.tanh((minutes - (event_center - 4.0)) / 6.0)
    )
    pressure_background = 1013.0 + 0.3 * np.sin(
        2.0 * np.pi * minutes / (8.0 * 60.0)
    )
    return pd.DataFrame(
        {
            "water_level": tide + wave,
            "air_pressure": pressure_background + pressure_step,
        },
        index=index,
    )
