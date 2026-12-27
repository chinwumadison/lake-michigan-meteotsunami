"""NOAA CO-OPS observations for Lake Michigan meteotsunami monitoring."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import pandas as pd
import requests

API_URL = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
SAMPLE_INTERVAL = "6min"

STATIONS = {
    "9087044": {
        "name": "Calumet Harbor",
        "latitude": 41.729,
        "longitude": -87.538,
    },
    "9087031": {
        "name": "Holland",
        "latitude": 42.773,
        "longitude": -86.118,
    },
    "9087023": {
        "name": "Ludington",
        "latitude": 43.947,
        "longitude": -86.442,
    },
    "9087068": {
        "name": "Kewaunee",
        "latitude": 44.464,
        "longitude": -87.501,
    },
    "9087057": {
        "name": "Milwaukee",
        "latitude": 43.006,
        "longitude": -87.887,
    },
}


class NOAADataError(RuntimeError):
    """Raised when a required NOAA observation request fails."""


@dataclass
class StationObservations:
    data: pd.DataFrame
    warnings: list[str]


def _fetch_product(
    station_id: str,
    product: str,
    start: datetime,
    end: datetime,
) -> pd.Series:
    params = {
        "begin_date": start.strftime("%Y%m%d %H:%M"),
        "end_date": end.strftime("%Y%m%d %H:%M"),
        "station": station_id,
        "product": product,
        "datum": "IGLD",
        "time_zone": "gmt",
        "units": "metric",
        "format": "json",
        "application": "lake_michigan_meteotsunami_dashboard",
    }
    if product == "water_level":
        params["interval"] = "6"

    try:
        response = requests.get(API_URL, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as error:
        raise NOAADataError(
            f"NOAA {product} request failed for station {station_id}: {error}"
        ) from error

    if "error" in payload:
        message = payload["error"].get("message", str(payload["error"]))
        raise NOAADataError(
            f"NOAA {product} data unavailable for station {station_id}: {message}"
        )

    records = payload.get("data", [])
    if not records:
        raise NOAADataError(
            f"NOAA returned no {product} observations for station {station_id}."
        )

    observations = pd.DataFrame(records)
    if "t" not in observations or "v" not in observations:
        raise NOAADataError(
            f"NOAA {product} response for station {station_id} "
            "did not include timestamp and value fields."
        )
    index = pd.to_datetime(observations["t"], utc=True, errors="coerce")
    values = pd.to_numeric(observations["v"], errors="coerce")
    series = pd.Series(values.to_numpy(), index=index).dropna()
    series = series[~series.index.isna()]
    return series[~series.index.duplicated(keep="last")].sort_index()


def fetch_station_data(
    station_id: str,
    start: datetime,
    end: datetime,
) -> StationObservations:
    """Fetch water level and air pressure, aligned to a six-minute UTC grid."""
    if station_id not in STATIONS:
        raise ValueError(f"Unknown Lake Michigan station: {station_id}")

    water_level = _fetch_product(station_id, "water_level", start, end)
    warnings: list[str] = []
    try:
        pressure = _fetch_product(station_id, "air_pressure", start, end)
    except NOAADataError as error:
        pressure = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
        warnings.append(str(error))

    start_utc = pd.Timestamp(start)
    end_utc = pd.Timestamp(end)
    if start_utc.tzinfo is None:
        start_utc = start_utc.tz_localize("UTC")
    else:
        start_utc = start_utc.tz_convert("UTC")
    if end_utc.tzinfo is None:
        end_utc = end_utc.tz_localize("UTC")
    else:
        end_utc = end_utc.tz_convert("UTC")

    grid = pd.date_range(
        start=start_utc.floor(SAMPLE_INTERVAL),
        end=end_utc.floor(SAMPLE_INTERVAL),
        freq=SAMPLE_INTERVAL,
        tz="UTC",
    )
    data = pd.DataFrame(index=grid)
    data.index.name = "time"
    data["water_level"] = water_level.reindex(grid).interpolate(
        method="time", limit=2, limit_area="inside"
    )
    data["air_pressure"] = pressure.reindex(grid).interpolate(
        method="time", limit=2, limit_area="inside"
    )
    return StationObservations(data=data, warnings=warnings)
