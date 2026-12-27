import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd
import requests

from data_fetcher import fetch_station_data


class MockResponse:
    def __init__(self, payload=None, error=None):
        self.payload = payload
        self.error = error

    def raise_for_status(self):
        if self.error:
            raise self.error

    def json(self):
        return self.payload


class DataFetcherTests(unittest.TestCase):
    def test_uses_igld_and_keeps_water_levels_when_pressure_returns_400(self):
        timestamps = [
            "2026-01-01 00:00",
            "2026-01-01 00:06",
            "2026-01-01 00:12",
        ]
        water_response = MockResponse(
            {"data": [{"t": timestamp, "v": str(i / 10)} for i, timestamp in enumerate(timestamps)]}
        )
        pressure_response = MockResponse(
            error=requests.HTTPError("400 Client Error: Bad Request")
        )
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        end = datetime(2026, 1, 1, 0, 12, tzinfo=timezone.utc)

        with patch(
            "data_fetcher.requests.get",
            side_effect=[water_response, pressure_response],
        ) as get:
            observations = fetch_station_data("9087044", start, end)

        self.assertEqual(observations.data["water_level"].tolist(), [0.0, 0.1, 0.2])
        self.assertTrue(observations.data["air_pressure"].isna().all())
        self.assertTrue(any("air_pressure" in warning for warning in observations.warnings))
        self.assertEqual(
            [call.kwargs["params"]["datum"] for call in get.call_args_list],
            ["IGLD", "IGLD"],
        )
        self.assertEqual(
            get.call_args_list[1].kwargs["params"]["product"],
            "air_pressure",
        )
        self.assertIsInstance(observations.data.index, pd.DatetimeIndex)


if __name__ == "__main__":
    unittest.main()
