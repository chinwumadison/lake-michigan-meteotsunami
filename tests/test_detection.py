import unittest

import numpy as np
import pandas as pd

from detection import analyze_station, alert_level, simulate_squall_line


class DetectionTests(unittest.TestCase):
    def test_alert_thresholds_escalate_with_wave_and_pressure(self):
        self.assertEqual(alert_level(0.02, 0.2), "Normal")
        self.assertEqual(alert_level(0.03, 1.0), "Watch")
        self.assertEqual(alert_level(0.10, 2.0), "Warning")
        self.assertEqual(alert_level(0.20, 0.0), "Warning")

    def test_analysis_filters_tide_and_detects_simulated_squall(self):
        index = pd.date_range("2026-01-01", periods=481, freq="6min", tz="UTC")
        synthetic = simulate_squall_line(index, "9087031")

        result = analyze_station(synthetic)

        self.assertGreater(result["residual"].notna().sum(), 400)
        self.assertGreaterEqual(result["wave_amplitude"].max(), 0.20)
        self.assertGreaterEqual(result["pressure_jump_15m"].max(), 2.0)
        self.assertIn("Warning", result["alert_level"].values)

    def test_high_pass_reduces_slow_tidal_variation(self):
        index = pd.date_range("2026-01-01", periods=481, freq="6min", tz="UTC")
        minutes = np.arange(len(index)) * 6
        water_level = 0.4 * np.sin(2 * np.pi * minutes / (12.42 * 60))
        data = pd.DataFrame(
            {"water_level": water_level, "air_pressure": 1013.0}, index=index
        )

        result = analyze_station(data)

        self.assertLess(
            result["residual"].dropna().std(),
            data["water_level"].std() * 0.1,
        )


if __name__ == "__main__":
    unittest.main()
