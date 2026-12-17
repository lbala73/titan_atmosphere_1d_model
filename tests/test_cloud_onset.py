"""Tests for cloud_onset.py. No downloaded data needed."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cloud_onset as co  # noqa: E402


class TestVaporPressure(unittest.TestCase):
    def test_reproduces_hudson_table_4(self):
        # "Cox Equation" column of Hudson & Gerakines (2023), Table 4, in 1e-6 Torr
        published = {125: 0.33, 130: 1.33, 135: 4.93, 139: 13.30}
        for T, expected in published.items():
            got = co.vapor_pressure_mbar(T) / co.TORR_TO_MBAR / 1e-6
            self.assertAlmostEqual(got, expected, delta=0.015 * expected + 0.006)

    def test_close_to_hudson_measurements(self):
        measured = {125: 0.32, 130: 1.40, 135: 5.01, 139: 12.21}
        for T, expected in measured.items():
            got = co.vapor_pressure_mbar(T) / co.TORR_TO_MBAR / 1e-6
            self.assertLess(abs(got / expected - 1), 0.12)

    def test_increases_with_temperature(self):
        for curve in co.CURVES:
            self.assertTrue((np.diff(co.vapor_pressure_mbar(np.arange(90, 200), curve)) > 0).all())


class TestSaturationTemperature(unittest.TestCase):
    def test_round_trip(self):
        for curve in co.CURVES:
            T = co.saturation_temperature(0.1, 1e-5, curve)
            self.assertAlmostEqual(float(co.vapor_pressure_mbar(T, curve)) / 1e-6, 1.0, places=6)

    def test_enrichment_raises_it(self):
        self.assertGreater(co.saturation_temperature(0.1, 1e-5), co.saturation_temperature(0.1, 1e-7))

    def test_missing_abundance_gives_nan(self):
        self.assertTrue(np.isnan(co.saturation_temperature(0.1, np.nan)))


class TestFirstOnset(unittest.TestCase):
    def setUp(self):
        self.p = np.array([0.1, 0.1])
        self.q = np.array([1e-6, 1e-6])
        self.Ts = float(co.saturation_temperature(0.1, 1e-6))
        self.t = np.arange(11.0)

    def test_interpolated_crossing(self):
        cooling = self.Ts + 4.5 - self.t
        T = np.column_stack([cooling, np.full(11, self.Ts + 20)])
        onset = co.first_onset(self.t, T, self.p, self.q)
        self.assertAlmostEqual(onset[0], 4.5, places=6)
        self.assertTrue(np.isnan(onset[1]))

    def test_saturated_at_start(self):
        T = np.full((11, 2), self.Ts - 1)
        np.testing.assert_allclose(co.first_onset(self.t, T, self.p, self.q), 0.0)

    def test_enrichment_alone_can_trigger_onset(self):
        T = np.full((11, 2), self.Ts + 3)
        q = np.outer(np.geomspace(1, 1e3, 11), self.q)
        onset = co.first_onset(self.t, T, self.p, q)
        self.assertTrue(((onset > 0) & (onset < 10)).all())


if __name__ == "__main__":
    unittest.main()
