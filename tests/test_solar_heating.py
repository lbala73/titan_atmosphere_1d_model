"""Tests for solar_heating.py against cases with known answers."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import solar_heating as sh  # noqa: E402


class TestSlantPath(unittest.TestCase):
    def test_overhead_is_vertical_optical_depth(self):
        self.assertAlmostEqual(sh.slant_tau(200.0, 1.0, 0.1)[0], 0.1, places=4)

    def test_plane_parallel_limit(self):
        tau = sh.slant_tau(200.0, 0.5, 0.1, R_km=1e7)[0]
        self.assertAlmostEqual(tau, 0.2, delta=0.001)

    def test_horizontal_ray_matches_chapman(self):
        r = sh.R_KM + 200.0
        expected = 0.1 * np.sqrt(np.pi * r / (2 * sh.H_HAZE_KM))
        self.assertAlmostEqual(sh.slant_tau(200.0, 0.0, 0.1)[0] / expected, 1.0, delta=0.03)

    def test_body_blocks_the_sun(self):
        mu = -np.sin(np.arccos(sh.R_KM / (sh.R_KM + 300.0))) - 0.01
        self.assertTrue(np.isinf(sh.slant_tau(300.0, mu, 0.1)[0]))

    def test_sun_below_horizontal_still_reaches_altitude(self):
        self.assertTrue(np.isfinite(sh.slant_tau(300.0, -0.2, 0.1)[0]))


class TestSeason(unittest.TestCase):
    def test_declination(self):
        self.assertAlmostEqual(sh.declination_deg(0.0), 0.0)
        self.assertAlmostEqual(sh.declination_deg(90.0), sh.OBLIQUITY_DEG)
        self.assertAlmostEqual(sh.declination_deg(30.6), 13.2, delta=0.1)

    def test_no_haze_equinox_equator(self):
        # Sun is geometrically visible for half the day plus the dip of the horizon
        dip = np.arccos(sh.R_KM / (sh.R_KM + 300.0))
        got = sh.diurnal_mean_sunlight(300.0, 0.0, 0.0, tau_200=0.0, n_hours=2000)
        self.assertAlmostEqual(got, 0.5 + dip / np.pi, delta=0.002)

    def test_surface_polar_night_but_sunlit_aloft(self):
        self.assertEqual(sh.diurnal_mean_sunlight(0.0, -85.0, 30.6, 0.0), 0.0)
        self.assertGreater(sh.diurnal_mean_sunlight(300.0, -85.0, 30.6, 0.0), 0.99)

    def test_southern_sunlight_decreases_into_winter(self):
        values = [sh.diurnal_mean_sunlight(300.0, -81.5, ls, 0.1) for ls in (10, 30, 50, 70)]
        self.assertTrue((np.diff(values) < 0).all())


class TestOrbit(unittest.TestCase):
    def test_saturn_irradiance_range(self):
        self.assertAlmostEqual(float(sh.orbit_factor(279.0)) / float(sh.orbit_factor(99.0)),
                               ((1.0565) / (0.9435)) ** 2, places=9)

    def test_feb_2012_is_weaker_than_mar_2007(self):
        ratio = float(sh.orbit_factor(30.6) / sh.orbit_factor(327.0))
        self.assertAlmostEqual(ratio, 0.89, delta=0.01)


class TestExtrapolation(unittest.TestCase):
    def test_flat_default_and_power_law_option(self):
        p = np.array([0.03, 0.1, 5.0])
        flat, steep = sh.reference_heating(p), sh.reference_heating(p, extrapolate=True)
        self.assertAlmostEqual(flat[0], flat[1])
        np.testing.assert_allclose(steep[1:], flat[1:])
        self.assertGreater(steep[0], flat[0] * 1.5)


class TestAnchoring(unittest.TestCase):
    def test_reference_conditions_return_reference_heating(self):
        p = np.array([0.1, 5.0])
        orig = sh.DAYS_PER_DEG_LS
        sh.DAYS_PER_DEG_LS = 1e12            # hold the season fixed
        try:
            q = sh.heating_history(np.array([0.0, 1.0]), p, np.array([280.0, 120.0]),
                                   sh.LAT_REF_DEG, sh.LS_REF_DEG, 0.1)
        finally:
            sh.DAYS_PER_DEG_LS = orig
        np.testing.assert_allclose(q[0], sh.reference_heating(p), rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
