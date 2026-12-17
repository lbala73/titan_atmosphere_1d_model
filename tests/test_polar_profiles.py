"""
Tests for polar_profiles.py. Run with:  python -m unittest discover tests -v
Tests that need the CIRS files are skipped until `python polar_profiles.py --fetch` has run.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import polar_profiles as pp  # noqa: E402


class TestRegrid(unittest.TestCase):
    def setUp(self):
        self.prof = {
            "p_mbar": np.array([1e-3, 1e-2, 1e-1, 1.0]),
            "value": np.array([1e-9, 1e-8, 1e-7, 1e-6]),
            "lo": np.array([5e-10, 5e-9, 5e-8, 5e-7]),
            "hi": np.array([2e-9, 2e-8, 2e-7, 2e-6]),
            "flag": np.array([0, 1, 1, 2]),
        }

    def test_no_extrapolation(self):
        out = pp.regrid(self.prof, np.array([1e-4, 10.0]), log_values=True)
        self.assertTrue(np.isnan(out["value"]).all())
        self.assertTrue((out["flag"] == pp.FLAG_OUTSIDE).all())

    def test_log_interpolation(self):
        out = pp.regrid(self.prof, np.array([np.sqrt(1e-2 * 1e-1)]), log_values=True)
        np.testing.assert_allclose(out["value"], np.sqrt(1e-8 * 1e-7))

    def test_flags_are_conservative(self):
        p = np.array([3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0])
        out = pp.regrid(self.prof, p, log_values=True)
        self.assertEqual(out["flag"].tolist(), [0, 1, 1, 1, 3, 2])

    def test_mixed_detection_upper_limit_interval_has_no_values(self):
        out = pp.regrid(self.prof, np.array([3e-1]), log_values=True)
        for name in ("value", "lo", "hi"):
            self.assertTrue(np.isnan(out[name]).all(), name)

    def test_zero_elsewhere_does_not_disable_log_interpolation(self):
        self.prof["lo"][-1] = 0.0
        out = pp.regrid(self.prof, np.array([np.sqrt(1e-2 * 1e-1)]), log_values=True)
        np.testing.assert_allclose(out["lo"], np.sqrt(5e-9 * 5e-8))


@unittest.skipUnless(
    all((pp.DATA_DIR / f).exists() for f in pp._expected_files()),
    "CIRS data not downloaded",
)
class TestAgainstMathe2020(unittest.TestCase):
    # (earlier epoch, later epoch, pressure [mbar], temperature change [K])
    # Approximate values as stated in the text of Mathe et al. (2020), Section 4.1.5.
    PUBLISHED = [
        ("Ls01", "Ls05", 0.1, -5),
        ("Ls05", "Ls11", 0.2, -3),
        ("Ls11", "Ls25", 0.01, +7),
        ("Ls11", "Ls25", 1.0, -16),
        ("Ls25", "Ls66", 0.01, -26),
        ("Ls66", "Ls72", 0.04, +31),
        ("Ls72", "Ls76a", 0.2, -30),
        ("Ls72", "Ls76b", 0.2, -30),
    ]

    def test_published_temperature_changes(self):
        for a, b, p, expected in self.PUBLISHED:
            with self.subTest(epochs=f"{a}->{b}", p_mbar=p):
                grid = np.array([p])
                dT = (pp.measured(pp.load_epoch(b, grid)) - pp.measured(pp.load_epoch(a, grid))).item()
                self.assertAlmostEqual(dT, expected, delta=1.5)

    def test_error_bounds_bracket_values(self):
        for key in pp.EPOCHS:
            ds = pp.load_epoch(key)
            ok = ds.T_flag.values == pp.FLAG_MEASURED
            self.assertTrue((ds.T_lo.values[ok] <= ds.T.values[ok]).all(), key)
            self.assertTrue((ds.T_hi.values[ok] >= ds.T.values[ok]).all(), key)

    def test_abundance_bounds_bracket_values(self):
        for key in pp.EPOCHS:
            ds = pp.load_epoch(key)
            ok = ds.q_flag.values == pp.FLAG_MEASURED
            self.assertTrue((ds.q_lo.values[ok] <= ds.q.values[ok]).all(), key)
            self.assertTrue((ds.q_hi.values[ok] >= ds.q.values[ok]).all(), key)

    def test_abundance_bounds_are_log_interpolated(self):
        for key, epoch in pp.EPOCHS.items():
            ds = pp.load_epoch(key)
            for s in pp.SPECIES:
                raw = pp.read_profile_file(pp.DATA_DIR / f"{epoch.abundance_stem}_profq_{s}_MATHE2020.txt")
                sub = ds.sel(species=s)
                ok = sub.q_flag.values == pp.FLAG_MEASURED
                det = raw["flag"] == pp.FLAG_MEASURED
                if not ok.any():
                    continue
                for name in ("lo", "hi"):
                    y = raw[name][det]
                    if (y <= 0).any():
                        continue
                    ref = np.exp(np.interp(np.log(ds.pressure.values[ok]), np.log(raw["p_mbar"][det]), np.log(y)))
                    np.testing.assert_allclose(sub[f"q_{name}"].values[ok], ref, err_msg=f"{key} {s} {name}")

    def test_every_abundance_detection_has_an_altitude(self):
        for key in pp.EPOCHS:
            ds = pp.load_epoch(key)
            ok = ds.q_flag.values == pp.FLAG_MEASURED
            self.assertTrue(np.isfinite(ds.z_q.values[ok]).all(), key)

    def test_equinox_benzene_is_not_a_detection(self):
        ds = pp.initial_condition()
        self.assertEqual(int(pp.measured(ds, "C6H6").count()), 0)


if __name__ == "__main__":
    unittest.main()
