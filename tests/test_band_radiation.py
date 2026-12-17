"""
Numerical tests for band_radiation.py. These use synthetic opacities with known
answers and need no downloaded data. The comparison against Bezard et al. (2018)
is a separate script: validate_band_radiation.py
"""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import band_radiation as br  # noqa: E402


def grey_column(total_tau=2.0, n_layers=30, T_bottom=160.0):
    p = np.geomspace(1e-3, 100.0, n_layers + 1)
    z = -45.0 * np.log(p / 1466.0)
    atm = br.Atmosphere(p, z, vmr={})
    nu = np.arange(20.0, 1510.0, 20.0)
    dtau = np.repeat((total_tau * np.diff(p) / (p[-1] - p[0]))[:, None], 4, axis=1)
    M, mb = br.net_flux_matrix(br._transmission_matrix(dtau, 20.0, n_angles=4))
    return br.Column(atm, np.full(n_layers, 160.0), T_bottom, nu,
                     np.tile(M, (len(nu), 1, 1)), np.tile(mb, (len(nu), 1)))


class TestTransmission(unittest.TestCase):
    def test_matches_exponential_integral(self):
        for tau in (0.01, 0.1, 0.5, 1.0, 2.0):
            Tm = br._transmission_matrix(np.full((5, 3), tau / 5), 1.0, n_angles=4)
            self.assertAlmostEqual(Tm[0, -1], 2 * expn(3, tau), delta=0.004)

    def test_symmetric(self):
        rng = np.random.default_rng(0)
        Tm = br._transmission_matrix(rng.random((8, 50)), 20.0, n_angles=4)
        np.testing.assert_allclose(Tm, Tm.T)

    def test_spectral_average_is_of_transmission_not_tau(self):
        dtau = np.array([[0.0, 100.0]])
        Tm = br._transmission_matrix(dtau, 1.0, n_angles=4)
        self.assertAlmostEqual(Tm[0, 1], 0.5, places=6)


class TestFluxes(unittest.TestCase):
    def test_transparent_atmosphere_passes_surface_flux(self):
        col = grey_column(total_tau=0.0)
        T = np.full(30, 120.0)
        expected = 20.0 * br.planck_flux(col.nu, 160.0).sum()
        np.testing.assert_allclose(col.net_flux(T), expected)
        np.testing.assert_allclose(col.heating_rate(T), 0.0, atol=1e-18)

    def test_opaque_isothermal_interior_has_no_net_flux(self):
        col = grey_column(total_tau=5e4)
        flux = col.net_flux(np.full(30, 160.0))
        self.assertLess(np.abs(flux[-5:]).max(), 1e-6 * flux[0])

    def test_isothermal_column_cools_everywhere(self):
        col = grey_column()
        self.assertTrue((col.heating_rate(np.full(30, 160.0)) < 0).all())

    def test_energy_conservation(self):
        col = grey_column()
        T = 150 + 25 * np.sin(np.linspace(0, 4, 30))
        flux = col.net_flux(T)
        column_heating = np.sum(col.heating_rate(T) * br.CP * col.atm.mass_per_area)
        self.assertAlmostEqual(column_heating, flux[-1] - flux[0], places=10)

    def test_jacobian_matches_finite_difference(self):
        col = grey_column()
        T = np.linspace(180, 130, 30)
        J = col.jacobian(T)
        for j in (0, 14, 29):
            d = np.zeros(30)
            d[j] = 1e-3
            fd = (col.heating_rate(T + d) - col.heating_rate(T - d)) / 2e-3
            np.testing.assert_allclose(J[:, j], fd, rtol=1e-5, atol=np.abs(fd).max() * 1e-7)

    def test_relaxation_times_positive(self):
        col = grey_column()
        self.assertTrue((col.relaxation_time(np.full(30, 160.0)) > 0).all())


class TestTimeStepping(unittest.TestCase):
    def setUp(self):
        self.col = grey_column(T_bottom=120.0)
        self.T0 = np.full(30, 175.0)
        self.t_end = 0.5 * np.min(self.col.relaxation_time(self.T0)) + 3e6

    def test_matches_scipy(self):
        ref = solve_ivp(lambda t, T: self.col.heating_rate(T), (0, self.t_end), self.T0,
                        method="Radau", rtol=1e-9, atol=1e-8,
                        jac=lambda t, T: self.col.jacobian(T)).y[:, -1]
        _, out = self.col.integrate(self.T0, self.t_end, dt=self.t_end / 800)
        change = np.abs(ref - self.T0).max()
        self.assertLess(np.abs(out[-1] - ref).max(), 0.01 * change)

    def test_first_order_convergence(self):
        ref = solve_ivp(lambda t, T: self.col.heating_rate(T), (0, self.t_end), self.T0,
                        method="Radau", rtol=1e-10, atol=1e-9).y[:, -1]
        errs = [np.abs(self.col.integrate(self.T0, self.t_end, self.t_end / n)[1][-1] - ref).max()
                for n in (100, 200)]
        self.assertAlmostEqual(errs[0] / errs[1], 2.0, delta=0.4)

    def test_extra_heating_holds_equilibrium(self):
        balance = -self.col.heating_rate(self.T0)
        _, out = self.col.integrate(self.T0, self.t_end, self.t_end / 20,
                                    extra_heating=lambda t: balance)
        np.testing.assert_allclose(out[-1], self.T0, atol=1e-8)


class TestRebuild(unittest.TestCase):
    def setUp(self):
        self.built_at = []

        def builder(atm, T, T_bottom):
            # Opacity that depends on temperature, so a stale matrix is detectable
            self.built_at.append(T.copy())
            col = grey_column(total_tau=2.0 * T.mean() / 175.0, T_bottom=T_bottom)
            col.T_reference = T.copy()
            return col

        self.builder = builder
        self.atm = grey_column().atm
        self.T0 = np.full(30, 175.0)

    def run_with(self, drift, **kw):
        return br.integrate_with_rebuild(self.atm, self.T0, 3e7, 2e5, max_drift_K=drift,
                                         T_bottom=120.0, builder=self.builder, **kw)

    def test_large_threshold_matches_frozen_integration(self):
        _, out, rebuilds = self.run_with(1e3)
        _, ref = grey_column(T_bottom=120.0).integrate(self.T0, 3e7, 2e5)
        self.assertEqual(rebuilds, [])
        np.testing.assert_allclose(out, ref)

    def test_rebuilds_after_drift(self):
        _, out, rebuilds = self.run_with(5.0)
        self.assertGreater(len(rebuilds), 0)
        self.assertEqual(len(self.built_at), len(rebuilds) + 1)
        for before, after in zip(self.built_at, self.built_at[1:]):
            self.assertGreater(np.abs(after - before).max(), 5.0)

    def test_extra_heating_receives_absolute_time(self):
        seen = []
        def heat(t):
            seen.append(t)
            return np.zeros(30)
        times, _, _ = self.run_with(1e3, extra_heating=heat)
        np.testing.assert_allclose(seen, times[1:])


class TestHydrostaticAltitude(unittest.TestCase):
    def setUp(self):
        self.p = np.geomspace(1e-3, 10.0, 41)

    def z(self, T):
        return br.hydrostatic_altitude(self.p, np.full(40, T), anchor_p_mbar=10.0, anchor_z_km=100.0)

    def test_anchor_is_fixed(self):
        self.assertAlmostEqual(self.z(170.0)[-1], 100.0, places=8)
        self.assertAlmostEqual(self.z(115.0)[-1], 100.0, places=8)

    def test_matches_analytic_isothermal(self):
        R = br.R_TITAN_KM
        H0 = 8.314462618 * 150.0 / (br.MU_AIR * br.G0) / 1e3
        h = R * 100.0 / (R + 100.0) + H0 * np.log(10.0 / self.p)
        np.testing.assert_allclose(self.z(150.0), R * h / (R - h))

    def test_cooling_lowers_pressure_surfaces(self):
        self.assertTrue((self.z(115.0)[:-1] < self.z(170.0)[:-1]).all())


if __name__ == "__main__":
    unittest.main()
