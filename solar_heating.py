"""
Seasonal solar heating of Titan's stratosphere, including the polar twilight
===========================================================================
At 300 km the Sun can be visible while the surface below is in polar night, with
sunlight arriving along long slant paths through the haze. This module computes
the diurnal-mean attenuated sunlight at a given altitude, latitude and season in
spherical geometry, for a haze whose absorption falls off exponentially.

It supplies the *relative* variation of heating. The absolute scale is anchored
to the heating rates of Bezard et al. (2018) at 20S in March 2007:

    Q(p, t) = Q_ref(p) * I(z, lat, Ls(t)) / I(z, 20S, Ls = 327)

The solar constant follows Saturn's elliptical orbit (1/r^2).

Approximations: one effective wavelength band (bracket it with tau_200); no
scattering, refraction, or separate CH4 absorption; fixed haze profile. Above 0.1 mbar,
the highest anchor, Q_ref is held constant (default) or continued with the power law
between the two anchors (extrapolate=True); the truth is not known to us.
"""

from __future__ import annotations

import numpy as np


R_KM = 2574.7
OBLIQUITY_DEG = 26.73
DAYS_PER_DEG_LS = 29.46 * 365.25 / 360.0
H_HAZE_KM = 65.0
TAU_200_BRACKET = (0.03, 0.1, 0.3, 0.5)  # vertical absorption optical depth above 200 km
ECCENTRICITY, LS_PERIHELION_DEG = 0.0565, 279.0     # Saturn

LAT_REF_DEG, LS_REF_DEG = -20.0, 327.0
P_REF_MBAR = np.array([0.1, 5.0])
# Heating [K/s] implied by Bezard et al. (2018): their cooling range plus their stated imbalance
Q_REF_RANGE = np.array([[1.16e-5, 1.80e-5], [0.77e-6, 1.20e-6]])


def declination_deg(Ls_deg):
    return np.degrees(np.arcsin(np.sin(np.radians(OBLIQUITY_DEG)) * np.sin(np.radians(Ls_deg))))


def orbit_factor(Ls_deg):
    """Solar irradiance relative to Saturn's mean distance, for the same orbit."""
    return (1 + ECCENTRICITY * np.cos(np.radians(np.asarray(Ls_deg) - LS_PERIHELION_DEG))) ** 2


def slant_tau(z_km: float, mu, tau_200: float, H_km: float = H_HAZE_KM,
              R_km: float = R_KM, n: int = 4000) -> np.ndarray:
    """
    Optical depth from altitude z toward the Sun, for mu = cos(solar zenith angle).
    mu < 0 is allowed; rays that intersect the solid body return inf.
    """
    mu = np.atleast_1d(np.asarray(mu, float))[:, None]
    r0 = R_km + z_km
    r_top = R_km + max(z_km, 0.0) + 15 * H_km
    s_max = -r0 * mu + np.sqrt(r_top**2 - r0**2 * (1 - mu**2))
    x = np.linspace(0.0, 1.0, n)
    s = s_max * x
    z = np.sqrt(r0**2 + s**2 + 2 * r0 * s * mu) - R_km
    k = tau_200 / H_km * np.exp(-(z - 200.0) / H_km)
    tau = np.trapezoid(k, x, axis=1) * s_max[:, 0]
    blocked = (mu[:, 0] < 0) & (r0 * np.sqrt(1 - mu[:, 0]**2) < R_km)
    return np.where(blocked, np.inf, tau)


def diurnal_mean_sunlight(z_km: float, lat_deg: float, Ls_deg: float, tau_200: float,
                          n_hours: int = 144) -> float:
    """Day-averaged direct-beam transmission to altitude z (1 = Sun always visible, no haze)."""
    h = (np.arange(n_hours) + 0.5) / n_hours * np.pi          # noon to midnight; symmetric
    phi, dec = np.radians(lat_deg), np.radians(declination_deg(Ls_deg))
    mu = np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(h)
    return float(np.mean(np.exp(-slant_tau(z_km, mu, tau_200, n=1500))))


def reference_heating(p_mbar: np.ndarray, which: str = "mid", extrapolate: bool = False) -> np.ndarray:
    lo, hi = Q_REF_RANGE.T
    q = {"low": lo, "mid": np.sqrt(lo * hi), "high": hi}[which]
    lnp, lnq = np.log(p_mbar), np.log(q)
    out = np.interp(lnp, np.log(P_REF_MBAR), lnq)
    if extrapolate:
        slope = (lnq[1] - lnq[0]) / (np.log(P_REF_MBAR[1]) - np.log(P_REF_MBAR[0]))
        out = np.where(lnp < np.log(P_REF_MBAR[0]), lnq[0] + slope * (lnp - np.log(P_REF_MBAR[0])), out)
    return np.exp(out)


def heating_history(days: np.ndarray, p_mbar: np.ndarray, z_km: np.ndarray, lat_deg: float,
                    Ls_start_deg: float, tau_200: float, which: str = "mid",
                    extrapolate: bool = False) -> np.ndarray:
    """Solar heating [K/s], shape (len(days), len(p_mbar))."""
    nodes = np.linspace(days[0], days[-1], 7)
    rel = np.empty((len(nodes), len(z_km)))
    for j, z in enumerate(z_km):
        ref = diurnal_mean_sunlight(z, LAT_REF_DEG, LS_REF_DEG, tau_200) * orbit_factor(LS_REF_DEG)
        for i, d in enumerate(nodes):
            Ls = Ls_start_deg + d / DAYS_PER_DEG_LS
            rel[i, j] = diurnal_mean_sunlight(z, lat_deg, Ls, tau_200) * orbit_factor(Ls) / ref
    out = np.column_stack([np.interp(days, nodes, rel[:, j]) for j in range(len(z_km))])
    return out * reference_heating(p_mbar, which, extrapolate)
