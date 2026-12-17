"""
HCN ice saturation and cloud-onset detection for Titan's polar stratosphere
===========================================================================
A level is "saturated" when the HCN partial pressure q * p reaches the vapor
pressure of HCN ice at the local temperature. Saturation is a necessary
condition for cloud formation; nucleation and any required supersaturation are
not modelled.

Two vapor-pressure curves are provided:
  "hudson2023"  Cox-equation fit of Hudson & Gerakines (2023), which includes their
                laboratory measurements at 121-139 K. Default.
  "yu2023"      The solid-gas expression adopted by Yu et al. (2023, ApJS 266, 30,
                Table 3), an extrapolation below ~195 K. For sensitivity tests.
The widely used Fray & Schmitt (2009) curve is not included: Hudson & Gerakines
find it ~130% too high at 120-140 K.

Units: pressure in mbar, temperature in K.

    python cloud_onset.py        # saturation check on the south polar CIRS epochs
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


TORR_TO_MBAR = 1.33322


def _hudson2023(T):
    T0, P0_torr = 259.86, 140.83
    ln_ratio = (1 - T0 / T) * np.exp(2.560 + 4.728e-3 * T - 1.521e-5 * T**2)
    return P0_torr * TORR_TO_MBAR * np.exp(ln_ratio)


def _yu2023(T):
    return 1e3 * np.exp(54.889 - 5969.5 / T - 6.0411 * np.log(T))


CURVES = {"hudson2023": _hudson2023, "yu2023": _yu2023}


def vapor_pressure_mbar(T_K, curve: str = "hudson2023"):
    return CURVES[curve](np.asarray(T_K, float))


def saturation_temperature(p_mbar, q, curve: str = "hudson2023") -> np.ndarray:
    """Temperature [K] at or below which gas with mixing ratio q saturates. NaN where q is."""
    partial = np.asarray(p_mbar, float) * np.asarray(q, float)

    def solve(x):
        if not (np.isfinite(x) and x > 0):
            return np.nan
        return brentq(lambda T: np.log(vapor_pressure_mbar(T, curve) / x), 50.0, 259.0)

    return np.vectorize(solve, otypes=[float])(partial)


def first_onset(times, T, p_mbar, q, curve: str = "hudson2023") -> np.ndarray:
    """
    First time each level is saturated, NaN if it never is.

    times : (n_times,) increasing
    T     : (n_times, n_levels) temperature history, e.g. from Column.integrate
    q     : (n_levels,) or (n_times, n_levels) HCN mixing ratio
    The crossing is interpolated linearly in (T - T_sat) between time steps.
    """
    times = np.asarray(times, float)
    T = np.asarray(T, float)
    q = np.broadcast_to(q, T.shape)
    margin = T - saturation_temperature(np.broadcast_to(p_mbar, T.shape), q, curve)
    onset = np.full(T.shape[1], np.nan)
    for j in range(T.shape[1]):
        hits = np.flatnonzero(margin[:, j] <= 0)
        if not hits.size:
            continue
        k = hits[0]
        if k == 0 or not np.isfinite(margin[k - 1, j]):
            onset[j] = times[k]
        else:
            a, b = margin[k - 1, j], margin[k, j]
            onset[j] = times[k - 1] + a / (a - b) * (times[k] - times[k - 1])
    return onset


def main() -> None:
    import polar_profiles as pp

    print("Measured temperature minus HCN saturation temperature [K]; <= 0 means saturated.")
    print("Only levels where both T and HCN are real retrievals. Curve: hudson2023\n")
    levels = (0.01, 0.03, 0.1, 0.3, 1.0)
    print(f"{'date':10}  " + "  ".join(f"{p:g} mbar".rjust(9) for p in levels))
    for key in pp.EPOCHS:
        ds = pp.load_epoch(key, np.array(levels))
        T = pp.measured(ds).values
        q = pp.measured(ds, "HCN").values
        margin = T - saturation_temperature(np.array(levels), q)
        cells = [f"{m:+9.0f}" if np.isfinite(m) else "-".rjust(9) for m in margin]
        print(f"{ds.attrs['date']:10}  " + "  ".join(cells))


if __name__ == "__main__":
    main()
