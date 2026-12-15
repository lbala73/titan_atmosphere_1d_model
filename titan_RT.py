"""
Titan 1D Semi-Analytical Gray Radiative-Convective Model
========================================================
Computes:
  1. Self-consistent 1D Radiative-Convective Equilibrium (RCE) T(p, z) profile
     using the two-channel shortwave + gray thermal IR analytic formalism
     (Robinson & Catling, 2012, ApJ 757:104), reproducing their Titan fit,
     plus single-variable sensitivity experiments (redistributing haze-channel
     sunlight to the lower channel at fixed albedo and thermal opacity;
     Cassini-era Bond albedo without opacity refitting).
  2. Exact linear-in-tau two-stream thermal fluxes and shortwave/longwave/net
     radiative heating and cooling rates (K / Earth day) for the RCE profile
     (as an internal equilibrium consistency check) and for the observed
     Huygens HASI profile (Fulchignoni et al., 2005) evaluated with the gray
     model opacities.
  3. A schematic, hand-tuned synthetic thermal emission spectrum
     (50 - 1500 cm^-1) showing schematic feature positions only (NOT a
     physically sound or energy-conserving radiative transfer prediction).

All outputs are structured as labeled xarray.Dataset objects.
"""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from scipy.special import gamma, gammainc
from scipy.optimize import brentq
from scipy.interpolate import PchipInterpolator


# ---------------------------------------------------------------------------
# 1. Fundamental Physical Constants & Titan Parameters
# ---------------------------------------------------------------------------
SIGMA_SB = 5.670374419e-8   # Stefan-Boltzmann constant [W m^-2 K^-4]
H_PLANCK = 6.62607015e-34   # Planck constant [J s]
C_LIGHT  = 2.99792458e8     # Speed of light [m s^-1]
K_BOLTZ  = 1.380649e-23     # Boltzmann constant [J K^-1]
R_UNIV   = 8.314462618      # Universal gas constant [J mol^-1 K^-1]
SEC_DAY  = 86400.0          # Seconds per Earth day


@dataclass(frozen=True)
class TitanParams:
    """
    Physical and radiative parameters for Titan's atmosphere.
    Defaults follow the Robinson & Catling (2012) Titan RCE benchmark fit
    (p0=1.5 bar, tau0=5.3, k1=120, k2=0.2, F1=1.5 W/m^2, F_abs=2.6 W/m^2).
    """
    # Planetary & thermodynamic parameters (Fulchignoni et al., 2005; R&C 2012)
    p0_bar: float = 1.50         # Surface pressure [bar] (R&C 2012 benchmark; HASI: 1.467 bar)
    g0: float = 1.352            # Surface gravity [m s^-2]
    R_titan: float = 2.5747e6    # Mean Titan radius [m]
    mu_mol: float = 27.8e-3      # Mean molar mass (N2 + CH4 + H2) [kg mol^-1]
    cp: float = 1040.0           # Specific heat capacity at constant p [J kg^-1 K^-1]
    alpha_moist: float = 0.77    # Moist/CH4 convective scaling factor (Robinson & Catling, 2012)

    # Solar & radiative transfer parameters (Robinson & Catling, 2012 Titan benchmark)
    S_titan: float = 14.95       # Solar irradiance at 9.54 AU [W m^-2]
    bond_albedo: float = 0.30435 # Bond albedo giving F_abs = 2.60 W m^-2 (R&C 2012; Cassini: ~0.25-0.27)
    F_internal: float = 0.0      # Internal heat flux [W m^-2]
    D_diff: float = 1.66         # Two-stream thermal IR diffusivity factor
    tau0: float = 5.30           # Total gray thermal IR optical depth at p0 (R&C 2012)
    n_tau: float = 4.0 / 3.0     # Power-law index: tau(p) = tau0 * (p / p0)^n
    f1_haze: float = 1.5 / 2.6   # Fraction of absorbed solar flux in upper haze channel (F1=1.5/2.6 W m^-2)
    k1_haze: float = 120.0       # Shortwave/thermal opacity ratio (stratospheric haze, R&C 2012)
    k2_trop: float = 0.20        # Shortwave/thermal opacity ratio (tropospheric channel, R&C 2012)
    eps_surf: float = 1.0        # Thermal IR surface emissivity (1.0 matches gray solver)

    @property
    def R_spec(self) -> float:
        return R_UNIV / self.mu_mol

    @property
    def beta_conv(self) -> float:
        """Effective convective exponent d(ln T)/d(ln p) = alpha * (R_spec / cp)."""
        return self.alpha_moist * (self.R_spec / self.cp)

    @property
    def F_abs_solar(self) -> float:
        """Global-mean absorbed solar flux [W m^-2]."""
        return 0.25 * self.S_titan * (1.0 - self.bond_albedo)

    @property
    def T_eff(self) -> float:
        """Radiative effective temperature [K]."""
        return (self.F_abs_solar / SIGMA_SB) ** 0.25


# ---------------------------------------------------------------------------
# 2. Huygens HASI Benchmark Profile (Fulchignoni et al., 2005, 10 deg S)
# ---------------------------------------------------------------------------
def get_huygens_hasi_profile() -> xr.Dataset:
    """
    Representative Huygens HASI (10 deg S) anchor points from the surface
    (93.65 K, 1.467 bar) through the tropopause (70.43 K, 44 km),
    stratopause (186 K, 250 km), and mesopause (152 K, 490 km).
    """
    # Ordered from upper atmosphere (low pressure) to surface (high pressure)
    p_hasi_bar = np.array([
        2.0e-6, 1.2e-5, 3.4e-5, 1.0e-4, 2.6e-4, 7.5e-4,
        2.3e-3, 4.9e-3, 8.6e-3, 1.7e-2, 4.4e-2, 7.5e-2,
        1.15e-1, 1.90e-1, 2.70e-1, 5.10e-1, 9.00e-1, 1.20, 1.467
    ])
    T_hasi_K = np.array([
        152.0, 161.0, 172.0, 180.5, 186.0, 177.0,
        166.0, 156.0, 144.0, 116.0, 74.5, 71.2,
        70.43, 71.0, 71.8, 75.5, 82.8, 88.6, 93.65
    ])
    z_hasi_km = np.array([
        490.0, 405.0, 350.0, 295.0, 250.0, 200.0,
        150.0, 120.0, 100.0, 80.0, 60.0, 51.0,
        44.0, 35.0, 30.0, 20.0, 10.0, 4.5, 0.0
    ])
    return xr.Dataset(
        data_vars={
            "T_hasi": ("pressure", T_hasi_K, {"units": "K", "long_name": "HASI Temperature"}),
            "z_hasi": ("pressure", z_hasi_km, {"units": "km", "long_name": "HASI Altitude"}),
        },
        coords={"pressure": ("pressure", p_hasi_bar, {"units": "bar"})},
        attrs={"source": "Fulchignoni et al. (2005), Nature 438, 785-791"},
    )


def compute_hasi_residuals(ds_rce: xr.Dataset, ds_hasi: xr.Dataset) -> dict[str, float | int | np.ndarray]:
    """
    Compare modeled RCE temperature profile against the embedded Huygens HASI
    anchor points over their overlapping pressure range (interpolated in ln p).

    Note: The default R&C (2012) parameters were fitted to Titan observations,
    so these residuals quantify agreement with the benchmark profile rather than
    an independent ab initio validation.
    """
    p_model = ds_rce["pressure"].values
    T_model = ds_rce["T"].values
    p_hasi = ds_hasi["pressure"].values
    T_hasi = ds_hasi["T_hasi"].values
    z_hasi = ds_hasi["z_hasi"].values

    mask = (p_hasi >= p_model[0]) & (p_hasi <= p_model[-1])
    p_eval = p_hasi[mask]
    T_h_eval = T_hasi[mask]
    z_h_eval = z_hasi[mask]

    T_m_eval = np.interp(np.log(p_eval), np.log(p_model), T_model)
    delta_T = T_m_eval - T_h_eval

    idx_max = int(np.argmax(np.abs(delta_T)))
    trop_mask = p_eval >= 0.1
    strat_mask = p_eval < 0.1

    def _region_stats(m: np.ndarray) -> tuple[float, float]:
        if not np.any(m):
            return float("nan"), float("nan")
        d = delta_T[m]
        return float(np.sqrt(np.mean(d ** 2))), float(np.mean(d))

    rmse_trop, bias_trop = _region_stats(trop_mask)
    rmse_strat, bias_strat = _region_stats(strat_mask)

    return {
        "n_points": int(len(p_eval)),
        "p_bar": p_eval,
        "z_hasi_km": z_h_eval,
        "T_hasi_K": T_h_eval,
        "T_model_K": T_m_eval,
        "delta_T_K": delta_T,
        "rmse_total_K": float(np.sqrt(np.mean(delta_T ** 2))),
        "mae_total_K": float(np.mean(np.abs(delta_T))),
        "bias_total_K": float(np.mean(delta_T)),
        "max_abs_err_K": float(np.abs(delta_T[idx_max])),
        "signed_max_err_K": float(delta_T[idx_max]),
        "p_max_err_bar": float(p_eval[idx_max]),
        "z_max_err_km": float(z_h_eval[idx_max]),
        "rmse_trop_K": rmse_trop,
        "bias_trop_K": bias_trop,
        "rmse_strat_K": rmse_strat,
        "bias_strat_K": bias_strat,
    }


# ---------------------------------------------------------------------------
# 3. Semi-Analytical Radiative-Convective Solver (Robinson & Catling, 2012)
# ---------------------------------------------------------------------------
def compute_altitude_variable_g(p_bar: np.ndarray, T_K: np.ndarray, params: TitanParams) -> tuple[np.ndarray, np.ndarray]:
    """
    Integrate hydrostatic equilibrium upward from z=0 at p0 accounting for
    spherical gravity decline g(z) = g0 * (R_T / (R_T + z))^2.
    Input arrays must be ordered from TOA (lowest p) to surface (p0).
    """
    p_up = p_bar[::-1]
    T_up = T_K[::-1]
    d_neg_lnp = -np.diff(np.log(p_up))
    T_mid = 0.5 * (T_up[:-1] + T_up[1:])

    # Geopotential integral I(p) = int_p^p0 R_spec * T d(ln p)
    I_up = np.zeros_like(p_up)
    I_up[1:] = np.cumsum(params.R_spec * T_mid * d_neg_lnp)

    denom = 1.0 - I_up / (params.g0 * params.R_titan)
    z_up_m = params.R_titan * (1.0 / denom - 1.0)
    g_up = params.g0 * (params.R_titan / (params.R_titan + z_up_m)) ** 2

    return z_up_m[::-1] / 1e3, g_up[::-1]  # z [km], g(z) [m s^-2]


def _radiative_sigma_T4(tau: np.ndarray, params: TitanParams) -> np.ndarray:
    """Analytic radiative equilibrium sigma * T_rad^4(tau) [W m^-2]."""
    D = params.D_diff
    F1 = params.f1_haze * params.F_abs_solar
    F2 = (1.0 - params.f1_haze) * params.F_abs_solar
    Fi = params.F_internal
    k1, k2 = params.k1_haze, params.k2_trop

    term1 = 0.5 * F1 * (1.0 + D / k1 + (k1 / D - D / k1) * np.exp(-k1 * tau))
    term2 = 0.5 * F2 * (1.0 + D / k2 + (k2 / D - D / k2) * np.exp(-k2 * tau))
    term_i = 0.5 * Fi * (1.0 + D * tau)
    return term1 + term2 + term_i


def _radiative_F_plus(tau: np.ndarray, params: TitanParams) -> np.ndarray:
    """Analytic upwelling thermal flux F^+_rad(tau) in radiative equilibrium [W m^-2]."""
    D = params.D_diff
    F1 = params.f1_haze * params.F_abs_solar
    F2 = (1.0 - params.f1_haze) * params.F_abs_solar
    Fi = params.F_internal
    k1, k2 = params.k1_haze, params.k2_trop

    term1 = 0.5 * F1 * (1.0 + D / k1 + (1.0 - D / k1) * np.exp(-k1 * tau))
    term2 = 0.5 * F2 * (1.0 + D / k2 + (1.0 - D / k2) * np.exp(-k2 * tau))
    term_i = 0.5 * Fi * (2.0 + D * tau)
    return term1 + term2 + term_i


def _convective_F_plus(tau: np.ndarray, sigma_T0_4: float, params: TitanParams) -> np.ndarray:
    """
    Analytic upwelling thermal flux F^+_conv(tau) on the convective adiabat
    T(tau) = T0 * (tau / tau0)^(beta/n), using the incomplete gamma function
    (Robinson & Catling, 2012, Eq. 13).
    """
    D = params.D_diff
    tau0 = params.tau0
    b = 4.0 * params.beta_conv / params.n_tau

    x = D * tau
    x0 = D * tau0
    gamma_integral = gamma(b + 1.0) * (gammainc(b + 1.0, x0) - gammainc(b + 1.0, x))
    return sigma_T0_4 * (np.exp(-(x0 - x)) + (np.exp(x) / (x0 ** b)) * gamma_integral)


def solve_two_stream_thermal(
    tau: np.ndarray, T_K: np.ndarray, T_surf_K: float, D: float = 1.66
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact linear-in-tau two-stream thermal IR solver for F^+(tau) and F^-(tau)
    on an arbitrary vertical temperature profile T(tau).
    """
    N = len(tau)
    B = SIGMA_SB * (T_K ** 4)
    B_surf = SIGMA_SB * (T_surf_K ** 4)

    F_minus = np.zeros(N)
    F_plus = np.zeros(N)

    # Downward integration (TOA -> surface, F^-(0) = 0)
    for i in range(N - 1):
        dt = tau[i + 1] - tau[i]
        x = D * dt
        trans = np.exp(-x)
        phi = (1.0 - trans) / x if x > 1e-6 else (1.0 - 0.5 * x + (x * x) / 6.0)
        F_minus[i + 1] = F_minus[i] * trans + B[i + 1] - B[i] * trans - (B[i + 1] - B[i]) * phi

    # Upward integration (surface -> TOA, F^+(tau0) = sigma * T_surf^4)
    F_plus[-1] = B_surf
    for i in range(N - 2, -1, -1):
        dt = tau[i + 1] - tau[i]
        x = D * dt
        trans = np.exp(-x)
        phi = (1.0 - trans) / x if x > 1e-6 else (1.0 - 0.5 * x + (x * x) / 6.0)
        F_plus[i] = F_plus[i + 1] * trans + B[i] - B[i + 1] * trans - (B[i] - B[i + 1]) * phi

    return F_plus, F_minus


def run_rce_model(params: TitanParams, n_levels: int = 300) -> xr.Dataset:
    """
    Solve the 1D semi-analytical RCE atmosphere for Titan and return an
    xarray.Dataset containing T(p, z), fluxes, and heating/cooling rates.
    """
    # Log-spaced pressure grid from 5e-5 bar (~310 km) down to surface p0
    p_bar = np.geomspace(5e-5, params.p0_bar, n_levels)
    p_pa = p_bar * 1e5
    tau = params.tau0 * (p_bar / params.p0_bar) ** params.n_tau
    b = 4.0 * params.beta_conv / params.n_tau

    # Solve continuous radiative-convective boundary tau_rc via flux matching
    def flux_mismatch(tau_rc: float) -> float:
        sigma_Trc_4 = float(_radiative_sigma_T4(np.array([tau_rc]), params)[0])
        sigma_T0_4 = sigma_Trc_4 * (params.tau0 / tau_rc) ** b
        f_conv = float(_convective_F_plus(np.array([tau_rc]), sigma_T0_4, params)[0])
        f_rad = float(_radiative_F_plus(np.array([tau_rc]), params)[0])
        return f_conv - f_rad

    tau_min = 1e-4 * params.tau0
    tau_max = (1.0 - 1e-6) * params.tau0
    if flux_mismatch(tau_min) * flux_mismatch(tau_max) < 0.0:
        tau_rc = brentq(flux_mismatch, tau_min, tau_max, xtol=1e-10)
        p_rc_bar = params.p0_bar * (tau_rc / params.tau0) ** (1.0 / params.n_tau)
    else:
        tau_rc = params.tau0
        p_rc_bar = params.p0_bar

    # Construct continuous RCE temperature profile
    sigma_T4_rad = _radiative_sigma_T4(tau, params)
    sigma_Trc_4 = float(_radiative_sigma_T4(np.array([tau_rc]), params)[0])
    sigma_T0_4 = sigma_Trc_4 * (params.tau0 / tau_rc) ** b

    T_rce = np.where(
        tau <= tau_rc,
        (sigma_T4_rad / SIGMA_SB) ** 0.25,
        ((sigma_T0_4 * (tau / params.tau0) ** b) / SIGMA_SB) ** 0.25,
    )
    T_surf = float((sigma_T0_4 / SIGMA_SB) ** 0.25)

    # Hydrostatic altitude with variable gravity
    z_km, g_z = compute_altitude_variable_g(p_bar, T_rce, params)

    # Shortwave solar fluxes (channel 1: stratospheric haze; channel 2: deep window)
    F1 = params.f1_haze * params.F_abs_solar
    F2 = (1.0 - params.f1_haze) * params.F_abs_solar
    F_sw_haze = F1 * np.exp(-params.k1_haze * tau)
    F_sw_trop = F2 * np.exp(-params.k2_trop * tau)
    F_sw_tot = F_sw_haze + F_sw_trop

    # Thermal IR two-stream fluxes
    F_lw_up, F_lw_dn = solve_two_stream_thermal(tau, T_rce, T_surf, D=params.D_diff)
    F_lw_net = F_lw_up - F_lw_dn
    F_conv = np.maximum(0.0, F_sw_tot + params.F_internal - F_lw_net)

    # Radiative heating and cooling rates [K / Earth day]
    # Q_SW = -(g/cp) * dF_SW/dp > 0 ;  Q_LW = +(g/cp) * dF_LW_net/dp < 0
    Q_sw_haze = -(g_z / params.cp) * np.gradient(F_sw_haze, p_pa) * SEC_DAY
    Q_sw_trop = -(g_z / params.cp) * np.gradient(F_sw_trop, p_pa) * SEC_DAY
    Q_sw_tot = Q_sw_haze + Q_sw_trop
    Q_lw_tot = +(g_z / params.cp) * np.gradient(F_lw_net, p_pa) * SEC_DAY
    Q_net_rad = Q_sw_tot + Q_lw_tot

    return xr.Dataset(
        data_vars={
            "T": ("pressure", T_rce, {"units": "K", "long_name": "RCE Temperature"}),
            "z": ("pressure", z_km, {"units": "km", "long_name": "Altitude"}),
            "g": ("pressure", g_z, {"units": "m s^-2", "long_name": "Local Gravity"}),
            "tau_ir": ("pressure", tau, {"units": "1", "long_name": "Gray Thermal IR Optical Depth"}),
            "F_sw_haze": ("pressure", F_sw_haze, {"units": "W m^-2"}),
            "F_sw_trop": ("pressure", F_sw_trop, {"units": "W m^-2"}),
            "F_sw": ("pressure", F_sw_tot, {"units": "W m^-2"}),
            "F_lw_up": ("pressure", F_lw_up, {"units": "W m^-2"}),
            "F_lw_dn": ("pressure", F_lw_dn, {"units": "W m^-2"}),
            "F_lw_net": ("pressure", F_lw_net, {"units": "W m^-2"}),
            "F_conv": ("pressure", F_conv, {"units": "W m^-2"}),
            "Q_sw_haze": ("pressure", Q_sw_haze, {"units": "K / Earth day"}),
            "Q_sw_trop": ("pressure", Q_sw_trop, {"units": "K / Earth day"}),
            "Q_sw": ("pressure", Q_sw_tot, {"units": "K / Earth day"}),
            "Q_lw": ("pressure", Q_lw_tot, {"units": "K / Earth day"}),
            "Q_net": ("pressure", Q_net_rad, {"units": "K / Earth day"}),
        },
        coords={"pressure": ("pressure", p_bar, {"units": "bar"})},
        attrs={
            "T_surface_K": T_surf,
            "T_eff_K": params.T_eff,
            "p_rc_bar": p_rc_bar,
            "tau_rc": tau_rc,
            "greenhouse_net_K": T_surf - params.T_eff,
        },
    )


# ---------------------------------------------------------------------------
# 4. Illustrative Hand-Tuned Thermal IR Spectrum (50 - 1500 cm^-1)
#    WARNING: Qualitative toy model only -- NOT physically sound RT and NOT
#    energy-conserving. Replace with correlated-k / line-by-line opacities
#    and gas VMR profiles for quantitative spectral modeling.
# ---------------------------------------------------------------------------
def planck_nu_si(nu_cm: np.ndarray, T_K: np.ndarray) -> np.ndarray:
    """
    Planck spectral radiance B_nu(T) in SI units [W m^-2 sr^-1 (m^-1)^-1].
    nu_cm: wavenumber [cm^-1], T_K: temperature [K].
    """
    nu_si = nu_cm * 100.0
    x = np.clip((H_PLANCK * C_LIGHT * nu_si) / (K_BOLTZ * T_K), 1e-9, 700.0)
    return (2.0 * H_PLANCK * (C_LIGHT ** 2) * (nu_si ** 3)) / np.expm1(x)


def brightness_temperature(nu_cm: np.ndarray, I_nu_si: np.ndarray) -> np.ndarray:
    """Invert Planck function to brightness temperature T_B(nu) [K]."""
    nu_si = nu_cm * 100.0
    c1 = 2.0 * H_PLANCK * (C_LIGHT ** 2) * (nu_si ** 3)
    c2 = (H_PLANCK * C_LIGHT * nu_si) / K_BOLTZ
    return c2 / np.log1p(c1 / np.maximum(I_nu_si, 1e-300))


def compute_illustrative_toa_spectrum(
    ds_atm: xr.Dataset,
    params: TitanParams,
    nu_cm: np.ndarray | None = None,
    emission_angle_deg: float = 20.0,
) -> xr.Dataset:
    """
    Compute an ILLUSTRATIVE, HAND-TUNED Top-of-Atmosphere (TOA) thermal IR
    radiance and brightness temperature spectrum across 50 - 1500 cm^-1.

    NOTE: Opacities below are hand-set Gaussian envelopes and schematic
    vertical weighting curves (not gas cross-sections or VMR-derived optical
    depths). They do NOT conserve bolometric energy relative to the gray RCE
    model and should NOT be presented as a physical radiative transfer result.
    """
    if nu_cm is None:
        nu_cm = np.linspace(50.0, 1500.0, 1451)

    mu_obs = np.cos(np.deg2rad(emission_angle_deg))
    p = ds_atm["pressure"].values
    T = ds_atm["T"].values
    p0 = params.p0_bar

    # Layer midpoint quantities (N-1 layers, top to bottom)
    p_mid = 0.5 * (p[:-1] + p[1:])
    dp = np.diff(p)
    T_mid = 0.5 * (T[:-1] + T[1:])

    # Normalized vertical weights for each schematic opacity class (each sums to 1):
    # 1) Continuum/CIA-like tropospheric weight (~p * dp * T^-1.2, normalized)
    cia_raw = (p_mid * dp) * ((80.0 / T_mid) ** 1.2)
    w_cia = cia_raw / np.sum(cia_raw)

    # 2) Broad haze continuum weight (spans troposphere & lower stratosphere;
    #    note: with this p-weighting, ~94% lies below 100 mbar)
    haze_shape = (p_mid / p0) ** 0.35 * np.exp(-p_mid / 0.8)
    w_haze = (haze_shape * dp) / np.sum(haze_shape * dp)

    # 3) Stratospheric trace gas weight (concentrated above ~80 mbar)
    strat_mask = 1.0 / (1.0 + (p_mid / 0.08) ** 3.0)
    w_strat_trace = (strat_mask * dp) / np.sum(strat_mask * dp)

    # 4) Methane schematic weight (enhanced in lower troposphere)
    ch4_vmr_rel = 1.0 + 2.3 * (p_mid / p0) ** 1.5
    w_ch4 = (ch4_vmr_rel * dp) / np.sum(ch4_vmr_rel * dp)

    # --- Hand-Tuned Schematic Column Optical Depth Envelopes (Not Real Cross-Sections) ---
    # Far-IR broad continuum (roughly positioned near N2-N2 rototranslational CIA)
    tau_n2_cia = (
        9.5 * np.exp(-0.5 * ((nu_cm - 95.0) / 72.0) ** 2)
        + 2.8 * np.exp(-0.5 * ((nu_cm - 210.0) / 85.0) ** 2)
    )
    # Schematic H2-N2 S0(0) (354 cm^-1) and S0(1) (587 cm^-1) features
    tau_h2_cia = (
        2.6 * np.exp(-0.5 * ((nu_cm - 354.0) / 52.0) ** 2)
        + 1.9 * np.exp(-0.5 * ((nu_cm - 587.0) / 75.0) ** 2)
        + 0.35 * np.exp(-0.5 * ((nu_cm - 480.0) / 90.0) ** 2)
    )
    tau_cia_spec = tau_n2_cia + tau_h2_cia

    # Schematic haze continuum + broad organic features
    tau_haze_spec = (
        0.045 * (nu_cm / 500.0) ** 0.55
        + 0.05 * np.exp(-0.5 * ((nu_cm - 1140.0) / 110.0) ** 2)
        + 0.08 * np.exp(-0.5 * ((nu_cm - 1420.0) / 75.0) ** 2)
    )

    # Schematic stratospheric hydrocarbon & nitrile band shapes (P/R wings + Q-branch)
    def vib_band(center: float, q_amp: float, q_w: float, pr_amp: float, pr_sep: float, pr_w: float) -> np.ndarray:
        q = q_amp * np.exp(-0.5 * ((nu_cm - center) / q_w) ** 2)
        p_br = pr_amp * np.exp(-0.5 * ((nu_cm - (center - pr_sep)) / pr_w) ** 2)
        r_br = pr_amp * np.exp(-0.5 * ((nu_cm - (center + pr_sep)) / pr_w) ** 2)
        return q + p_br + r_br

    tau_trace_spec = (
        vib_band(628.0, 0.9, 3.0, 0.20, 12.0, 8.0)    # C4H2 nu8
        + vib_band(633.0, 0.6, 3.5, 0.15, 14.0, 9.0)  # C3H4 nu9
        + vib_band(667.0, 0.55, 2.5, 0.12, 11.0, 7.0) # CO2 nu2
        + vib_band(712.0, 3.2, 3.5, 0.55, 22.0, 16.0) # HCN nu2
        + vib_band(729.0, 4.5, 4.0, 0.90, 25.0, 18.0) # C2H2 nu5
        + vib_band(822.0, 1.8, 10.0, 0.95, 22.0, 15.0)# C2H6 nu9
    )

    # Schematic CH4 nu4 band centered at 1304 cm^-1
    tau_ch4_spec = vib_band(1304.0, 95.0, 6.0, 35.0, 38.0, 26.0)

    # Total layer optical depth matrix dtau[layer, nu]
    dtau = (
        np.outer(w_cia, tau_cia_spec)
        + np.outer(w_haze, tau_haze_spec)
        + np.outer(w_strat_trace, tau_trace_spec)
        + np.outer(w_ch4, tau_ch4_spec)
    )

    # Cumulative optical depth from TOA downward
    tau_cum = np.zeros((len(p), len(nu_cm)))
    tau_cum[1:, :] = np.cumsum(dtau, axis=0)
    tau_tot = tau_cum[-1, :]

    # Layer transmittance weights w_layer = exp(-tau_top/mu) - exp(-tau_bot/mu)
    trans_edges = np.exp(-tau_cum / mu_obs)
    layer_weights = trans_edges[:-1, :] - trans_edges[1:, :]

    # Downwelling radiance at surface (diffusivity approximation for reflected sky term)
    B_layers = planck_nu_si(nu_cm[None, :], T_mid[:, None])
    trans_to_surf = np.exp(-params.D_diff * (tau_tot[None, :] - tau_cum))
    dn_weights = trans_to_surf[1:, :] - trans_to_surf[:-1, :]
    I_dn_surf = np.sum(B_layers * dn_weights, axis=0)

    # Integrate TOA radiance I_nu(0, mu) [W m^-2 sr^-1 (m^-1)^-1]
    B_surf = planck_nu_si(nu_cm, float(ds_atm.attrs["T_surface_K"]))
    I_surf_up = params.eps_surf * B_surf + (1.0 - params.eps_surf) * I_dn_surf
    I_nu_si = I_surf_up * trans_edges[-1, :] + np.sum(B_layers * layer_weights, axis=0)

    # Approximate bolometric outgoing flux via diffusivity factor (F_bol = pi * I(mu=1/D))
    trans_diff = np.exp(-params.D_diff * tau_cum)
    I_diff_si = I_surf_up * trans_diff[-1, :] + np.sum(
        B_layers * (trans_diff[:-1, :] - trans_diff[1:, :]), axis=0
    )
    F_bol_approx = float(np.trapezoid(np.pi * I_diff_si, nu_cm * 100.0))

    # Convert to Cassini CIRS radiance units [nW cm^-2 sr^-1 (cm^-1)^-1]
    I_nu_cirs = I_nu_si * 1e7
    T_bright = brightness_temperature(nu_cm, I_nu_si)

    return xr.Dataset(
        data_vars={
            "radiance_cirs": ("wavenumber", I_nu_cirs, {"units": "nW cm^-2 sr^-1 (cm^-1)^-1"}),
            "T_brightness": ("wavenumber", T_bright, {"units": "K"}),
            "tau_total": ("wavenumber", tau_tot, {"units": "1"}),
        },
        coords={
            "wavenumber": ("wavenumber", nu_cm, {"units": "cm^-1"}),
            "wavelength_um": ("wavenumber", 1e4 / nu_cm, {"units": "um"}),
        },
        attrs={
            "emission_angle_deg": emission_angle_deg,
            "F_bol_approx_W_m2": F_bol_approx,
            "note": "Illustrative hand-tuned opacities; not energy-conserving RT",
        },
    )


# ---------------------------------------------------------------------------
# 5. Main Execution, Diagnostics & Physics Plots
# ---------------------------------------------------------------------------
def main() -> None:
    # Benchmark case: Robinson & Catling (2012) Titan RCE fit
    params_nominal = TitanParams()
    # Single-variable sensitivity 1: redistributes haze-channel sunlight
    # (1.5 W m^-2) to the lower channel at fixed albedo and thermal opacity
    params_no_haze_sw = TitanParams(f1_haze=0.0)
    # Single-variable sensitivity 2: Cassini-era Bond albedo (~0.265; Creecy et al., 2021)
    # with R&C opacities held fixed (separate unrefitted case)
    params_cassini_albedo = TitanParams(bond_albedo=0.265)

    ds_rce = run_rce_model(params_nominal)
    ds_nohaze_sw = run_rce_model(params_no_haze_sw)
    ds_cassini_alb = run_rce_model(params_cassini_albedo)
    ds_hasi = get_huygens_hasi_profile()

    # Interpolate Huygens HASI onto model pressure grid (clamped to HASI p0=1.467 bar)
    p_grid = ds_rce["pressure"].values
    p_pa = p_grid * 1e5
    hasi_interp = PchipInterpolator(
        np.log(ds_hasi["pressure"].values), ds_hasi["T_hasi"].values
    )
    T_hasi_on_grid = hasi_interp(np.log(np.minimum(p_grid, ds_hasi["pressure"].values[-1])))
    tau_grid = ds_rce["tau_ir"].values
    F_up_hasi, F_dn_hasi = solve_two_stream_thermal(
        tau_grid, T_hasi_on_grid, T_surf_K=93.65, D=params_nominal.D_diff
    )
    Q_lw_hasi = (ds_rce["g"].values / params_nominal.cp) * np.gradient(F_up_hasi - F_dn_hasi, p_pa) * SEC_DAY
    Q_net_hasi = ds_rce["Q_sw"].values + Q_lw_hasi

    # Compute illustrative (hand-tuned, non-energy-conserving) TOA spectra
    ds_spec_rce = compute_illustrative_toa_spectrum(ds_rce, params_nominal, emission_angle_deg=20.0)
    ds_hasi_for_spec = ds_rce.copy()
    ds_hasi_for_spec["T"] = ("pressure", T_hasi_on_grid)
    ds_hasi_for_spec.attrs["T_surface_K"] = 93.65
    ds_spec_hasi = compute_illustrative_toa_spectrum(ds_hasi_for_spec, params_nominal, emission_angle_deg=20.0)

    # Print quantitative model diagnostics
    idx_trop = int(np.argmin(ds_rce["T"].values))
    T_surf_rce = ds_rce.attrs["T_surface_K"]
    hasi_res = compute_hasi_residuals(ds_rce, ds_hasi)
    print("=== Titan 1D Semi-Analytical Gray RCE Diagnostics (R&C 2012 Benchmark) ===")
    print(f"Absorbed solar flux F_abs         : {params_nominal.F_abs_solar:.2f} W m^-2  (T_eff = {ds_rce.attrs['T_eff_K']:.2f} K)")
    print(f"Benchmark RCE surface temperature : {T_surf_rce:.2f} K  (R&C fitted input: 94 K; HASI: 93.65 K)")
    print(f"Benchmark RCE tropopause T, p, z  : {ds_rce['T'].values[idx_trop]:.2f} K at "
          f"{ds_rce['pressure'].values[idx_trop]*1e3:.1f} mbar, {ds_rce['z'].values[idx_trop]:.1f} km  "
          f"(HASI: 70.43 K, 115 mbar, 44 km)")
    print(f"Radiative-convective boundary     : p_rc = {ds_rce.attrs['p_rc_bar']:.2f} bar, "
          f"tau_rc = {ds_rce.attrs['tau_rc']:.2f}  (R&C: 1.4 bar, tau_rc = 4.8)")
    print(f"Model top-of-grid temperature     : {ds_rce['T'].values[0]:.2f} K  "
          f"(2-channel gray model has no stratopause)")
    print(f"Solar flux reaching surface       : {ds_rce['F_sw'].values[-1]:.2f} W m^-2 "
          f"({100.0 * ds_rce['F_sw'].values[-1] / (0.25 * params_nominal.S_titan):.1f}% of incident; obs ~10%)")
    print(f"HASI anchor comparison (n={hasi_res['n_points']})   : "
          f"RMSE = {hasi_res['rmse_total_K']:.2f} K, MAE = {hasi_res['mae_total_K']:.2f} K, "
          f"max |dT| = {hasi_res['max_abs_err_K']:.2f} K ({hasi_res['signed_max_err_K']:+.2f} K at {hasi_res['z_max_err_km']:.0f} km)")
    print(f"  Troposphere (p >= 0.1 bar)      : RMSE = {hasi_res['rmse_trop_K']:.2f} K, bias = {hasi_res['bias_trop_K']:+.2f} K")
    print(f"  Stratosphere (p < 0.1 bar)      : RMSE = {hasi_res['rmse_strat_K']:.2f} K, bias = {hasi_res['bias_strat_K']:+.2f} K")
    print(f"Sensitivity - Haze SW->lower (fix A): T_surf = {ds_nohaze_sw.attrs['T_surface_K']:.2f} K "
          f"(Delta T = +{ds_nohaze_sw.attrs['T_surface_K'] - T_surf_rce:.1f} K; "
          f"surf SW = {100.0 * ds_nohaze_sw['F_sw'].values[-1] / (0.25 * params_no_haze_sw.S_titan):.1f}%)")
    print(f"Sensitivity - Cassini A=0.265*    : T_surf = {ds_cassini_alb.attrs['T_surface_K']:.2f} K "
          f"(Delta T = +{ds_cassini_alb.attrs['T_surface_K'] - T_surf_rce:.1f} K; *unrefitted opacities)")
    print(f"Schematic spectrum approx F_bol   : {ds_spec_rce.attrs['F_bol_approx_W_m2']:.2f} W m^-2 "
          f"(50-1500 cm^-1, diffusivity approx.) vs. gray F_abs = {params_nominal.F_abs_solar:.2f} W m^-2 "
          f"(NOT energy-conserving)")

    # -----------------------------------------------------------------------
    # Generate 3-Panel Physics Diagnostic Figure
    # -----------------------------------------------------------------------
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 5.2), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.14, w_pad=0.10)

    # --- Panel 1: T(p, z) vs. Huygens HASI ---
    ax1 = axes[0]
    ax1.plot(ds_rce["T"], ds_rce["pressure"], color="#C84B31", lw=2.4, label="RCE Model (Gray IR, R&C 2012)")
    ax1.plot(ds_nohaze_sw["T"], ds_nohaze_sw["pressure"], color="#2D6A4F", lw=1.8, ls="--",
             label="Haze SW → Lower Ch. (Fixed A)")
    ax1.plot(ds_hasi["T_hasi"], ds_hasi["pressure"], "ko-", ms=4.0, lw=1.4, label="Huygens HASI (10°S)")
    ax1.axhline(ds_rce.attrs["p_rc_bar"], color="#C84B31", ls=":", lw=1.2, alpha=0.8,
                label=f"RCB ({ds_rce.attrs['p_rc_bar']:.2f} bar)")
    ax1.set_yscale("log")
    ax1.set_ylim(params_nominal.p0_bar * 1.15, 1e-4)
    ax1.set_xlim(60, 200)
    ax1.set_xlabel("Temperature [K]")
    ax1.set_ylabel("Pressure [bar]")
    ax1.set_title("A. Thermal Structure vs. Huygens HASI")
    ax1.legend(loc="upper right", fontsize=8.2, framealpha=0.9)

    # Secondary altitude axis on Panel 1
    ax1_z = ax1.twinx()
    z_ticks_km = [0, 44, 100, 150, 200, 250]
    p_at_z = np.interp(z_ticks_km, ds_rce["z"].values[::-1], ds_rce["pressure"].values[::-1])
    ax1_z.set_yscale("log")
    ax1_z.set_ylim(ax1.get_ylim())
    ax1_z.set_yticks(p_at_z)
    ax1_z.set_yticklabels([f"{z}" for z in z_ticks_km])
    ax1_z.set_ylabel("Approximate Altitude [km]")
    ax1_z.grid(False)

    # --- Panel 2: Radiative Heating & Cooling Rates (K / Earth day) ---
    ax2 = axes[1]
    ax2.plot(ds_rce["Q_sw_haze"], ds_rce["pressure"], color="#E76F51", lw=2.0, label=r"$Q_{\mathrm{SW}}$ (Haze channel)")
    ax2.plot(ds_rce["Q_sw_trop"], ds_rce["pressure"], color="#F4A261", lw=1.6, ls="-.", label=r"$Q_{\mathrm{SW}}$ (Trop. channel)")
    ax2.plot(ds_rce["Q_lw"], ds_rce["pressure"], color="#264653", lw=2.0, label=r"$Q_{\mathrm{LW}}$ (Gray IR, RCE)")
    ax2.plot(ds_rce["Q_net"], ds_rce["pressure"], color="#1D3557", lw=2.2, ls="--", label=r"$Q_{\mathrm{net}}$ (RCE check)")
    ax2.plot(Q_net_hasi, ds_rce["pressure"], color="#7B2CBF", lw=1.6, alpha=0.85, label=r"$Q_{\mathrm{net}}$ (HASI $T$, gray $\tau$)")
    ax2.axvline(0.0, color="k", lw=0.9, alpha=0.6)
    ax2.set_yscale("log")
    ax2.set_ylim(params_nominal.p0_bar * 1.15, 1e-4)
    ax2.set_xlim(-0.18, 0.18)
    ax2.set_xlabel("Radiative Heating Rate [K / Earth day]")
    ax2.set_ylabel("Pressure [bar]")
    ax2.set_title("B. Gray Solar Heating & IR Cooling Rates")
    ax2.legend(loc="lower left", fontsize=8.0, framealpha=0.9)

    # --- Panel 3: Illustrative Hand-Tuned Thermal Emission Spectrum ---
    ax3 = axes[2]
    nu_vals = ds_spec_rce["wavenumber"].values
    tb_rce = ds_spec_rce["T_brightness"].values
    ax3.plot(nu_vals, tb_rce, color="#C84B31", lw=1.9, label="RCE $T(p)$ (illustrative)")
    ax3.plot(ds_spec_hasi["wavenumber"], ds_spec_hasi["T_brightness"], color="#1D3557", lw=1.3, alpha=0.8, ls="--",
             label="HASI $T(p)$ (illustrative)")
    ax3.axhline(T_surf_rce, color="gray", ls=":", lw=1.0, label=rf"$T_{{\mathrm{{surf}}}}$ ({T_surf_rce:.1f} K)")

    # Annotate key Titan spectral feature positions using actual curve values
    annotations = [
        (110.0, r"$\mathrm{N_2\text{-}N_2}$ CIA", (75, 63)),
        (354.0, r"$\mathrm{H_2\text{-}N_2}$ $S_0(0)$", (360, 62)),
        (510.0, "19 μm Window", (385, 102)),
        (729.0, r"$\mathrm{HCN / C_2H_2}$", (520, 166)),
        (822.0, r"$\mathrm{C_2H_6}$", (885, 146)),
        (1304.0, r"$\mathrm{CH_4}\ \nu_4$", (1050, 168)),
    ]
    for x_pt, text, xy_txt in annotations:
        y_pt = float(np.interp(x_pt, nu_vals, tb_rce))
        ax3.annotate(
            text, xy=(x_pt, y_pt), xytext=xy_txt, fontsize=8.0,
            arrowprops=dict(arrowstyle="->", color="0.35", lw=0.8),
        )

    ax3.set_xlim(50, 1500)
    ax3.set_ylim(58, 182)
    ax3.set_xlabel(r"Wavenumber $\tilde{\nu}$ [$\mathrm{cm}^{-1}$]")
    ax3.set_ylabel("Brightness Temperature $T_B$ [K]")
    ax3.set_title(
        r"C. Schematic Spectrum ($\theta_e = 20^\circ$)" + "\n(Hand-Tuned, Illustrative)",
        pad=10,
    )
    ax3.legend(loc="lower right", fontsize=8.2, framealpha=0.9)

    # Secondary top wavelength axis on Panel 3
    ax3_lam = ax3.twiny()
    ax3_lam.set_xlim(ax3.get_xlim())
    lam_ticks = [100, 50, 20, 14, 10, 7.5]
    ax3_lam.set_xticks([1e4 / l for l in lam_ticks])
    ax3_lam.set_xticklabels([f"{l}" for l in lam_ticks])
    ax3_lam.set_xlabel(r"Wavelength [$\mu$m]")
    ax3_lam.grid(False)

    out_path = Path(__file__).resolve().with_name("titan_rt_diagnostics.png")
    plt.savefig(out_path, dpi=200)
    print(f"Saved figure to: {out_path}")
    show_scrollable_figure(fig, title="Titan 1D RCE Diagnostics")


def show_scrollable_figure(fig: plt.Figure, title: str = "Figure") -> None:
    """
    Display a Matplotlib figure in a Tk window with a horizontal scrollbar at
    the bottom so wide multi-panel figures can be panned cleanly on any screen.
    Falls back to plt.show() when running with a non-Tk backend (e.g., Agg).
    """
    if "tk" not in plt.get_backend().lower():
        plt.show()
        return

    import tkinter as tk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    # Close the default pyplot manager window before embedding fig in our scrollable Tk window
    old_manager = getattr(fig.canvas, "manager", None)
    if old_manager is not None and hasattr(old_manager, "window"):
        old_manager.window.withdraw()

    root = tk.Tk()
    root.title(title)
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    fig_w_px = int(fig.get_figwidth() * fig.get_dpi())
    fig_h_px = int(fig.get_figheight() * fig.get_dpi())
    win_w = min(fig_w_px + 24, int(screen_w * 0.92))
    win_h = min(fig_h_px + 85, int(screen_h * 0.88))
    root.geometry(f"{win_w}x{win_h}")

    # Bottom horizontal scrollbar
    x_scroll = tk.Scrollbar(root, orient=tk.HORIZONTAL)
    x_scroll.pack(side=tk.BOTTOM, fill=tk.X)

    # Scrollable container canvas
    scroll_canvas = tk.Canvas(root, xscrollcommand=x_scroll.set, highlightthickness=0)
    scroll_canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
    x_scroll.config(command=scroll_canvas.xview)

    inner_frame = tk.Frame(scroll_canvas)
    scroll_canvas.create_window((0, 0), window=inner_frame, anchor="nw")

    # Embed Matplotlib canvas and navigation toolbar
    mpl_canvas = FigureCanvasTkAgg(fig, master=inner_frame)
    mpl_canvas.draw()
    mpl_widget = mpl_canvas.get_tk_widget()
    mpl_widget.config(width=fig_w_px, height=fig_h_px)
    mpl_widget.pack(side=tk.TOP, fill=tk.NONE, expand=False)

    toolbar = NavigationToolbar2Tk(mpl_canvas, root, pack_toolbar=False)
    toolbar.update()
    toolbar.pack(side=tk.BOTTOM, fill=tk.X)

    inner_frame.update_idletasks()
    scroll_canvas.config(scrollregion=scroll_canvas.bbox("all"))

    def _on_close() -> None:
        plt.close(fig)
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", _on_close)
    root.mainloop()


# ---------------------------------------------------------------------------
# Optional Extension: Coupling to petitRADTRANS Correlated-k Opacities
# ---------------------------------------------------------------------------
def compute_highres_spectrum_petitradtrans(ds_atm: xr.Dataset, params: TitanParams):
    """
    Unverified template for computing a physical disk-integrated thermal
    emission flux spectrum using petitRADTRANS correlated-k opacities
    (requires petitRADTRANS installed and input_data downloaded).

    Note: petitRADTRANS `calculate_flux` returns astrophysical/hemispheric
    flux rather than intensity / brightness temperature at a specific emission
    angle (e.g., 20 deg), so converting to Panel C's T_B(theta_e=20 deg)
    requires converting flux to equivalent disk-averaged T_B or evaluating
    intensity at mu = cos(20 deg). Verify continuum pair names against your
    installed petitRADTRANS version.
    """
    from petitRADTRANS.radtrans import Radtrans  # type: ignore

    rt = Radtrans(
        pressures=ds_atm["pressure"].values,
        line_species=["CH4", "HCN", "C2H2", "C2H6", "CO2"],
        gas_continuum_contributors=["N2--N2", "N2--CH4", "H2--N2"],
        wavelength_boundaries=[6.5, 200.0],  # 50 - 1538 cm^-1
    )
    n_p = len(ds_atm["pressure"])
    # Approximate mass fractions for Titan's atmosphere
    mass_fractions = {
        "N2": np.full(n_p, 0.965),
        "CH4": np.where(ds_atm["pressure"].values > 0.12, 0.030, 0.0085),
        "H2": np.full(n_p, 8.0e-5),
        "C2H6": np.where(ds_atm["pressure"].values < 0.08, 1.5e-5, 1e-10),
        "C2H2": np.where(ds_atm["pressure"].values < 0.08, 3.0e-6, 1e-10),
        "HCN": np.where(ds_atm["pressure"].values < 0.05, 5.0e-7, 1e-10),
        "CO2": np.full(n_p, 2.8e-8),
    }
    mmw = np.full(n_p, params.mu_mol * 1e3)
    wavelengths_cm, flux_cgs, _ = rt.calculate_flux(
        temperatures=ds_atm["T"].values,
        mass_fractions=mass_fractions,
        mean_molar_masses=mmw,
        reference_gravity=params.g0 * 1e2,  # cm s^-2
    )
    return wavelengths_cm * 1e4, flux_cgs


if __name__ == "__main__":
    main()