"""
Generate Publication-Style Explanatory Figures for the Titan 1D RCE Model
=======================================================================
Creates four visually rich, scientifically grounded figures in `figures/`:
  1. figures/01_greenhouse_antigreenhouse_regime.png
     2D climate regime map of T_surf(tau0, f1_haze) illustrating the interplay
     of Titan's greenhouse warming and stratospheric haze anti-greenhouse cooling
     (McKay et al., 1991; Robinson & Catling, 2012).
  2. figures/02_solar_deposition_and_energy_budget.png
     Vertical attenuation of two-channel solar flux (showing ~10% reaching the
     surface, consistent with Huygens DISR) and radiative vs. convective energy
     transport across the radiative-convective boundary (RCB).
  3. figures/03_thermal_structure_and_hasi_residuals.png
     Sweep of haze shortwave absorption fraction f1 showing how the stratospheric
     inversion forms, paired with a diverging residual profile against Huygens
     HASI (Fulchignoni et al., 2005).
  4. figures/04_optical_depth_and_weighting_functions.png
     Exact two-channel shortwave and gray thermal IR optical depths vs.
     pressure/altitude, paired with the exact radiative weighting functions
     showing where sunlight is absorbed vs. where thermal IR escapes to space
     (McKay et al., 1991; Robinson & Catling, 2012).

Run:
    python generate_figures.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from titan_RT import (
    TitanParams,
    compute_hasi_residuals,
    get_huygens_hasi_profile,
    run_rce_model,
)

OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(exist_ok=True)


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#FCFCFD",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#D8DCE3",
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.65,
            "font.family": "DejaVu Sans",
            "font.size": 10.0,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CCCCCC",
            "legend.framealpha": 0.92,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "savefig.dpi": 240,
            "savefig.facecolor": "white",
        }
    )


# ---------------------------------------------------------------------------
# Figure 1: Greenhouse vs. Anti-Greenhouse 2D Climate Regime Map
# ---------------------------------------------------------------------------
def make_fig1_greenhouse_regime() -> Path:
    params_nom = TitanParams()
    T_eff = params_nom.T_eff

    tau0_vals = np.linspace(0.5, 9.0, 55)
    f1_vals = np.linspace(0.0, 0.85, 50)
    T_surf_grid = np.zeros((len(f1_vals), len(tau0_vals)))

    for i, f1 in enumerate(f1_vals):
        for j, tau0 in enumerate(tau0_vals):
            ds = run_rce_model(TitanParams(tau0=float(tau0), f1_haze=float(f1)), n_levels=140)
            T_surf_grid[i, j] = ds.attrs["T_surface_K"]

    fig, ax = plt.subplots(figsize=(9.2, 6.2), layout="constrained")

    # Diverging-like perceptual colormap centered visually around Titan's regime
    cmap = plt.get_cmap("magma")
    levels = np.linspace(72, 126, 28)
    cf = ax.contourf(tau0_vals, f1_vals, T_surf_grid, levels=levels, cmap=cmap, extend="both")

    # Crisp labeled isotherms
    iso_levels = [76, 80, 86, 90, 94, 100, 106, 112, 118]
    cs = ax.contour(
        tau0_vals, f1_vals, T_surf_grid, levels=iso_levels,
        colors="white", linewidths=0.95, alpha=0.82
    )
    ax.clabel(cs, fmt="%d K", fontsize=8.5, inline=True, inline_spacing=4)

    # Highlight the T_surf = T_eff boundary (zero net greenhouse/anti-greenhouse)
    cs_eff = ax.contour(
        tau0_vals, f1_vals, T_surf_grid, levels=[T_eff],
        colors="#4CC9F0", linewidths=2.2, linestyles="--"
    )
    ax.clabel(cs_eff, fmt=f"T_eff = {T_eff:.1f} K", fontsize=9.0, inline=True)

    # Mark Present-Day Titan (R&C 2012 benchmark)
    ds_nom = run_rce_model(params_nom)
    T_nom = ds_nom.attrs["T_surface_K"]
    ds_nohaze = run_rce_model(TitanParams(f1_haze=0.0))
    T_nohaze = ds_nohaze.attrs["T_surface_K"]

    ax.scatter(
        [params_nom.tau0], [params_nom.f1_haze],
        s=210, marker="*", color="#FFD166", edgecolor="#111111", linewidth=1.2, zorder=8
    )
    ax.annotate(
        f"Present-Day Titan\n(R&C 2012: τ₀={params_nom.tau0:.1f}, f₁={params_nom.f1_haze:.2f})\nT_surf = {T_nom:.1f} K",
        xy=(params_nom.tau0, params_nom.f1_haze),
        xytext=(5.95, 0.67),
        color="white",
        fontsize=9.0,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="#1B1B2F", ec="#FFD166", lw=1.2, alpha=0.9),
        arrowprops=dict(arrowstyle="->", color="#FFD166", lw=1.5),
        zorder=9,
    )

    # Mark No-Haze SW sensitivity point and draw anti-greenhouse arrow
    ax.scatter(
        [params_nom.tau0], [0.0],
        s=90, marker="o", color="#06D6A0", edgecolor="#111111", linewidth=1.1, zorder=8, clip_on=False
    )
    ax.annotate(
        "",
        xy=(params_nom.tau0, 0.03),
        xytext=(params_nom.tau0, params_nom.f1_haze - 0.03),
        arrowprops=dict(arrowstyle="<->", color="#06D6A0", lw=2.0, ls="-"),
        zorder=7,
    )
    ax.text(
        params_nom.tau0 + 0.16, 0.27,
        f"Haze SW → lower ch.\nΔT = +{T_nohaze - T_nom:.1f} K\n(T_surf = {T_nohaze:.1f} K)",
        color="#E8FFF8",
        fontsize=8.6,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#102A24", ec="#06D6A0", lw=1.0, alpha=0.88),
        zorder=9,
    )

    # Regime labels
    ax.text(
        0.65, 0.74,
        "Net Anti-Greenhouse\n(T_surf < T_eff)",
        color="#90E0EF",
        fontsize=8.9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#0D1B2A", ec="#4CC9F0", lw=0.9, alpha=0.86),
    )
    ax.text(
        6.95, 0.05,
        "Strong Greenhouse\n(Warm Surface)",
        color="#1A0E0A",
        fontsize=9.0,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFE8B6", ec="#C84B31", lw=0.9, alpha=0.92),
    )

    cbar = fig.colorbar(cf, ax=ax, pad=0.02)
    cbar.set_label("Equilibrium Surface Temperature $T_{\\mathrm{surf}}$ [K]", fontsize=10.2)

    ax.set_xlim(0.5, 9.0)
    ax.set_ylim(0.0, 0.85)
    ax.set_xlabel(r"Total Gray Thermal IR Optical Depth $\tau_0$  (Greenhouse Strength $\rightarrow$)")
    ax.set_ylabel(r"Upper-Haze Shortwave Fraction $f_1$  (Anti-Greenhouse $\rightarrow$)")
    ax.set_title(
        "Titan's Climate Balance: Greenhouse Warming vs. Haze Anti-Greenhouse Cooling\n"
        r"(1D Gray RCE Model at Fixed Bond Albedo $A = 0.304$, $T_{\mathrm{eff}} = 82.3\ \mathrm{K}$)",
        pad=10,
    )
    ax.grid(False)

    out = OUT_DIR / "01_greenhouse_antigreenhouse_regime.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: Solar Deposition & Vertical Energy Budget
# ---------------------------------------------------------------------------
def make_fig2_energy_budget() -> Path:
    params = TitanParams()
    ds = run_rce_model(params)

    z = ds["z"].values
    p = ds["pressure"].values
    F_inc_mean = 0.25 * params.S_titan
    F_sw_haze = ds["F_sw_haze"].values
    F_sw_trop = ds["F_sw_trop"].values
    F_sw_tot = ds["F_sw"].values
    F_lw_up = ds["F_lw_up"].values
    F_lw_dn = ds["F_lw_dn"].values
    F_lw_net = ds["F_lw_net"].values
    F_conv = ds["F_conv"].values
    p_rc = ds.attrs["p_rc_bar"]
    z_rc = float(np.interp(np.log(p_rc), np.log(p), z))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.8), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.18)

    # --- Left Panel: Two-Channel Solar Attenuation ---
    ax1.fill_betweenx(z, 0, F_sw_trop, color="#2A9D8F", alpha=0.35, label="Deep Tropospheric Channel ($F_2$, $k_2=0.20$)")
    ax1.fill_betweenx(z, F_sw_trop, F_sw_tot, color="#F4A261", alpha=0.48, label="Upper Haze Channel ($F_1$, $k_1=120$)")
    ax1.plot(F_sw_trop, z, color="#1D7874", lw=2.0, ls="--")
    ax1.plot(F_sw_tot, z, color="#C84B31", lw=2.6, label="Total Downward Solar Flux ($F_{\\mathrm{SW}}$)")

    # Reference atmospheric layers
    ax1.axhline(44.0, color="#6C757D", ls=":", lw=1.1, alpha=0.8)
    ax1.text(2.68, 48.0, "HASI Tropopause (~44 km)", ha="right", fontsize=8.4, color="#495057")

    # Annotate haze absorption zone & surface sunlight
    ax1.annotate(
        "Stratospheric haze absorbs\n~58% of $F_{\\mathrm{abs}}$ above ~60 km\n(~49% above 80 km)",
        xy=(2.20, 128),
        xytext=(1.22, 174),
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF4E6", ec="#E76F51", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#C84B31", lw=1.4),
    )

    surf_pct = 100.0 * F_sw_tot[-1] / F_inc_mean
    ax1.scatter([F_sw_tot[-1]], [0.0], s=65, color="#C84B31", edgecolor="black", zorder=6, clip_on=False)
    ax1.annotate(
        f"Surface: {F_sw_tot[-1]:.2f} W/m²\n({surf_pct:.1f}% of incident;\nHuygens DISR ~10%)",
        xy=(F_sw_tot[-1], 1.0),
        xytext=(1.15, 12.0),
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.3", fc="#E8F8F5", ec="#2A9D8F", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#1D7874", lw=1.3),
    )

    ax1.set_xlim(0.0, 2.75)
    ax1.set_ylim(0.0, 280.0)
    ax1.set_xlabel("Downward Solar Flux [W m$^{-2}$]")
    ax1.set_ylabel("Altitude [km]")
    ax1.set_title("A. Where Sunlight Is Deposited (2-Channel Shortwave)")
    ax1.legend(loc="upper left", fontsize=8.2)

    # Secondary pressure axis on Left Panel
    ax1_p = ax1.twinx()
    p_ticks = [1.5, 0.5, 0.1, 0.01, 0.001]
    z_at_p = np.interp(np.log(p_ticks), np.log(p), z)
    ax1_p.set_ylim(ax1.get_ylim())
    ax1_p.set_yticks(z_at_p)
    ax1_p.set_yticklabels([f"{pt:g}" for pt in p_ticks])
    ax1_p.set_ylabel("Pressure [bar]")
    ax1_p.grid(False)

    # --- Right Panel: Radiative vs. Convective Energy Transport ---
    ax2.plot(F_lw_up, p, color="#E76F51", lw=2.0, ls="--", label="Upwelling Thermal IR ($F_{\\mathrm{LW}}^+$)")
    ax2.plot(F_lw_dn, p, color="#457B9D", lw=2.0, ls=":", label="Downwelling Thermal IR ($F_{\\mathrm{LW}}^-$)")
    ax2.plot(F_lw_net, p, color="#1D3557", lw=2.5, label="Net Thermal IR ($F_{\\mathrm{LW,net}} = F^+ - F^-$)")
    ax2.plot(F_sw_tot, p, color="#F4A261", lw=2.2, ls="-.", label="Net Downward Solar ($F_{\\mathrm{SW}}$)")
    ax2.fill_betweenx(p, 0, F_conv, color="#7B2CBF", alpha=0.28, label="Convective Flux ($F_{\\mathrm{conv}}$)")
    ax2.plot(F_conv, p, color="#7B2CBF", lw=2.2)

    ax2.axhline(p_rc, color="#7B2CBF", ls="--", lw=1.3, alpha=0.85)
    ax2.annotate(
        f"Radiative-Convective Boundary\np_rc = {p_rc:.2f} bar (z ≈ {z_rc:.1f} km)\nConvection only in lowest layer",
        xy=(1.5, p_rc),
        xytext=(1.75, 0.28),
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F5EEFF", ec="#7B2CBF", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#7B2CBF", lw=1.3),
    )

    ax2.set_yscale("log")
    ax2.set_ylim(params.p0_bar * 1.15, 1e-4)
    ax2.set_xlim(0.0, max(5.2, float(np.max(F_lw_up)) + 0.4))
    ax2.set_xlabel("Radiative & Convective Flux [W m$^{-2}$]")
    ax2.set_ylabel("Pressure [bar]")
    ax2.set_title("B. Two-Stream Thermal IR & Convective Flux Balance")
    ax2.legend(loc="upper right", fontsize=8.2)

    out = OUT_DIR / "02_solar_deposition_and_energy_budget.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: Haze Inversion Sweep vs. Huygens HASI + Diverging Residuals
# ---------------------------------------------------------------------------
def make_fig3_thermal_and_residuals() -> Path:
    params_nom = TitanParams()
    ds_nom = run_rce_model(params_nom)
    ds_hasi = get_huygens_hasi_profile()
    res = compute_hasi_residuals(ds_nom, ds_hasi)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.0, 6.2), gridspec_kw={"width_ratios": [1.85, 1.0]}, layout="constrained"
    )

    # Subtle shaded atmospheric zones on Panel A
    ax1.axhspan(params_nom.p0_bar * 1.15, 0.115, color="#E8F4F8", alpha=0.45, zorder=0)
    ax1.axhspan(0.115, 2.6e-4, color="#FFF3E0", alpha=0.45, zorder=0)
    ax1.axhspan(2.6e-4, 1e-4, color="#F3E5F5", alpha=0.45, zorder=0)

    # Sweep f1_haze from 0.0 to 0.75 to visually show the haze creating the inversion
    f1_sweep = [0.0, 0.15, 0.30, 0.45, params_nom.f1_haze, 0.75]
    colors = plt.get_cmap("plasma")(np.linspace(0.10, 0.88, len(f1_sweep)))

    for f1, col in zip(f1_sweep, colors):
        ds_s = run_rce_model(TitanParams(f1_haze=float(f1)))
        is_nom = abs(f1 - params_nom.f1_haze) < 1e-6
        label = f"R&C Benchmark ($f_1 = {f1:.2f}$)" if is_nom else f"$f_1 = {f1:.2f}$"
        ax1.plot(
            ds_s["T"].values,
            ds_s["pressure"].values,
            color="#C84B31" if is_nom else col,
            lw=2.9 if is_nom else 1.7,
            ls="-" if is_nom else "-",
            alpha=1.0 if is_nom else 0.78,
            label=label,
            zorder=5 if is_nom else 3,
        )

    # Huygens HASI observations
    ax1.plot(
        ds_hasi["T_hasi"].values,
        ds_hasi["pressure"].values,
        "o-",
        color="#111111",
        lw=1.8,
        ms=4.8,
        mfc="white",
        mew=1.5,
        label="Huygens HASI (10°S)",
        zorder=7,
    )

    # Layer labels
    ax1.text(58, 0.90, "TROPOSPHERE", ha="left", fontsize=8.3, color="#2B6777", fontweight="bold")
    ax1.text(197, 0.012, "STRATOSPHERE\n(Haze Inversion)", ha="right", fontsize=8.3, color="#B3541E", fontweight="bold")
    ax1.text(197, 1.55e-4, "LOWER MESOSPHERE (HASI)", ha="right", fontsize=7.6, color="#6A1B9A", fontweight="bold")

    ax1.annotate(
        "HASI Stratopause\n186 K @ 250 km\n(missing in 2-ch gray)",
        xy=(186.0, 2.6e-4),
        xytext=(106, 3.6e-4),
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#6A1B9A", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#6A1B9A", lw=1.2),
        zorder=8,
    )
    ax1.annotate(
        "Tropopause\nHASI: 70.4 K (44 km)\nRCE: 71.1 K (57 km)",
        xy=(70.43, 0.115),
        xytext=(116, 0.16),
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#333333", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.2),
        zorder=8,
    )

    ax1.set_yscale("log")
    ax1.set_ylim(params_nom.p0_bar * 1.15, 1e-4)
    ax1.set_xlim(55, 202)
    ax1.set_xlabel("Temperature [K]")
    ax1.set_ylabel("Pressure [bar]")
    ax1.set_title("A. How Haze Creates Titan's Stratospheric Inversion ($f_1$ Sweep)")
    ax1.legend(loc="lower right", fontsize=8.1, ncol=1)

    # --- Right Panel: Diverging Residuals (Model - HASI) ---
    dT = res["delta_T_K"]
    p_eval = res["p_bar"]
    z_eval = res["z_hasi_km"]

    ax2.axvline(0.0, color="#222222", lw=1.1, ls="-")
    ax2.plot(dT, p_eval, color="#444444", lw=1.3, zorder=3)
    norm = TwoSlopeNorm(vmin=-10.0, vcenter=0.0, vmax=10.0)
    sc = ax2.scatter(
        dT, p_eval, c=dT, cmap="RdBu_r", norm=norm,
        s=68, edgecolor="#111111", linewidth=0.8, zorder=5
    )

    # Horizontal stems from 0 to dT
    for dt_i, p_i in zip(dT, p_eval):
        col = "#D64045" if dt_i >= 0 else "#2B6CB0"
        ax2.plot([0.0, dt_i], [p_i, p_i], color=col, lw=2.2, alpha=0.65, zorder=2)

    stats_text = (
        f"Benchmark vs. HASI (n = {res['n_points']})\n"
        f"Overall RMSE: {res['rmse_total_K']:.2f} K\n"
        f"Troposphere : {res['rmse_trop_K']:.2f} K ({res['bias_trop_K']:+.2f} K)\n"
        f"Stratosphere: {res['rmse_strat_K']:.2f} K ({res['bias_strat_K']:+.2f} K)\n"
        f"Max |ΔT|    : {res['max_abs_err_K']:.2f} K @ {res['z_max_err_km']:.0f} km"
    )
    ax2.text(
        0.04, 0.56, stats_text, transform=ax2.transAxes,
        fontsize=7.9, family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#888888", lw=0.9, alpha=0.94),
        zorder=8,
    )

    ax2.set_yscale("log")
    ax2.set_ylim(params_nom.p0_bar * 1.15, 1e-4)
    ax2.set_xlim(-12.0, 12.0)
    ax2.set_xlabel(r"Residual $\Delta T = T_{\mathrm{RCE}} - T_{\mathrm{HASI}}$ [K]")
    ax2.set_title("B. R&C Benchmark Residuals")

    # Right altitude axis on Panel B
    ax2_z = ax2.twinx()
    z_ticks = [0, 44, 100, 150, 200, 250, 300]
    p_at_z = np.interp(z_ticks, ds_nom["z"].values[::-1], ds_nom["pressure"].values[::-1])
    ax2_z.set_yscale("log")
    ax2_z.set_ylim(ax2.get_ylim())
    ax2_z.set_yticks(p_at_z)
    ax2_z.set_yticklabels([f"{zt}" for zt in z_ticks])
    ax2_z.set_ylabel("Altitude [km]")
    ax2_z.grid(False)

    out = OUT_DIR / "03_thermal_structure_and_hasi_residuals.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 4: Exact Optical Depth Structure & Radiative Weighting Functions
# ---------------------------------------------------------------------------
def make_fig4_optical_depth_and_weights() -> Path:
    params = TitanParams()
    ds = run_rce_model(params)

    p = ds["pressure"].values
    z = ds["z"].values
    tau_ir = ds["tau_ir"].values
    tau_sw1 = params.k1_haze * tau_ir
    tau_sw2 = params.k2_trop * tau_ir
    tau_ir_eff = params.D_diff * tau_ir

    # Exact weighting functions per unit ln(p): W(p) = -d(exp(-tau_eff))/d(ln p)
    # Note: for tau ~ p^n, -d(exp(-c*tau))/d(ln p) = n * c * tau * exp(-c*tau),
    # which peaks analytically at c * tau = 1 (optical depth unity).
    W_ir = params.n_tau * tau_ir_eff * np.exp(-tau_ir_eff)
    W_sw1 = params.n_tau * tau_sw1 * np.exp(-tau_sw1)
    W_sw2 = params.n_tau * tau_sw2 * np.exp(-tau_sw2)

    # Analytic unit-optical-depth levels (where each weighting function peaks)
    def _level_at_tau_eff(c: float) -> tuple[float, float]:
        tau_star = 1.0 / c
        p_star = params.p0_bar * (tau_star / params.tau0) ** (1.0 / params.n_tau)
        z_star = float(np.interp(np.log(p_star), np.log(p), z))
        return float(p_star), z_star

    p_sw1_1, z_sw1_1 = _level_at_tau_eff(params.k1_haze)
    p_ir_1, z_ir_1 = _level_at_tau_eff(params.D_diff)
    p_sw2_1, z_sw2_1 = _level_at_tau_eff(params.k2_trop)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.8), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.16)

    # --- Panel A: Optical Depth Profiles (Log-Log) ---
    ax1.plot(tau_sw1, p, color="#E76F51", lw=2.6, label=r"Upper Haze SW ($\tau_{\mathrm{SW},1} = k_1 \tau$, $k_1 = 120$)")
    ax1.plot(tau_ir_eff, p, color="#1D3557", lw=2.6, label=r"Effective Gray Thermal IR ($D \tau$, $D = 1.66$)")
    ax1.plot(tau_sw2, p, color="#2A9D8F", lw=2.6, label=r"Deep Window SW ($\tau_{\mathrm{SW},2} = k_2 \tau$, $k_2 = 0.20$)")

    ax1.axvline(1.0, color="#222222", ls="--", lw=1.3, alpha=0.75)
    ax1.text(1.18, 2.2e-4, r"$\tau_{\mathrm{eff}} = 1$" + "\n(unit optical depth)", fontsize=8.5, color="#222222")

    # Mark the three unit-optical-depth levels
    pts = [
        (p_sw1_1, z_sw1_1, "#E76F51", f"Haze SW τ=1\n{p_sw1_1*1e3:.1f} mbar ({z_sw1_1:.0f} km)", (12.0, 2.2e-3)),
        (p_ir_1, z_ir_1, "#1D3557", f"IR Photosphere\n{p_ir_1:.2f} bar ({z_ir_1:.0f} km)", (10.0, 0.14)),
        (p_sw2_1, z_sw2_1, "#2A9D8F", f"Deep SW τ=1\n{p_sw2_1:.2f} bar ({z_sw2_1:.0f} km)", (10.0, 0.85)),
    ]
    for p_pt, _, col, txt, xy_txt in pts:
        ax1.scatter([1.0], [p_pt], s=70, color=col, edgecolor="#111111", lw=1.0, zorder=7)
        ax1.annotate(
            txt,
            xy=(1.0, p_pt),
            xytext=xy_txt,
            fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=col, lw=1.0),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.3),
            zorder=8,
        )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(1e-3, 1e3)
    ax1.set_ylim(params.p0_bar * 1.15, 1e-4)
    ax1.set_xlabel(r"Effective Optical Depth $\tau_{\mathrm{eff}}(p)$")
    ax1.set_ylabel("Pressure [bar]")
    ax1.set_title("A. Why Titan Has Both Greenhouse & Anti-Greenhouse\n(Optical Depth Hierarchy: $\\tau_{\\mathrm{SW},1} \\gg D\\tau_{\\mathrm{IR}} > \\tau_{\\mathrm{SW},2}$)", pad=8)
    ax1.legend(loc="lower left", fontsize=8.2)

    # --- Panel B: Exact Radiative Weighting Functions ---
    ax2.fill_betweenx(p, 0.0, W_sw1 / np.max(W_sw1), color="#E76F51", alpha=0.30)
    ax2.plot(W_sw1 / np.max(W_sw1), p, color="#E76F51", lw=2.4, label="Haze SW Absorption ($W_{\\mathrm{SW},1}$)")

    ax2.fill_betweenx(p, 0.0, W_ir / np.max(W_ir), color="#1D3557", alpha=0.26)
    ax2.plot(W_ir / np.max(W_ir), p, color="#1D3557", lw=2.5, label="Gray Thermal IR Emission ($W_{\\mathrm{IR}}$)")

    ax2.fill_betweenx(p, 0.0, W_sw2 / np.max(W_sw2), color="#2A9D8F", alpha=0.28)
    ax2.plot(W_sw2 / np.max(W_sw2), p, color="#2A9D8F", lw=2.4, label="Deep SW Absorption ($W_{\\mathrm{SW},2}$)")

    # Peak markers & concise physical labels
    ax2.axhline(p_sw1_1, color="#E76F51", ls=":", lw=1.1, alpha=0.8)
    ax2.axhline(p_ir_1, color="#1D3557", ls=":", lw=1.1, alpha=0.8)
    ax2.axhline(p_sw2_1, color="#2A9D8F", ls=":", lw=1.1, alpha=0.8)

    ax2.text(0.46, 1.3e-3, f"Stratospheric solar\nheating peak (~{z_sw1_1:.0f} km)", fontsize=8.2, color="#B84327", fontweight="bold")
    ax2.text(0.42, 0.085, f"Thermal IR escapes\nto space (~{z_ir_1:.0f} km)", fontsize=8.2, color="#1D3557", fontweight="bold")
    ax2.text(0.30, 0.62, "Deep solar heating\nreaches near surface", fontsize=8.2, color="#1B7A6E", fontweight="bold")

    ax2.set_yscale("log")
    ax2.set_ylim(params.p0_bar * 1.15, 1e-4)
    ax2.set_xlim(0.0, 1.12)
    ax2.set_xlabel(r"Normalized Weighting Function $-d(e^{-\tau_{\mathrm{eff}}})/d\ln p$")
    ax2.set_ylabel("Pressure [bar]")
    ax2.set_title("B. Exact Radiative Weighting Functions\n(Where Sunlight Is Absorbed vs. Where IR Escapes)", pad=8)
    ax2.legend(loc="upper right", fontsize=8.2)

    # Far-right altitude axis
    ax2_z = ax2.twinx()
    z_ticks = [0, 31, 60, 120, 180, 250, 300]
    p_at_z = np.interp(z_ticks, z[::-1], p[::-1])
    ax2_z.set_yscale("log")
    ax2_z.set_ylim(ax2.get_ylim())
    ax2_z.set_yticks(p_at_z)
    ax2_z.set_yticklabels([f"{zt}" for zt in z_ticks])
    ax2_z.set_ylabel("Altitude [km]")
    ax2_z.grid(False)

    out = OUT_DIR / "04_optical_depth_and_weighting_functions.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    _apply_style()
    paths = [
        make_fig1_greenhouse_regime(),
        make_fig2_energy_budget(),
        make_fig3_thermal_and_residuals(),
        make_fig4_optical_depth_and_weights(),
    ]
    for path in paths:
        print(f"Generated: {path}")


if __name__ == "__main__":
    main()
