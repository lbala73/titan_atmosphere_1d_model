"""
Generate Publication-Style Explanatory Figures for the Titan 1D RCE Model
=======================================================================
Creates four PSJ / Icarus-styled diagnostic figures in `figures/`:
  1. figures/01_greenhouse_antigreenhouse_regime.png
  2. figures/02_solar_deposition_and_energy_budget.png
  3. figures/03_thermal_structure_and_hasi_residuals.png
  4. figures/04_optical_depth_and_weighting_functions.png

Run:
    python generate_figures.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import TwoSlopeNorm

import plot_style as ps
from titan_RT import (
    TitanParams,
    compute_hasi_residuals,
    get_huygens_hasi_profile,
    run_rce_model,
)

OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(exist_ok=True)
WHITE_HALO = [pe.withStroke(linewidth=2.8, foreground="white", alpha=0.92)]
DARK_PLATE = dict(boxstyle="square,pad=0.28", fc="#160f29", ec="none", alpha=0.68)


# ---------------------------------------------------------------------------
# Figure 1: Greenhouse vs. Anti-Greenhouse 2D Climate Regime Map
# ---------------------------------------------------------------------------
def make_fig1_greenhouse_regime(pal: dict[str, str]) -> Path:
    params_nom = TitanParams()
    T_eff = params_nom.T_eff

    tau0_vals = np.linspace(0.5, 9.0, 55)
    f1_vals = np.linspace(0.0, 0.85, 50)
    T_surf_grid = np.zeros((len(f1_vals), len(tau0_vals)))

    for i, f1 in enumerate(f1_vals):
        for j, tau0 in enumerate(tau0_vals):
            ds = run_rce_model(TitanParams(tau0=float(tau0), f1_haze=float(f1)), n_levels=140)
            T_surf_grid[i, j] = ds.attrs["T_surface_K"]

    fig, ax = plt.subplots(figsize=(8.6, 5.8), layout="constrained")

    cf = ax.contourf(
        tau0_vals, f1_vals, T_surf_grid,
        levels=np.linspace(72, 126, 28), cmap="magma", extend="both",
    )

    # Crisp labeled isotherms
    iso_levels = [76, 80, 86, 90, 94, 100, 106, 112, 118]
    cs = ax.contour(
        tau0_vals, f1_vals, T_surf_grid, levels=iso_levels,
        colors="white", linewidths=0.8, alpha=0.80,
    )
    ax.clabel(cs, fmt="%d K", fontsize=8.5, inline=True, inline_spacing=4)

    # T_surf = T_eff zero-net-forcing boundary
    cs_eff = ax.contour(
        tau0_vals, f1_vals, T_surf_grid, levels=[T_eff],
        colors="#88CCEE", linewidths=1.9, linestyles="--",
    )
    ax.clabel(cs_eff, fmt=rf"$T_{{\mathrm{{eff}}}} = {T_eff:.1f}\,\mathrm{{K}}$", fontsize=9.0, inline=True)

    # Benchmark & no-upper-haze sensitivity point
    ds_nom = run_rce_model(params_nom)
    T_nom = ds_nom.attrs["T_surface_K"]
    ds_nohaze = run_rce_model(TitanParams(f1_haze=0.0))
    T_nohaze = ds_nohaze.attrs["T_surface_K"]

    ax.scatter(
        [params_nom.tau0], [params_nom.f1_haze],
        s=170, marker="*", color="#FDE725", edgecolor="#111111", linewidth=0.9, zorder=8,
    )
    ax.annotate(
        f"R&C (2012) benchmark\n"
        rf"$\tau_0 = {params_nom.tau0:.1f},\ f_1 = {params_nom.f1_haze:.2f}$"
        f"\n" + rf"$T_{{\mathrm{{surf}}}} = {T_nom:.1f}\,\mathrm{{K}}$",
        xy=(params_nom.tau0 + 0.05, params_nom.f1_haze + 0.02),
        xytext=(5.55, 0.72),
        color="white",
        fontsize=9.0,
        bbox=DARK_PLATE,
        arrowprops=dict(arrowstyle="->", color="white", lw=1.2),
        zorder=9,
    )

    ax.scatter(
        [params_nom.tau0], [0.0],
        s=55, marker="o", color="#88CCEE", edgecolor="#111111", linewidth=0.9, zorder=8, clip_on=False,
    )
    ax.annotate(
        "",
        xy=(params_nom.tau0, 0.03),
        xytext=(params_nom.tau0, params_nom.f1_haze - 0.03),
        arrowprops=dict(arrowstyle="<->", color="#88CCEE", lw=1.6),
        zorder=7,
    )
    ax.text(
        params_nom.tau0 + 0.22, 0.27,
        rf"$f_1 \to 0$ (fixed $A, \tau_0$)" + "\n"
        + rf"$\Delta T_{{\mathrm{{surf}}}} = +{T_nohaze - T_nom:.1f}\,\mathrm{{K}}$" + "\n"
        + rf"($T_{{\mathrm{{surf}}}} = {T_nohaze:.1f}\,\mathrm{{K}}$)",
        color="white",
        fontsize=8.8,
        bbox=DARK_PLATE,
        zorder=9,
    )

    # Plain regime labels (clean dark plate on dark contours, crisp ink on bright region)
    ax.text(
        0.68, 0.56,
        "Net anti-greenhouse\n" + r"($T_{\mathrm{surf}} < T_{\mathrm{eff}}$)",
        color="#E0F2FE", fontsize=9.0, style="italic", bbox=DARK_PLATE, zorder=9,
    )
    ax.text(
        8.75, 0.05,
        "Greenhouse-dominated\n" + r"($T_{\mathrm{surf}} > T_{\mathrm{eff}}$)",
        color="#1A0E0A", fontsize=9.2, style="italic", ha="right",
    )

    cbar = fig.colorbar(cf, ax=ax, pad=0.02)
    cbar.set_label(r"Equilibrium Surface Temperature $T_{\mathrm{surf}}$ (K)")
    cbar.ax.tick_params(direction="in")

    ax.set_xlim(0.5, 9.0)
    ax.set_ylim(0.0, 0.85)
    ax.set_xlabel(r"Total Grey Thermal-IR Optical Depth $\tau_0$")
    ax.set_ylabel(r"Upper-Haze Shortwave Absorption Fraction $f_1$")
    ax.set_title(
        r"Titan Equilibrium Surface Temperature $T_{\mathrm{surf}}(\tau_0, f_1)$"
        + r"  ($A = 0.304,\ T_{\mathrm{eff}} = 82.3\,\mathrm{K}$)",
        pad=8,
    )

    out = OUT_DIR / "01_greenhouse_antigreenhouse_regime.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: Solar Deposition & Vertical Energy Budget
# ---------------------------------------------------------------------------
def make_fig2_energy_budget(pal: dict[str, str]) -> Path:
    params = TitanParams()
    ds = run_rce_model(params)

    z = ds["z"].values
    p = ds["pressure"].values
    F_inc_mean = 0.25 * params.S_titan
    F_sw_trop = ds["F_sw_trop"].values
    F_sw_tot = ds["F_sw"].values
    F_lw_up = ds["F_lw_up"].values
    F_lw_dn = ds["F_lw_dn"].values
    F_lw_net = ds["F_lw_net"].values
    F_conv = ds["F_conv"].values
    p_rc = ds.attrs["p_rc_bar"]
    z_rc = float(np.interp(np.log(p_rc), np.log(p), z))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.2), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.22)

    # --- Panel (a): Two-Channel Solar Attenuation ---
    ax1.fill_betweenx(z, 0, F_sw_trop, color=pal["secondary"], alpha=0.22, lw=0,
                      label=r"Lower channel ($F_2,\ k_2 = 0.20$)")
    ax1.fill_betweenx(z, F_sw_trop, F_sw_tot, color=pal["alert"], alpha=0.25, lw=0,
                      label=r"Upper-haze channel ($F_1,\ k_1 = 120$)")
    ax1.plot(F_sw_trop, z, color=pal["secondary"], lw=1.5, ls="--")
    ax1.plot(F_sw_tot, z, color=pal["primary"], lw=2.1,
             label=r"Total downward solar flux ($F_{\mathrm{SW}}$)")

    ax1.axhline(44.0, color=pal["muted"], ls=":", lw=1.0)
    ax1.text(2.68, 48.0, "HASI tropopause (~44 km)", ha="right", fontsize=8.8, color=pal["muted"])

    ax1.annotate(
        r"Stratospheric haze absorbs ~58% of $F_{\mathrm{abs}}$" + "\nabove ~60 km",
        xy=(2.20, 128), xytext=(1.12, 178),
        fontsize=8.8, color=pal["ink"],
        arrowprops=dict(arrowstyle="->", color=pal["ink"], lw=1.0),
    )

    surf_pct = 100.0 * F_sw_tot[-1] / F_inc_mean
    ax1.scatter([F_sw_tot[-1]], [0.0], s=48, color=pal["primary"], edgecolor="#111111", zorder=6, clip_on=False)
    ax1.annotate(
        rf"Surface: {F_sw_tot[-1]:.2f} W m$^{{-2}}$" + f"\n({surf_pct:.1f}% of incident; DISR ~10%)",
        xy=(F_sw_tot[-1], 2.0), xytext=(1.10, 14.0),
        fontsize=8.8, color=pal["ink"],
        arrowprops=dict(arrowstyle="->", color=pal["ink"], lw=1.0),
    )

    ax1.set_xlim(0.0, 2.75)
    ax1.set_ylim(0.0, 280.0)
    ax1.set_xlabel(r"Downward Solar Flux (W m$^{-2}$)")
    ax1.set_ylabel("Altitude (km)")
    ax1.set_title("(a) Two-Channel Shortwave Attenuation", loc="left", pad=7)
    ax1.legend(loc="upper left", fontsize=8.6)

    ax1_p = ax1.twinx()
    p_ticks = [1.5, 0.5, 0.1, 0.01, 0.001]
    z_at_p = np.interp(np.log(p_ticks), np.log(p), z)
    ax1_p.set_ylim(ax1.get_ylim())
    ax1_p.set_yticks(z_at_p)
    ax1_p.set_yticklabels([f"{pt:g}" for pt in p_ticks])
    ax1_p.set_ylabel("Pressure (bar)")
    ax1_p.tick_params(direction="in", which="both")
    ax1_p.minorticks_off()

    # --- Panel (b): Thermal IR & Convective Flux Balance ---
    ax2.plot(F_lw_up, p, color=pal["alert"], lw=1.7, ls="--",
             label=r"Upwelling thermal IR ($F_{\mathrm{LW}}^+$)")
    ax2.plot(F_lw_dn, p, color=pal["secondary"], lw=1.7, ls=":",
             label=r"Downwelling thermal IR ($F_{\mathrm{LW}}^-$)")
    ax2.plot(F_lw_net, p, color=pal["primary"], lw=2.1,
             label=r"Net thermal IR ($F_{\mathrm{LW,net}}$)")
    ax2.plot(F_sw_tot, p, color="#DDAA33", lw=1.8, ls="-.",
             label=r"Net downward solar ($F_{\mathrm{SW}}$)")
    ax2.fill_betweenx(p, 0, F_conv, color=pal["accent"], alpha=0.22, lw=0,
                      label=r"Convective flux ($F_{\mathrm{conv}}$)")
    ax2.plot(F_conv, p, color=pal["accent"], lw=1.7)

    ax2.axhline(p_rc, color=pal["accent"], ls="--", lw=1.1, alpha=0.85)
    ax2.annotate(
        rf"Radiative–convective boundary" + "\n"
        + rf"$p_{{\mathrm{{rc}}}} = {p_rc:.2f}$ bar ($z \approx {z_rc:.1f}$ km)",
        xy=(1.45, p_rc), xytext=(2.68, 0.20),
        fontsize=8.8, color="#6b1d5e", path_effects=WHITE_HALO,
        arrowprops=dict(arrowstyle="->", color="#6b1d5e", lw=1.1),
    )

    ax2.set_yscale("log")
    ax2.set_ylim(params.p0_bar * 1.15, 1e-4)
    ax2.set_xlim(0.0, max(5.2, float(np.max(F_lw_up)) + 0.4))
    ax2.set_xlabel(r"Radiative and Convective Flux (W m$^{-2}$)")
    ax2.set_ylabel("Pressure (bar)")
    ax2.set_title("(b) Thermal-IR and Convective Flux Balance", loc="left", pad=7)
    ax2.legend(loc="upper right", fontsize=8.6)

    out = OUT_DIR / "02_solar_deposition_and_energy_budget.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: Haze Inversion Sweep vs. Huygens HASI + Diverging Residuals
# ---------------------------------------------------------------------------
def make_fig3_thermal_and_residuals(pal: dict[str, str]) -> Path:
    params_nom = TitanParams()
    ds_nom = run_rce_model(params_nom)
    ds_hasi = get_huygens_hasi_profile()
    res = compute_hasi_residuals(ds_nom, ds_hasi)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 5.6), gridspec_kw={"width_ratios": [1.75, 1.0]}, layout="constrained"
    )

    # Subtle reference horizons instead of loud pastel bands
    ax1.axhline(0.115, color=pal["muted"], ls=":", lw=0.85, alpha=0.8)
    ax1.axhline(2.6e-4, color=pal["muted"], ls=":", lw=0.85, alpha=0.8)

    f1_sweep = [0.0, 0.15, 0.30, 0.45, params_nom.f1_haze, 0.75]
    sweep_colors = ["#88CCEE", "#44AA99", "#999933", "#DDCC77", pal["primary"], pal["alert"]]

    for f1, col in zip(f1_sweep, sweep_colors):
        ds_s = run_rce_model(TitanParams(f1_haze=float(f1)))
        is_nom = abs(f1 - params_nom.f1_haze) < 1e-6
        label = rf"R&C benchmark ($f_1 = {f1:.2f}$)" if is_nom else rf"$f_1 = {f1:.2f}$"
        ax1.plot(
            ds_s["T"].values, ds_s["pressure"].values,
            color=col, lw=2.3 if is_nom else 1.4,
            alpha=1.0 if is_nom else 0.85, label=label, zorder=5 if is_nom else 3,
        )

    ax1.plot(
        ds_hasi["T_hasi"].values, ds_hasi["pressure"].values,
        "o-", color="#111111", lw=1.4, ms=4.2, mfc="white", mew=1.2,
        label=r"Huygens HASI (10$^\circ$S)", zorder=7,
    )

    # Clean typographic layer labels
    ax1.text(58, 0.85, "Troposphere", ha="left", fontsize=8.8, color=pal["muted"], style="italic")
    ax1.text(198, 0.015, "Stratosphere\n(haze inversion)", ha="right", fontsize=8.8, color=pal["muted"], style="italic")
    ax1.text(58, 1.45e-4, "Lower mesosphere", ha="left", fontsize=8.4, color=pal["muted"], style="italic")

    ax1.annotate(
        "HASI stratopause (186 K, 250 km)\nnot reproduced by 2-channel grey model",
        xy=(186.0, 2.6e-4), xytext=(60, 4.2e-4),
        fontsize=8.3, color=pal["ink"],
        arrowprops=dict(arrowstyle="->", color=pal["ink"], lw=0.9),
        zorder=8,
    )
    ax1.annotate(
        "Tropopause\nHASI: 70.4 K (44 km)\nRCE: 71.1 K (57 km)",
        xy=(70.43, 0.115), xytext=(116, 0.17),
        fontsize=8.3, color=pal["ink"],
        arrowprops=dict(arrowstyle="->", color=pal["ink"], lw=0.9),
        zorder=8,
    )

    ax1.set_yscale("log")
    ax1.set_ylim(params_nom.p0_bar * 1.15, 1e-4)
    ax1.set_xlim(55, 202)
    ax1.set_xlabel("Temperature (K)")
    ax1.set_ylabel("Pressure (bar)")
    ax1.set_title(r"(a) Stratospheric Inversion ($f_1$ Sweep)", loc="left", pad=7)
    ax1.legend(loc="lower right", fontsize=8.4)

    # --- Panel (b): Diverging Residuals ---
    dT = res["delta_T_K"]
    p_eval = res["p_bar"]

    ax2.axvline(0.0, color="#111111", lw=0.9)
    ax2.plot(dT, p_eval, color="#444444", lw=1.1, zorder=3)
    norm = TwoSlopeNorm(vmin=-10.0, vcenter=0.0, vmax=10.0)
    ax2.scatter(
        dT, p_eval, c=dT, cmap="RdBu_r", norm=norm,
        s=52, edgecolor="#111111", linewidth=0.7, zorder=5,
    )
    for dt_i, p_i in zip(dT, p_eval):
        col = "#b2182b" if dt_i >= 0 else "#2166ac"
        ax2.plot([0.0, dt_i], [p_i, p_i], color=col, lw=1.7, alpha=0.65, zorder=2)

    stats_text = (
        f"RCE vs. HASI ($n = {res['n_points']}$)\n"
        f"Total RMSE: {res['rmse_total_K']:.2f} K\n"
        f"Trop.: {res['rmse_trop_K']:.2f} K ({res['bias_trop_K']:+.2f} K)\n"
        f"Strat.: {res['rmse_strat_K']:.2f} K ({res['bias_strat_K']:+.2f} K)\n"
        f"Max $|\\Delta T|$: {res['max_abs_err_K']:.2f} K ({res['z_max_err_km']:.0f} km)"
    )
    ax2.text(
        0.05, 0.56, stats_text, transform=ax2.transAxes, fontsize=8.3,
        bbox=dict(boxstyle="square,pad=0.35", fc="white", ec="#444444", lw=0.6, alpha=0.95),
        zorder=8,
    )

    ax2.set_yscale("log")
    ax2.set_ylim(params_nom.p0_bar * 1.15, 1e-4)
    ax2.set_xlim(-12.0, 12.0)
    ax2.set_xlabel(r"Residual $\Delta T = T_{\mathrm{RCE}} - T_{\mathrm{HASI}}$ (K)")
    ax2.set_title("(b) Benchmark Residuals", loc="left", pad=7)

    ax2_z = ax2.twinx()
    z_ticks = [0, 44, 100, 150, 200, 250, 300]
    p_at_z = np.interp(z_ticks, ds_nom["z"].values[::-1], ds_nom["pressure"].values[::-1])
    ax2_z.set_yscale("log")
    ax2_z.set_ylim(ax2.get_ylim())
    ax2_z.set_yticks(p_at_z)
    ax2_z.set_yticklabels([f"{zt}" for zt in z_ticks])
    ax2_z.set_ylabel("Altitude (km)")
    ax2_z.tick_params(direction="in", which="both")
    ax2_z.minorticks_off()

    out = OUT_DIR / "03_thermal_structure_and_hasi_residuals.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 4: Exact Optical Depth Structure & Radiative Weighting Functions
# ---------------------------------------------------------------------------
def make_fig4_optical_depth_and_weights(pal: dict[str, str]) -> Path:
    params = TitanParams()
    ds = run_rce_model(params)

    p = ds["pressure"].values
    z = ds["z"].values
    tau_ir = ds["tau_ir"].values
    tau_sw1 = params.k1_haze * tau_ir
    tau_sw2 = params.k2_trop * tau_ir
    tau_ir_eff = params.D_diff * tau_ir

    W_ir = params.n_tau * tau_ir_eff * np.exp(-tau_ir_eff)
    W_sw1 = params.n_tau * tau_sw1 * np.exp(-tau_sw1)
    W_sw2 = params.n_tau * tau_sw2 * np.exp(-tau_sw2)

    def _level_at_tau_eff(c: float) -> tuple[float, float]:
        tau_star = 1.0 / c
        p_star = params.p0_bar * (tau_star / params.tau0) ** (1.0 / params.n_tau)
        z_star = float(np.interp(np.log(p_star), np.log(p), z))
        return float(p_star), z_star

    p_sw1_1, z_sw1_1 = _level_at_tau_eff(params.k1_haze)
    p_ir_1, z_ir_1 = _level_at_tau_eff(params.D_diff)
    p_sw2_1, z_sw2_1 = _level_at_tau_eff(params.k2_trop)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.2), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.20)

    c_sw1, c_ir, c_sw2 = pal["alert"], pal["primary"], pal["secondary"]
    # Darkened high-contrast text inks matched to each curve hue
    t_sw1, t_ir, t_sw2 = "#8b1e2d", "#1d145c", "#0f5c52"

    # --- Panel (a): Effective Optical Depth ---
    ax1.plot(tau_sw1, p, color=c_sw1, lw=2.0, label=r"Upper-haze SW ($k_1 \tau,\ k_1 = 120$)")
    ax1.plot(tau_ir_eff, p, color=c_ir, lw=2.1, label=r"Grey thermal IR ($D \tau,\ D = 1.66$)")
    ax1.plot(tau_sw2, p, color=c_sw2, lw=2.0, label=r"Lower-window SW ($k_2 \tau,\ k_2 = 0.20$)")

    ax1.axvline(1.0, color="#111111", ls="--", lw=1.0, alpha=0.75)
    ax1.text(1.25, 2.2e-4, r"$\tau_{\mathrm{eff}} = 1$", fontsize=9.0, color="#111111")

    pts = [
        (p_sw1_1, c_sw1, t_sw1, f"Haze SW\n({p_sw1_1*1e3:.1f} mbar, {z_sw1_1:.0f} km)", (14.0, 2.2e-3)),
        (p_ir_1, c_ir, t_ir, f"IR photosphere\n({p_ir_1:.2f} bar, {z_ir_1:.0f} km)", (16.0, 0.095)),
        (p_sw2_1, c_sw2, t_sw2, f"Deep SW\n({p_sw2_1:.2f} bar, {z_sw2_1:.0f} km)", (16.0, 0.72)),
    ]
    for p_pt, col, tcol, txt, xy_txt in pts:
        ax1.scatter([1.0], [p_pt], s=48, color=col, edgecolor="#111111", lw=0.8, zorder=7)
        ax1.annotate(
            txt, xy=(1.0, p_pt), xytext=xy_txt,
            fontsize=8.6, color=tcol, path_effects=WHITE_HALO,
            arrowprops=dict(arrowstyle="->", color=tcol, lw=1.1),
            zorder=8,
        )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(1e-3, 1e3)
    ax1.set_ylim(params.p0_bar * 1.15, 1e-4)
    ax1.set_xlabel(r"Effective Optical Depth $\tau_{\mathrm{eff}}(p)$")
    ax1.set_ylabel("Pressure (bar)")
    ax1.set_title(r"(a) Optical Depth Hierarchy ($\tau_{\mathrm{SW},1} \gg D\tau_{\mathrm{IR}} > \tau_{\mathrm{SW},2}$)", loc="left", pad=7)
    ax1.legend(loc="lower left", fontsize=8.5)

    # --- Panel (b): Normalized Radiative Weighting Functions ---
    ax2.fill_betweenx(p, 0.0, W_sw1 / np.max(W_sw1), color=c_sw1, alpha=0.22, lw=0)
    ax2.plot(W_sw1 / np.max(W_sw1), p, color=c_sw1, lw=2.0, label=r"Haze SW absorption ($W_{\mathrm{SW},1}$)")

    ax2.fill_betweenx(p, 0.0, W_ir / np.max(W_ir), color=c_ir, alpha=0.18, lw=0)
    ax2.plot(W_ir / np.max(W_ir), p, color=c_ir, lw=2.1, label=r"Thermal-IR emission ($W_{\mathrm{IR}}$)")

    ax2.fill_betweenx(p, 0.0, W_sw2 / np.max(W_sw2), color=c_sw2, alpha=0.22, lw=0)
    ax2.plot(W_sw2 / np.max(W_sw2), p, color=c_sw2, lw=2.0, label=r"Deep SW absorption ($W_{\mathrm{SW},2}$)")

    ax2.axhline(p_sw1_1, color=c_sw1, ls=":", lw=0.9, alpha=0.75)
    ax2.axhline(p_ir_1, color=c_ir, ls=":", lw=0.9, alpha=0.75)
    ax2.axhline(p_sw2_1, color=c_sw2, ls=":", lw=0.9, alpha=0.75)

    ax2.text(0.46, 1.4e-3, f"Stratospheric solar\nheating (~{z_sw1_1:.0f} km)",
             fontsize=8.6, color=t_sw1, path_effects=WHITE_HALO, zorder=8)
    ax2.text(0.44, 0.085, f"Thermal-IR emission\nto space (~{z_ir_1:.0f} km)",
             fontsize=8.6, color=t_ir, path_effects=WHITE_HALO, zorder=8)
    ax2.text(0.05, 0.62, "Near-surface\nsolar heating",
             fontsize=8.6, color=t_sw2, path_effects=WHITE_HALO, zorder=8)

    ax2.set_yscale("log")
    ax2.set_ylim(params.p0_bar * 1.15, 1e-4)
    ax2.set_xlim(0.0, 1.12)
    ax2.set_xlabel(r"Normalized Weighting Function $-d(e^{-\tau_{\mathrm{eff}}})/d\ln p$")
    ax2.set_ylabel("Pressure (bar)")
    ax2.set_title("(b) Normalized Radiative Weighting Functions", loc="left", pad=7)
    ax2.legend(loc="upper right", fontsize=8.5)

    ax2_z = ax2.twinx()
    z_ticks = [0, 31, 60, 120, 180, 250, 300]
    p_at_z = np.interp(z_ticks, z[::-1], p[::-1])
    ax2_z.set_yscale("log")
    ax2_z.set_ylim(ax2.get_ylim())
    ax2_z.set_yticks(p_at_z)
    ax2_z.set_yticklabels([f"{zt}" for zt in z_ticks])
    ax2_z.set_ylabel("Altitude (km)")
    ax2_z.tick_params(direction="in", which="both")
    ax2_z.minorticks_off()

    out = OUT_DIR / "04_optical_depth_and_weighting_functions.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    pal = ps.apply_style("psj", context="paper")
    paths = [
        make_fig1_greenhouse_regime(pal),
        make_fig2_energy_budget(pal),
        make_fig3_thermal_and_residuals(pal),
        make_fig4_optical_depth_and_weights(pal),
    ]
    for path in paths:
        print(f"Generated: {path}")


if __name__ == "__main__":
    main()
