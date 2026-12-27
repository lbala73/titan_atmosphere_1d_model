"""
Generate a PSJ / Icarus-styled, code-exact schematic of the 1D spectrally resolved
polar radiative column model and its 90-day darkness cooling bound at 300 km.

Outputs:
    figures/07_1d_column_radiative_schematic.png
"""

import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch
import numpy as np

WHITE_HALO = [pe.withStroke(linewidth=3.0, foreground="white", alpha=0.95)]

import cloud_onset as co
import convergence_repeat as cr
import hindcast as hc
import plot_style as ps

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures" / "07_1d_column_radiative_schematic.png"
CACHE_8GAS = HERE / "data" / "step3_columns_high.pkl"
CACHE_4GAS = HERE / "data" / "darkness_preview_columns.pkl"

DAY, N_DAYS, DT = 86400.0, 90, 0.25


def compute_curves():
    """Integrate the exact cached columns and return T(300 km, t) for the 4 allowed haze cases."""
    atm, T0 = cr.atmosphere(p_bot=100.0)
    if CACHE_8GAS.exists():
        cols = pickle.loads(CACHE_8GAS.read_bytes())
        gas_label = r"8 gases (4 baseline + $\mathrm{CO_2, C_2H_4, C_4H_2, HC_3N}$)"
    else:
        cols = pickle.loads(CACHE_4GAS.read_bytes())
        gas_label = r"4 baseline gases ($\mathrm{CH_4, C_2H_2, C_2H_6, HCN}$)"

    names = ["linear x0.3", "flat x0.3", "flat x0.1", "linear x1"]
    days = np.arange(0.0, N_DAYS + DT / 2, DT)
    curves = {}
    tsat_h_90, tsat_y_90 = [], []
    gaps_49, gaps_90 = [], []
    i49 = int(round(49 / DT))
    for name, col in zip(names, cols[:4]):
        _, Tt = col.integrate(T0, N_DAYS * DAY, DT * DAY)
        T300 = np.empty(len(days))
        p300 = np.empty(len(days))
        for k in range(len(days)):
            T300[k], p300[k] = hc.at_300_km(atm, Tt[k])
        curves[name] = (T300, p300)
        for idx, bucket in ((i49, gaps_49), (-1, gaps_90)):
            q_i = float(np.exp(np.interp(np.log(p300[idx]), np.log(atm.p_mid), np.log(atm.vmr["HCN"]))))
            th = float(co.saturation_temperature(p300[idx], q_i))
            ty = float(co.saturation_temperature(p300[idx], q_i, "yu2023"))
            bucket.extend([T300[idx] - th, T300[idx] - ty])
            if idx == -1:
                tsat_h_90.append(th)
                tsat_y_90.append(ty)

    landmarks = {}
    for p_mbar in (100.0, 10.0, 1.0, 0.055, 1e-3):
        z_km = float(np.interp(np.log(p_mbar), np.log(atm.p_edges_mbar), atm.z_edges_km))
        t_k = float(np.interp(np.log(p_mbar), np.log(atm.p_mid), T0))
        landmarks[p_mbar] = (z_km, t_k)

    return (
        atm, T0, days, curves, gas_label,
        (min(tsat_h_90), max(tsat_y_90)), landmarks,
        (min(gaps_49), max(gaps_49)), (min(gaps_90), max(gaps_90)),
    )


def draw_panel_a(ax, landmarks, pal):
    """Panel (a): Minimalist PSJ-style 1D polar column schematic (zero pastel cards)."""
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 10.5)
    ax.axis("off")
    ax.set_title("(a) 1D Spectrally Resolved Polar Column", loc="left", pad=8)

    x0, w = 2.0, 2.95
    y_bot, y_top = 0.9, 8.6
    h_col = y_top - y_bot

    def p_to_y(p_mbar):
        frac = (2.0 - np.log10(p_mbar)) / 5.0
        return y_bot + frac * h_col

    # Restrained vertical grey-blue atmospheric shading
    grad = np.linspace(0, 1, 200)[:, None]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "psj_col", ["#e5ecf2", "#eef2f6", "#d9e2ec", "#9fb3c8", "#334e68"]
    )
    ax.imshow(grad, aspect="auto", cmap=cmap, origin="lower",
              extent=[x0, x0 + w, y_bot, y_top], alpha=0.85, zorder=1)

    # Crisp square 0.9 pt black frame
    ax.add_patch(mpatches.Rectangle((x0, y_bot), w, h_col,
                                    linewidth=1.1, edgecolor="#111111", facecolor="none", zorder=5))

    # Subtle 50-layer horizontal grid lines
    for i in range(1, 50):
        yi = y_bot + (i / 50.0) * h_col
        ax.plot([x0, x0 + w], [yi, yi], color="#111111", lw=0.25, alpha=0.18, zorder=2)

    # 300 km cloud-level highlight band (clean square hairline)
    y_300 = p_to_y(0.0551)
    ax.add_patch(mpatches.Rectangle((x0, y_300 - 0.30), w, 0.60,
                                    facecolor="white", edgecolor=pal["primary"],
                                    lw=1.3, alpha=0.92, zorder=4))
    ax.text(x0 + w / 2, y_300 + 0.08, "300 km cloud level", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color=pal["primary"], zorder=6)
    ax.text(x0 + w / 2, y_300 - 0.16, "Start: 169.5 K (0.055 mbar)", ha="center", va="center",
            fontsize=8.0, color="#222222", zorder=6)

    # 100 mbar tropopause floor
    ax.add_patch(mpatches.Rectangle((x0, y_bot), w, 0.36,
                                    facecolor="#f8fafc", edgecolor="#111111",
                                    lw=0.8, alpha=0.95, zorder=4))
    ax.text(x0 + w / 2, y_bot + 0.18, "100 mbar floor (~70 K tropopause)",
            ha="center", va="center", fontsize=7.8, color="#111111", zorder=6)

    # Left pressure + exact altitude ticks
    ticks = [
        (1e-3, rf"$10^{{-3}}$ mbar (~{landmarks[1e-3][0]:.0f} km)"),
        (0.055, "0.055 mbar (300 km)"),
        (1.0, f"1 mbar (~{landmarks[1.0][0]:.0f} km)"),
        (10.0, f"10 mbar (~{landmarks[10.0][0]:.0f} km)"),
        (100.0, f"100 mbar (~{landmarks[100.0][0]:.0f} km)"),
    ]
    for p_val, lbl in ticks:
        y = p_to_y(p_val)
        ax.plot([x0 - 0.12, x0], [y, y], color="#111111", lw=0.9, zorder=6)
        ax.text(x0 - 0.20, y, lbl, ha="right", va="center", fontsize=8.3,
                color="#111111", fontweight="bold" if p_val == 0.055 else "normal")

    # Outgoing thermal-IR arrows to space
    dark_red, dark_teal = "#8b1e2d", "#0f5c52"
    for dx in (0.65, 1.475, 2.30):
        ax.add_patch(FancyArrowPatch((x0 + dx, y_top + 0.06), (x0 + dx, y_top + 0.98),
                                     arrowstyle="-|>", mutation_scale=12, lw=1.4,
                                     color=dark_red, zorder=6))
    ax.text(x0 + w / 2, y_top + 1.24, "Outgoing thermal IR to space", ha="center", va="bottom",
            fontsize=9.2, fontweight="bold", color=dark_red)
    ax.text(x0 + w / 2, y_top + 0.98, r"$10\text{–}1510\ \mathrm{cm}^{-1}$ ($75 \times 20\ \mathrm{cm}^{-1}$ bins)",
            ha="center", va="bottom", fontsize=8.0, color="#222222")

    # Internal layer-to-layer IR exchange arrows
    for y_a, y_b in [(p_to_y(0.40), y_300 - 0.34), (y_300 + 0.34, p_to_y(0.004))]:
        ax.add_patch(FancyArrowPatch((x0 + 0.42, y_a), (x0 + 0.42, y_b),
                                     arrowstyle="<->", mutation_scale=10, lw=1.1,
                                     color="#111111", zorder=6))
    ax.text(x0 + 0.58, p_to_y(0.28), "Layer-to-layer\nIR exchange", fontsize=7.9,
            color="#111111", va="center", zorder=6)

    # Clean, unboxed editorial specification blocks on the right (thin left accent rule only)
    sections = [
        (7.95, pal["primary"], "Conservative Cold Bound",
         "• Insolation = 0 (300 km remained sunlit)\n"
         "• Subsidence = 0 (no adiabatic warming)\n"
         r"• Fixed Feb 2012 profiles ($81.5^\circ$S / $78.5^\circ$S)"),
        (5.45, dark_teal, "Line-by-Line Opacity (HITRAN)",
         r"• 4 baseline: $\mathrm{CH_4,\ C_2H_2,\ C_2H_6,\ HCN}$" + "\n"
         r"• 4 minor: $\mathrm{CO_2,\ C_2H_4,\ C_4H_2,\ HC_3N}$" + "\n"
         r"• Polar haze calibrated to Teanby (2017)" + "\n"
         r"• Trace gases condensed below 30 mbar"),
        (2.65, "#444444", "Numerical & Hydrostatic Setup",
         r"• 50 log-$p$ layers, 4-angle quadrature" + "\n"
         r"• Implicit Euler ($\Delta t = 0.25$ d), $z(p, t)$ tracked" + "\n"
         r"• 7 convergence tests pass within $< 0.4$ K" + "\n"
         r"• 100 mbar floor removes 132 K warm bias"),
    ]
    for y_top_s, rule_col, heading, body in sections:
        ax.plot([5.35, 5.35], [y_top_s - 1.55, y_top_s + 0.25], color=rule_col, lw=1.8)
        ax.text(5.55, y_top_s + 0.25, heading, fontsize=9.2, fontweight="bold",
                color=rule_col, va="top")
        ax.text(5.55, y_top_s - 0.14, body, fontsize=8.3, color="#222222",
                va="top", linespacing=1.38)

    ax.text(x0 + w / 2, 0.26, "Initial state: 19 Feb 2012 Cassini/CIRS\n(Vinatier et al. 2015; Mathé et al. 2020)",
            ha="center", va="center", fontsize=8.0, color=pal["muted"], style="italic")


def draw_panel_b(ax, days, curves, gas_label, tsat_band, gap49, gap90, pal):
    """Panel (b): PSJ-styled exact 90-day darkness bound at 300 km."""
    ax.set_title("(b) 90-Day Darkness Bound at 300 km", loc="left", pad=8)

    T_all = np.vstack([curves[k][0] for k in curves])
    T_min = T_all.min(axis=0)
    T_max = T_all.max(axis=0)
    T_mid = curves["flat x0.3"][0]
    i49 = int(round(49 / DT))

    ax.fill_between(days, T_min, T_max, color=pal["fill"], alpha=0.22, lw=0)
    ax.plot(days, T_max, color=pal["muted"], lw=1.1, ls="--", label=r"Thinnest allowed (flat $\times 0.1$)")
    ax.plot(days, T_mid, color=pal["primary"], lw=2.0, label=r"Mid-range polar haze (flat $\times 0.3$)")
    ax.plot(days, T_min, color=pal["secondary"], lw=1.4, ls="-.", label=r"Thickest allowed (linear $\times 1$)")

    # Equilibrium HCN saturation band
    ax.axhspan(tsat_band[0], tsat_band[1], color=pal["ice"], alpha=0.14, lw=0)
    ax.axhline(tsat_band[0], color=pal["ice"], lw=0.85, alpha=0.85)
    ax.axhline(tsat_band[1], color=pal["ice"], lw=0.85, alpha=0.85)
    ax.text(2.0, tsat_band[1] + 0.9,
            f"Feb HCN saturation ({tsat_band[0]:.1f}–{tsat_band[1]:.1f} K, Hudson / Yu)",
            va="bottom", ha="left", fontsize=8.4, color=pal["ice"])

    # Enriched vortex HCN reference line
    ax.axhline(125.0, color=pal["muted"], lw=0.9, ls=":")
    ax.text(2.0, 126.0, r"Enriched vortex HCN ($10^{-5}$) frost point ($\sim 125$ K)",
            va="bottom", ha="left", fontsize=8.2, color=pal["muted"], style="italic")

    # Day 49 marker
    ax.axvline(49, color=pal["muted"], lw=0.9, ls="--", alpha=0.8)
    ax.scatter([49, 49], [T_min[i49], T_max[i49]], color="#111111", s=20, zorder=6)
    ax.text(50.8, 168.5, "Day 49\n(8 Apr 2012:\nfirst ISS cloud)", ha="left", va="top",
            fontsize=8.3, color=pal["muted"])
    ax.text(50.8, T_min[i49] - 4.5, f"Day 49 gap:\n{gap49[0]:.0f}–{gap49[1]:.0f} K",
            ha="left", va="top", fontsize=8.5, fontweight="bold", color=pal["ink"])

    # Day 90 shortfall arrow & high-contrast dark crimson text with subtle white halo
    dark_red = "#991b1b"
    ax.annotate("", xy=(88.0, tsat_band[1]), xytext=(88.0, T_min[-1]),
                arrowprops=dict(arrowstyle="<->", color=dark_red, lw=1.5))
    ax.text(86.2, 0.5 * (tsat_band[1] + T_min[-1]),
            f"Still {gap90[0]:.0f}–{gap90[1]:.0f} K\ntoo warm\n(Day 90)",
            ha="right", va="center", fontsize=8.8, fontweight="bold", color=dark_red,
            path_effects=WHITE_HALO, zorder=8)

    ax.scatter([0], [T_mid[0]], color="#111111", s=28, zorder=6)
    ax.text(2.2, T_mid[0] + 1.0, f"Start: {T_mid[0]:.1f} K (19 Feb 2012)",
            fontsize=8.4, color="#111111")

    ax.set_xlim(0, 93)
    ax.set_ylim(108, 174)
    ax.set_xlabel("Time in Darkness from 19 Feb 2012 (days)")
    ax.set_ylabel("Temperature at Geometric 300 km (K)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.35), handlelength=2.2)

    ax.text(0.99, 0.02, f"{gas_label} | zero insolation, zero subsidence",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.8,
            color=pal["muted"], style="italic")


def main():
    pal = ps.apply_style("psj", context="paper")
    atm, T0, days, curves, gas_label, tsat_band, landmarks, gap49, gap90 = compute_curves()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.8), gridspec_kw={"width_ratios": [1.05, 1.0]}, layout="constrained")
    fig.patch.set_facecolor("white")

    draw_panel_a(ax1, landmarks, pal)
    draw_panel_b(ax2, days, curves, gas_label, tsat_band, gap49, gap90, pal)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
