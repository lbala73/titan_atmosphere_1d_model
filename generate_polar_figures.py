"""
Plot the Cassini/CIRS south polar temperature and trace-gas profiles loaded by
polar_profiles.py in PSJ / Icarus journal style. Saves figures/05_polar_profiles_cirs.png.

    python polar_profiles.py --fetch     (once)
    python generate_polar_figures.py
"""

from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import plot_style as ps
import polar_profiles as pp

# High-contrast Paul Tol ordinal ramp: light -> dark = earlier -> later in southern autumn/winter
EPOCH_COLORS = {
    "Ls01": "#88CCEE",   # Aug 2009 (equinox)
    "Ls25": "#44AA99",   # Sep 2011 (pre-cloud)
    "Ls66": "#3366AA",   # Mar 2015 (autumn/winter)
    "Ls76a": "#332288",  # Jan 2016 (deep winter)
}


def main() -> None:
    pal = ps.apply_style("psj", context="paper")

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 4.9), sharey=True, layout="constrained")
    panels = [
        (None, "(a) Temperature", "Temperature (K)"),
        ("HCN", "(b) HCN", "Volume Mixing Ratio"),
        ("C2H2", r"(c) $\mathrm{C_2H_2}$", "Volume Mixing Ratio"),
        ("C6H6", r"(d) $\mathrm{C_6H_6}$", "Volume Mixing Ratio"),
    ]

    handles = []
    for key, color in EPOCH_COLORS.items():
        ds = pp.load_epoch(key)
        p = ds["pressure"].values
        date = datetime.fromisoformat(ds.attrs["date"]).strftime("%b %Y")
        label = (
            rf"{date} ($L_s = {ds.attrs['Ls_deg']:.0f}^\circ$;"
            rf" $T$ at ${-ds.attrs['latitude_T_deg']:.0f}^\circ$S,"
            rf" gases at ${-ds.attrs['latitude_q_deg']:.0f}^\circ$S)"
        )
        handles.append(Line2D([], [], color=color, lw=1.9, label=label))

        for ax, (species, _, _) in zip(axes, panels):
            if species is None:
                flag, lo, hi = ds["T_flag"].values, ds["T_lo"].values, ds["T_hi"].values
            else:
                sub = ds.sel(species=species)
                flag, lo, hi = sub["q_flag"].values, sub["q_lo"].values, sub["q_hi"].values
            ok = flag == pp.FLAG_MEASURED
            ax.plot(pp.measured(ds, species).values, p, color=color, lw=1.8)
            ax.fill_betweenx(
                p, np.where(ok, lo, np.nan), np.where(ok, hi, np.nan),
                color=color, alpha=0.16, lw=0,
            )
            if species is not None:  # upper limits: native levels only, not interpolated
                stem = pp.EPOCHS[key].abundance_stem
                raw = pp.read_profile_file(pp.DATA_DIR / f"{stem}_profq_{species}_MATHE2020.txt")
                ul = (raw["flag"] == pp.FLAG_UPPER_LIMIT) & (raw["hi"] > 0)
                ax.plot(
                    raw["hi"][ul], raw["p_mbar"][ul], ls="none", marker="<", ms=4.2,
                    mfc="white", mec=color, mew=0.9,
                )

    for ax, (species, title, xlabel) in zip(axes, panels):
        ax.set_title(title, loc="left", pad=6)
        ax.set_xlabel(xlabel)
        if species is not None:
            ax.set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_ylim(10, 1e-5)
    axes[0].set_ylabel("Pressure (mbar)")

    handles.append(
        Line2D([], [], ls="none", marker="<", ms=4.5, mfc="white", mec=pal["muted"],
               mew=0.9, label=r"$2\sigma$ upper limit (non-detection)")
    )
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False, fontsize=8.8)
    fig.suptitle(
        "Cassini/CIRS South Polar Temperature and Trace-Gas Evolution (Mathé et al. 2020)",
        fontsize=12.0,
    )

    out = Path(__file__).resolve().parent / "figures" / "05_polar_profiles_cirs.png"
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
