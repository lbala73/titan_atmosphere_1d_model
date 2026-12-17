"""
Plot the Cassini/CIRS south polar temperature and trace-gas profiles loaded by
polar_profiles.py. Saves figures/05_polar_profiles_cirs.png.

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

import polar_profiles as pp


# One-hue ordinal ramp, light -> dark = earlier -> later
EPOCH_COLORS = {"Ls01": "#84b9f3", "Ls25": "#338ced", "Ls66": "#1b64be", "Ls76a": "#0e3d7e"}
TEXT, MUTED = "#191919", "#666666"


def main() -> None:
    plt.rcParams.update({
        "font.size": 9.5, "axes.grid": True, "grid.alpha": 0.18,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": MUTED, "text.color": TEXT, "axes.labelcolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED,
    })
    fig, axes = plt.subplots(1, 4, figsize=(14, 5.4), sharey=True, layout="constrained")
    panels = [
        (None, "A. Temperature", "Temperature [K]"),
        ("HCN", "B. HCN", "Volume mixing ratio"),
        ("C2H2", r"C. $\mathrm{C_2H_2}$", "Volume mixing ratio"),
        ("C6H6", r"D. $\mathrm{C_6H_6}$", "Volume mixing ratio"),
    ]

    handles = []
    for key, color in EPOCH_COLORS.items():
        ds = pp.load_epoch(key)
        p = ds["pressure"].values
        date = datetime.fromisoformat(ds.attrs["date"]).strftime("%b %Y")
        label = (f"{date}   Ls {ds.attrs['Ls_deg']:.0f}°   "
                 f"T {-ds.attrs['latitude_T_deg']:.0f}°S, gases {-ds.attrs['latitude_q_deg']:.0f}°S")
        handles.append(Line2D([], [], color=color, lw=2, label=label))

        for ax, (species, _, _) in zip(axes, panels):
            if species is None:
                flag, lo, hi = ds["T_flag"].values, ds["T_lo"].values, ds["T_hi"].values
            else:
                sub = ds.sel(species=species)
                flag, lo, hi = sub["q_flag"].values, sub["q_lo"].values, sub["q_hi"].values
            ok = flag == pp.FLAG_MEASURED
            ax.plot(pp.measured(ds, species).values, p, color=color, lw=2)
            ax.fill_betweenx(p, np.where(ok, lo, np.nan), np.where(ok, hi, np.nan),
                             color=color, alpha=0.16, lw=0)
            if species is not None:  # upper limits: native levels only, not interpolated
                stem = pp.EPOCHS[key].abundance_stem
                raw = pp.read_profile_file(pp.DATA_DIR / f"{stem}_profq_{species}_MATHE2020.txt")
                ul = (raw["flag"] == pp.FLAG_UPPER_LIMIT) & (raw["hi"] > 0)
                ax.plot(raw["hi"][ul], raw["p_mbar"][ul], ls="none", marker="<", ms=4.5,
                        mfc="white", mec=color, mew=1.0)

    for ax, (species, title, xlabel) in zip(axes, panels):
        ax.set_title(title, loc="left")
        ax.set_xlabel(xlabel)
        if species is not None:
            ax.set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_ylim(10, 1e-5)
    axes[0].set_ylabel("Pressure [mbar]")

    handles.append(Line2D([], [], ls="none", marker="<", mfc="white", mec=MUTED,
                          label="2σ upper limit (not a detection)"))
    fig.legend(handles=handles, loc="outside lower center", ncols=3,
               frameon=False, fontsize=8.8)
    fig.suptitle("Titan's south polar middle atmosphere from equinox into winter "
                 "(Cassini/CIRS limb retrievals, Mathé et al. 2020)", fontsize=11)

    out = Path(__file__).resolve().parent / "figures" / "05_polar_profiles_cirs.png"
    fig.savefig(out, dpi=200, facecolor="white")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
