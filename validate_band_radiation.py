"""
Go/no-go test for band_radiation.py: reproduce the radiative relaxation times
and cooling rates of Bezard, Vinatier & Achterberg (2018, Icarus 302, 437),
using the same temperature and gas profiles they used (Vinatier et al. 2010,
20S, March 2007, served by VESPA).

    python validate_band_radiation.py

Reference values, from the text of the paper:
  * Relaxation time (Sect. 4.2): 0.0015 Titan years at 0.1 mbar, 0.02 at 5 mbar.
  * Cooling rate (Sect. 4.1): heating exceeds cooling by 20-35% over 0.1-5 mbar,
    and the difference is 3e-6 K/s at 0.1 mbar and 2e-7 K/s at 5 mbar. That implies
    cooling of 0.86-1.5e-5 K/s and 0.57-1.0e-6 K/s respectively.

Pass criteria, fixed before the first run:
  * with haze emission: within a factor of 1.5 of the reference;
  * gases only: slower than the reference, by no more than a factor of 2.5
    (Bezard et al. find aerosol and gas cooling to be of the same order).

The haze here is approximate. Its extinction at 200 km and 1090 cm^-1 and its
scale height are taken from the paper, but the paper's spectral dependence is
not tabulated, so two simple ones bracket it (flat, and linear in wavenumber).
Nothing is tuned.
"""

import pickle
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import band_radiation as br
import plot_style as ps


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "vinatier2010"
BASE_URL = "https://padc-web.obspm.fr/planeto/titan/profil/"
FILES = {
    "T": "19S_141E_Ls327_March_2007_profT.txt",
    "C2H2": "21S_143E_Ls329_profq_C2H2.txt",
    "C2H6": "21S_143E_Ls329_profq_C2H6.txt",
    "HCN": "21S_143E_Ls329_profq_HCN.txt",
}

DAY = 86400.0
TITAN_YEAR = 29.46 * 365.25 * DAY
P_REF = np.array([0.1, 5.0])                                  # mbar
TAU_REF = np.array([0.0015, 0.02]) * TITAN_YEAR               # s
COOL_REF = np.array([[0.86e-5, 1.5e-5], [0.57e-6, 1.0e-6]])   # K/s, (level, low/high)


def read_columns(key: str) -> np.ndarray:
    """Numeric rows of a Vinatier et al. (2010) file, as a list of float lists."""
    path = DATA_DIR / FILES[key]
    if not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(BASE_URL + FILES[key], timeout=60) as resp:
            path.write_bytes(resp.read())
    rows = []
    for line in path.read_text(encoding="latin-1").splitlines():
        try:
            values = [float(f) for f in line.split()]
        except ValueError:
            continue
        if len(values) >= 2:
            rows.append(values)
    return rows


def reference_atmosphere() -> tuple[br.Atmosphere, np.ndarray]:
    t_rows = read_columns("T")
    # Constrained levels have (alt, p, T, T_min, T_max); the HASI-like extension has (..., p, T).
    full = np.array([r[:3] for r in t_rows if len(r) == 5])
    ext = np.array([r[-2:] for r in t_rows if len(r) < 5])
    p_T = np.concatenate([full[:, 1], ext[:, 0]]) if ext.size else full[:, 1]
    T_T = np.concatenate([full[:, 2], ext[:, 1]]) if ext.size else full[:, 2]
    order = np.argsort(p_T)
    p_T, T_T = p_T[order], T_T[order]

    p_edges = np.geomspace(1e-3, 100.0, 51)                   # 10 layers per decade
    p_mid = np.sqrt(p_edges[:-1] * p_edges[1:])
    T = np.interp(np.log(p_mid), np.log(p_T), T_T)

    # Hydrostatic altitude, anchored to the deepest CIRS-constrained level
    anchor = np.argmax(full[:, 1])
    z = np.empty_like(p_edges)
    lnp = np.log(p_edges)
    i0 = int(np.argmin(np.abs(lnp - np.log(full[anchor, 1]))))
    z[i0] = full[anchor, 0]

    def scale_height_km(T_K, z_km):
        g = br.G0 * (br.R_TITAN_KM / (br.R_TITAN_KM + z_km)) ** 2
        return 8.314462618 * T_K / (br.MU_AIR * g) / 1e3

    for i in range(i0 - 1, -1, -1):
        z[i] = z[i + 1] + scale_height_km(T[i], z[i + 1]) * (lnp[i + 1] - lnp[i])
    for i in range(i0 + 1, len(z)):
        z[i] = z[i - 1] - scale_height_km(T[i - 1], z[i - 1]) * (lnp[i] - lnp[i - 1])

    vmr = {"CH4": np.full(len(p_mid), 1.48e-2)}               # Niemann et al. (2010)
    for gas in ("C2H2", "C2H6", "HCN"):
        a = np.array([r for r in read_columns(gas) if len(r) == 6])
        q = br.profile_on_layers(p_mid, a[:, 1], a[:, 3])
        vmr[gas] = np.where(p_mid < 30.0, q, 1e-12)           # condensed out below ~30 mbar
    return br.Atmosphere(p_edges, z, vmr), T


def haze_absorption(atm: br.Atmosphere, spectral: str, rolloff: float | None = None) -> np.ndarray:
    """
    Haze absorption per layer and bin [cm^-1]. Below 600 cm^-1 it is zero by
    default (the validation cases); with rolloff = b it continues from its value
    at 600 cm^-1 as (nu / 600)^b.
    """
    z = atm.z_mid
    zz = np.linspace(0.0, max(700.0, z.max()), 2000)
    H = np.interp(zz, [350.0, 400.0], [65.0, 48.0])
    ln_k = -np.concatenate([[0.0], np.cumsum(np.diff(zz) / (0.5 * (H[1:] + H[:-1])))])
    ln_k -= np.interp(200.0, zz, ln_k)
    k_1090 = 4.1e-10 * np.exp(np.interp(z, zz, ln_k))         # cm^-1
    nu = np.arange(br.NU_MIN, br.NU_MAX, br.BIN_WIDTH) + br.BIN_WIDTH / 2
    law = {"flat": np.ones_like, "linear": lambda x: x / 1090.0}[spectral]
    far_ir = 0.0 if rolloff is None else law(np.array(600.0)) * (nu / 600.0) ** rolloff
    shape = np.where(nu > 600.0, law(nu), far_ir)
    return k_1090[:, None] * shape[None, :]


def main() -> None:
    pal = ps.apply_style("psj", context="paper")
    atm, T = reference_atmosphere()
    cases = [
        ("Gases only", None, pal["fill"]),
        ("Gases + linear haze", "linear", pal["secondary"]),
        ("Gases + flat haze", "flat", pal["primary"]),
    ]
    p = atm.p_mid
    at_ref = lambda y: np.exp(np.interp(np.log(P_REF), np.log(p), np.log(y)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.9), sharey=True, layout="constrained")

    cache = ROOT / "data" / "validate_band_radiation_cols.pkl"
    if cache.exists():
        print(f"Loading cached exchange matrices from {cache.name} ...", flush=True)
        columns = pickle.loads(cache.read_bytes())
    else:
        print("Building exchange matrices (gas opacity is shared by all three cases) ...", flush=True)
        hazes = [None if h is None else haze_absorption(atm, h) for _, h, _ in cases]
        columns = br.build_columns(atm, T, hazes, verbose=True, workers=6)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps(columns))

    all_pass = True
    for (label, haze, color), col in zip(cases, columns):
        print(f"\n{label}")
        tau, cool = col.relaxation_time(T), -col.heating_rate(T)
        tau_ref, cool_ref = at_ref(tau), at_ref(cool)

        for i, pr in enumerate(P_REF):
            r = tau_ref[i] / TAU_REF[i]
            ok_tau = (1 / 1.5 <= r <= 1.5) if haze else (1.0 <= r <= 2.5)
            lo, hi = COOL_REF[i]
            ok_cool = (lo / 1.5 <= cool_ref[i] <= hi * 1.5) if haze else (lo / 2.5 <= cool_ref[i] <= hi)
            all_pass &= bool(ok_tau and ok_cool)
            print(f"  {pr:4g} mbar   relaxation time {tau_ref[i] / DAY:6.1f} d "
                  f"(paper {TAU_REF[i] / DAY:5.1f} d, ratio {r:4.2f})  {'PASS' if ok_tau else 'FAIL'}"
                  f"   |   cooling {cool_ref[i]:.2e} K/s "
                  f"(paper {lo:.2g}-{hi:.2g})  {'PASS' if ok_cool else 'FAIL'}")

        show = (p > 0.01) & (p < 20)
        ax1.plot(tau[show] / DAY, p[show], color=color, lw=1.9, label=label)
        ax2.plot(np.where(cool > 0, cool, np.nan)[show], p[show], color=color, lw=1.9)

    ax1.plot(TAU_REF / DAY, P_REF, ls="none", marker="o", ms=7.2, mfc="white",
             mec="#111111", mew=1.4, zorder=5, label="Bézard et al. (2018)")
    for (lo, hi), pr in zip(COOL_REF, P_REF):
        ax2.plot([lo, hi], [pr, pr], color="#111111", lw=1.4, marker="|", ms=10, mew=1.4, zorder=5)
    ax1.set(xscale="log", yscale="log", xlabel="Radiative Relaxation Time (Earth days)",
            ylabel="Pressure (mbar)", ylim=(20, 0.01))
    ax2.set(xscale="log", xlabel=r"Thermal-IR Cooling Rate (K s$^{-1}$)")
    ax1.set_title("(a) Radiative Relaxation Time", loc="left", pad=6)
    ax2.set_title("(b) Thermal-IR Cooling Rate", loc="left", pad=6)
    ax1.legend(frameon=False, fontsize=9.0, loc="upper right")
    fig.suptitle(r"Low-Latitude Radiative Transfer Benchmark ($20^\circ$S, March 2007)", fontsize=12.0)
    out = ROOT / "figures" / "06_band_radiation_validation.png"
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"\nSaved {out}")
    print("\nOVERALL:", "PASS" if all_pass else "DOES NOT MEET ALL PRE-SET CRITERIA")


if __name__ == "__main__":
    main()
