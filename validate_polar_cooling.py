"""
Step 1 of the research plan: polar long-wave cooling against Teanby et al. (2017)
=================================================================================
Teanby et al. (2017, Nat. Commun. 8, 1586, Table 1) computed long-wave cooling rates
at 80S from measured temperature and composition profiles. This script builds the
same quantity from the Mathe et al. (2020) profiles and compares them.

Pass marks (fixed in notes/research_plan.md before the first run), model / Teanby:
    0.1 mbar  within a factor of 1.5
    0.01 mbar within a factor of 2
    all three epochs (Ls 5, Ls 11 for the 2010/01 column; Ls 25 for 2011/09).
1 mbar is reported only, because haze dominates there.

Limits: this compares one model with another, not with a measurement. Teanby's input
profiles are not available here, so the nearest Mathe epochs are used. The model has
four gases (CH4, C2H2, C2H6, HCN); Teanby's calculation also has C2H4, C3H4, C4H2,
HC3N, C6H6 and CO2, so any difference from missing gases can only make this model cool less.

    python -u validate_polar_cooling.py
"""

import time

import numpy as np

import band_radiation as br
import polar_profiles as pp
import validate_band_radiation as val

DAY = 86400.0
LEVELS = np.array([0.01, 0.1, 1.0])                        # mbar
# Teanby et al. 2017, Table 1 (K per day) at LEVELS, for each composition/temperature date.
TEANBY = {"2010/01": np.array([0.75, 0.50, 0.17]), "2011/09": np.array([1.6, 0.50, 0.06])}
COMPARE = {"Ls05": "2010/01", "Ls11": "2010/01", "Ls25": "2011/09"}
FACTOR = {0.01: 2.0, 0.1: 1.5}
HAZES = [("no far-IR haze", None), ("far-IR haze nu^2 (primary)", 2.0), ("far-IR haze nu^1", 1.0)]
PRIMARY = 1


def layer_profile(p_mid: np.ndarray, p: np.ndarray, y: np.ndarray, flag: np.ndarray,
                  log_values: bool) -> np.ndarray:
    """Retrieved (flag 1) values on the model layers; end values held outside them."""
    ok = flag == pp.FLAG_MEASURED
    x, v = np.log(p[ok]), (np.log(y[ok]) if log_values else y[ok])
    out = np.interp(np.log(p_mid), x, v)
    return np.exp(out) if log_values else out


def epoch_atmosphere(key: str) -> tuple[br.Atmosphere, np.ndarray]:
    ds = pp.load_epoch(key)
    p = ds.pressure.values
    p_edges = np.geomspace(1e-3, 10.0, 41)
    p_mid = np.sqrt(p_edges[:-1] * p_edges[1:])
    T = layer_profile(p_mid, p, ds["T"].values, ds["T_flag"].values, False)

    ok = (ds["T_flag"].values == pp.FLAG_MEASURED) & np.isfinite(ds["z"].values)
    i = np.argmin(np.abs(np.log(p[ok]) - np.log(1.0)))
    z = br.hydrostatic_altitude(p_edges, T, anchor_p_mbar=p[ok][i], anchor_z_km=ds["z"].values[ok][i])

    vmr = {"CH4": np.full(len(p_mid), 1.48e-2)}
    for gas in ("C2H2", "C2H6", "HCN"):
        sub = ds.sel(species=gas)
        vmr[gas] = layer_profile(p_mid, p, sub["q"].values, sub["q_flag"].values, True)
    return br.Atmosphere(p_edges, z, vmr), T


def main() -> None:
    t_start = time.time()
    results = {}
    for key in COMPARE:
        atm, T = epoch_atmosphere(key)
        print(f"\n{key}: building opacity ...", flush=True)
        cols = br.build_columns(atm, T, [val.haze_absorption(atm, "flat", b) for _, b in HAZES],
                                workers=4, verbose=False)
        print(f"  done after {(time.time() - t_start) / 60:.0f} min", flush=True)
        p = atm.p_mid
        for (label, _), col in zip(HAZES, cols):
            cool = -col.heating_rate(T) * DAY                     # K per day, positive = cooling
            results[(key, label)] = np.exp(np.interp(np.log(LEVELS), np.log(p), np.log(np.clip(cool, 1e-9, None))))

    print("\nCooling rate [K/day] (model, Teanby, model/Teanby)")
    failures = []
    for key, col_name in COMPARE.items():
        target = TEANBY[col_name]
        print(f"\n{key} against Teanby {col_name}")
        print(f"  {'':30s}" + "".join(f"{x:>22.2f} mbar" for x in LEVELS))
        for label, _ in HAZES:
            m = results[(key, label)]
            print(f"  {label:30s}" + "".join(f"{m[i]:8.3f} / {target[i]:5.2f} = {m[i] / target[i]:5.2f}"
                                             for i in range(3)))
        m = results[(key, HAZES[PRIMARY][0])]
        for i, lev in enumerate(LEVELS):
            if lev in FACTOR:
                ratio = m[i] / target[i]
                ok = 1.0 / FACTOR[lev] <= ratio <= FACTOR[lev]
                print(f"  primary at {lev} mbar: ratio {ratio:.2f}, limit {FACTOR[lev]} -> {'PASS' if ok else 'FAIL'}")
                if not ok:
                    failures.append((key, lev, ratio))
    print("\nSTEP 1:", "PASS" if not failures else f"FAIL {failures}")
    print(f"finished in {(time.time() - t_start) / 60:.0f} min")


if __name__ == "__main__":
    main()
