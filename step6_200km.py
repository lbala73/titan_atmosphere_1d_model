"""
Step 6 side check: the same 90-day dark column read at 200 km instead of 300 km (the bottom-up pathway of de Batz de Trenquelleon et al. 2025
starts cooling near 200 km). Opacity is reused from the Step 4 / Step 5 caches (4 gases), so this takes about a minute.
Exploratory: the start temperature at 200 km (about 150 K at 0.56 mbar) is the same Feb 2012 profile, and the haze set is the 300 km verdict set.

    python -u step6_200km.py          -> notes/step6_200km.json, notes/step6_200km.log
"""
import json
import time
from pathlib import Path

import numpy as np

import band_radiation as br
import cloud_onset as co
import darkness_preview as dp
import provenance as prov
import step5_scan as s5          # patches step4_run.get so that B<f> and C15 resolve
import step4_run as s4
import validate_band_radiation as val

HERE = Path(__file__).resolve().parent
OUT = HERE / "notes" / "step6_200km.json"
DAY, DT = 86400.0, 0.25
Z_READ = 200.0
READ = {"day 49": 49.0, "day 90": 90.0}
CASES = ["base4", "B36", "C15", "C15_febHCN"]     # C15_febHCN: the C15 temperatures with HCN at 200 km set to the Feb 2012 value (the Mathe Ls 66 HCN profile stops at 0.17 mbar, 233 km, so C15 at 200 km holds 3.35e-6, 11x February)


def at_z(atm, T, z_km):
    """(temperature, pressure) at geometric altitude z_km for layer temperatures T (same altitude anchoring as hindcast.at_300_km)."""
    pe = atm.p_edges_mbar
    z = br.hydrostatic_altitude(pe, T, anchor_p_mbar=pe[-1], anchor_z_km=atm.z_edges_km[-1])
    p = np.exp(np.interp(z_km, z[::-1], np.log(pe[::-1])))
    return float(np.interp(np.log(p), np.log(atm.p_mid), T)), float(p)


def main():
    Path(OUT.parent).mkdir(exist_ok=True)
    res = {}
    for case in CASES:
        t0 = time.time()
        atm, T0, cache = s4.get("C15" if case == "C15_febHCN" else case)
        cols = prov.load_or_build_columns(cache, atm, T0, [a * val.haze_absorption(atm, s, b) for s, b, a, _ in dp.CASES], f"200km {case}")
        T200, p200 = at_z(atm, T0, Z_READ)
        hcn = s4.get("base4")[0].vmr["HCN"] if case == "C15_febHCN" else atm.vmr["HCN"]
        q_of = lambda p: float(np.exp(np.interp(np.log(p), np.log(atm.p_mid), np.log(hcn))))
        ice = lambda p: (co.saturation_temperature(p, q_of(p)), co.saturation_temperature(p, q_of(p), "yu2023"))
        sat = lambda p: max(ice(p))                         # warmer ice curve = smaller gap (verdict rule)
        sat_cold = lambda p: min(ice(p))                    # colder ice curve = larger gap
        print(f"{case}: start T(200 km) = {T200:.1f} K at {p200:.3f} mbar, HCN {q_of(p200):.1e}, ice temperature {sat(p200):.1f} K", flush=True)
        res[case] = {}
        for c, col in zip(dp.CASES[:4], cols):
            _, Tt = col.integrate(T0, 90.0 * DAY, DT * DAY)
            res[case][dp.label(c)] = {}
            for rd, day in READ.items():
                T = Tt[int(round(day / DT))]
                Tz, pz = at_z(atm, T, Z_READ)
                Tf = float(np.interp(np.log(p200), np.log(atm.p_mid), T))
                res[case][dp.label(c)][rd] = dict(T=Tz, p=pz, gap_geometric=Tz - sat(pz), gap_geometric_large=Tz - sat_cold(pz), gap_fixed=Tf - sat(p200), gap_fixed_large=Tf - sat_cold(p200))
                print(f"  {dp.label(c):34s}{rd:>8s}  T {Tz:6.1f} K  p {pz:.3f}  gap (geometric) {Tz - sat(pz):6.1f}  gap (fixed p) {Tf - sat(p200):6.1f}", flush=True)
        print(f"  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    OUT.write_text(json.dumps(res, indent=1))
    print("\nrange over the four hazes and both ice curves (K too warm), geometric 200 km: day 49 / day 90")
    for case, d in res.items():
        r = lambda rd: (min(v[rd]["gap_geometric"] for v in d.values()), max(v[rd]["gap_geometric_large"] for v in d.values()))
        print(f"  {case:11s} {r('day 49')[0]:5.1f} to {r('day 49')[1]:5.1f}   /   {r('day 90')[0]:5.1f} to {r('day 90')[1]:5.1f}   (smallest gap to largest gap over both ice curves)")


if __name__ == "__main__":
    main()
