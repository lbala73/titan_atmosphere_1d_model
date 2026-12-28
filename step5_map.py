"""
Step 5, stage 2: enrichment versus extra cooling (design: notes/research_plan.md, "STEP 5 STAGE 2").
For each already-built enrichment (opacity reused from the scan caches) add a constant extra heat sink c (K/day, peak value; Gaussian in ln p
centred on the starting 300 km pressure, FWHM one scale height) and find, per haze and readout, the c that brings the gap to zero.
The gap is tabulated on a c grid and the zero crossing is found by linear interpolation. Results -> notes/step5_map.json.

    python -u step5_map.py [case ...]       (default: every case whose opacity cache exists)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import cloud_onset as co
import darkness_preview as dp
import hindcast as hc
import provenance as prov
import step5_scan as s5          # patches step4_run.get so that A<f> / B<f> resolve
import step4_run as s4
import validate_band_radiation as val

HERE = Path(__file__).resolve().parent
OUT = HERE / "notes" / "step5_map.json"   # headline = fixed-pressure readout
OUT.parent.mkdir(exist_ok=True)
DAY, DT = 86400.0, 0.25
C_GRID = [0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6]          # K/day (larger sinks drive the run to NaN and are 15x the observed limit anyway)
READ = {"day 49": 49.0, "day 90": 90.0}
VERDICT_HAZES = dp.CASES[:4]
ALL = ["base4", "A3", "A10", "A30", "A100", "A300", "B36", "B300", "C15"]


def say(msg):
    print(f"{time.strftime('%H:%M')}  {msg}", flush=True)


def sink(atm, T0, c_per_day):
    """Extra heating (K/s per layer): a cooling of c K/day at the starting 300 km pressure, Gaussian in ln p, FWHM = 1 scale height."""
    p0 = hc.at_300_km(atm, T0)[1]
    sigma = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    prof = -c_per_day / DAY * np.exp(-0.5 * ((np.log(atm.p_mid) - np.log(p0)) / sigma) ** 2)
    return lambda t: prof


def gaps(atm, col, T0, c):
    """Smaller-curve gap at day 49 and 90: fixed starting 300 km pressure (headline; the geometric level moves as the layer cools) and geometric 300 km."""
    _, Tt = col.integrate(T0, 90.0 * DAY, DT * DAY, extra_heating=sink(atm, T0, c) if c else None)
    p_start = hc.at_300_km(atm, T0)[1]
    q_of = lambda p: float(np.exp(np.interp(np.log(p), np.log(atm.p_mid), np.log(atm.vmr["HCN"]))))
    out = {}
    for rd, day in READ.items():
        T = Tt[int(round(day / DT))]
        Tg, pg = hc.at_300_km(atm, T)
        Tf = float(np.interp(np.log(p_start), np.log(atm.p_mid), T))
        g = lambda Tx, px: float(min(Tx - co.saturation_temperature(px, q_of(px)), Tx - co.saturation_temperature(px, q_of(px), "yu2023")))
        out[rd] = dict(fixed=g(Tf, p_start), geometric=g(Tg, pg))
    return out


def crossing(grid, gap):
    gap = np.asarray(gap)
    if gap[0] <= 0:
        return 0.0
    for i in range(1, len(grid)):
        if gap[i] <= 0:
            return float(grid[i - 1] + (grid[i] - grid[i - 1]) * gap[i - 1] / (gap[i - 1] - gap[i]))
    return None          # more than the top of the grid


def main(cases):
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for case in cases:
        atm, T0, cache = s4.get(case)
        if not Path(cache).exists():
            say(f"{case}: no opacity cache yet, skipped")
            continue
        t0 = time.time()
        hazes = [a * val.haze_absorption(atm, s, b) for s, b, a, _ in dp.CASES]
        cols = prov.load_or_build_columns(cache, atm, T0, hazes, f"map {case}")
        res[case] = {}
        for c_, col in zip(VERDICT_HAZES, cols):
            tab = {rd: {"fixed": [], "geometric": []} for rd in READ}
            for c in C_GRID:
                g = gaps(atm, col, T0, c)
                for rd in READ:
                    for k in ("fixed", "geometric"):
                        tab[rd][k].append(g[rd][k])
            res[case][dp.label(c_)] = {rd: dict(gap_vs_c_fixed=tab[rd]["fixed"], gap_vs_c_geometric=tab[rd]["geometric"],
                                                c_needed=crossing(C_GRID, tab[rd]["fixed"]), c_needed_geometric=crossing(C_GRID, tab[rd]["geometric"]))
                                       for rd in READ}
        OUT.write_text(json.dumps({"c_grid_K_per_day": C_GRID, **res}, indent=1))
        say(f"{case}: done in {(time.time() - t0) / 60:.1f} min")
    print(f"\nextra cooling needed (K/day, peak at 300 km) to reach the ice temperature; 'more than 1.6' = beyond the grid")
    print(f"{'case':8s}" + "".join(f"{dp.label(c)[:22]:>24s}" for c in VERDICT_HAZES))
    for rd in READ:
        print(f"-- {rd}")
        for case, d in res.items():
            if case == "c_grid_K_per_day":
                continue
            print(f"{case:8s}" + "".join(
                f"{('>1.6' if d[dp.label(c)][rd]['c_needed'] is None else format(d[dp.label(c)][rd]['c_needed'], '.2f')):>24s}" for c in VERDICT_HAZES))


if __name__ == "__main__":
    main(sys.argv[1:] or ALL)
