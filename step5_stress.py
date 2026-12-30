"""
Step 5, stress test: what if the model cools more slowly than the real atmosphere?
(design: notes/research_plan.md, "STRESS TEST AFTER THE EXTERNAL AUDIT")

Why: the March 2015 benchmark (step1b_haze_2015.py) gave 0.57 of Teanby et al.'s cooling at 0.1 mbar (0.42 at 0.01 mbar, 0.79 at 1 mbar),
and the Bezard et al. 5 mbar check missed its floor for linear haze. Both are toward too little cooling. 1/0.57 = 1.75, 1/0.42 = 2.4.
The earlier stress test stopped at x1.5. Here every cooling rate is multiplied by N = 1.5 (a check against the earlier runs), 1.75, 2.0, 2.4.

Method: with frozen opacity and no extra heating, dT/dt = N f(T) has the solution T_N(t) = T_1(N t). So one 1x integration to day 90 x 2.4 gives
every readout (day 49 and day 90 at cooling N are the 1x run read at day 49 N and 90 N). The same trick made the earlier x1.5 readouts at 73.5 and 135 d.

It also prints the cooling rate at the start for each composition at 0.01 and 0.055 mbar, to see how strongly the model responds to enrichment
(Teanby et al. 2017: 2011 temperature with 2015 gases roughly doubles the 0.01 mbar cooling, 1.6 -> 3.3 K/day).

    python -u step5_stress.py [case ...]      (default: base4 C15 C15cold30)      -> notes/step5_stress.json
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
import step5_scan as s5          # patches step4_run.get so that A<f> / B<f> / C15 / C15cold<dT> resolve
import step4_run as s4
import validate_band_radiation as val

HERE = Path(__file__).resolve().parent
OUT = HERE / "notes" / "step5_stress.json"
DAY, DT = 86400.0, 0.25
FACTORS = [1.0, 1.5, 1.75, 2.0, 2.4]
READ = {"day 49": 49.0, "day 90": 90.0}
VERDICT_HAZES = dp.CASES[:4]


def say(msg):
    print(f"{time.strftime('%H:%M')}  {msg}", flush=True)


def gap_at(atm, T0, T, p_start, q_of):
    """Gaps at geometric 300 km and at the fixed starting pressure. gap_* uses the warmer ice curve (the smaller gap, the verdict rule);
    gap_*_large uses the colder ice curve. Report the range over both curves, and use the smaller value for the verdict."""
    ice = lambda p: (co.saturation_temperature(p, q_of(p)), co.saturation_temperature(p, q_of(p), "yu2023"))
    Tg, pg = hc.at_300_km(atm, T)
    Tf = float(np.interp(np.log(p_start), np.log(atm.p_mid), T))
    return dict(T300=float(Tg), gap_geometric=float(Tg - max(ice(pg))), gap_geometric_large=float(Tg - min(ice(pg))),
                T_fixed=Tf, gap_fixed=float(Tf - max(ice(p_start))), gap_fixed_large=float(Tf - min(ice(p_start))))


def main(cases):
    Path(OUT.parent).mkdir(exist_ok=True)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    t_end = 90.0 * max(FACTORS)
    for case in cases:
        t0 = time.time()
        atm, T0, cache = s4.get(case)
        hazes = [a * val.haze_absorption(atm, s, b) for s, b, a, _ in dp.CASES]
        cols = prov.load_or_build_columns(cache, atm, T0, hazes, f"stress {case}")
        p_start = hc.at_300_km(atm, T0)[1]
        q_of = lambda p: float(np.exp(np.interp(np.log(p), np.log(atm.p_mid), np.log(atm.vmr["HCN"]))))
        res[case] = {}
        for c_, col in zip(VERDICT_HAZES, cols):
            h = dp.label(c_)
            rate = -col.heating_rate(T0) * DAY                                  # cooling, K/day, at the start
            i001, i055 = (int(np.argmin(abs(np.log(atm.p_mid / p)))) for p in (0.01, p_start))
            _, Tt = col.integrate(T0, t_end * DAY, DT * DAY)
            entry = dict(start_cooling_K_per_day={"0.01 mbar": float(rate[i001]), f"{p_start:.4f} mbar (start 300 km)": float(rate[i055])})
            for N in FACTORS:
                for rd, day in READ.items():
                    k = min(int(round(day * N / DT)), Tt.shape[0] - 1)
                    entry[f"x{N} {rd}"] = gap_at(atm, T0, Tt[k], p_start, q_of)
            res[case][h] = entry
        OUT.write_text(json.dumps(res, indent=1))
        say(f"{case}: done in {(time.time() - t0) / 60:.1f} min")

    for key, lab in (("gap_geometric", "geometric 300 km"), ("gap_fixed", "fixed starting pressure")):
        print(f"\nsmaller-curve gap (K, positive = still too warm), {lab}")
        for case, d in res.items():
            print(f"-- {case}")
            print(f"{'haze case':34s}{'readout':>9s}" + "".join(f"{'x' + str(N):>8s}" for N in FACTORS))
            for h, e in d.items():
                for rd in READ:
                    print(f"{h:34s}{rd:>9s}" + "".join(f"{e[f'x{N} {rd}'][key]:8.1f}" for N in FACTORS))
    print("\nrange over both ice curves and the four hazes (K, geometric 300 km): smallest gap (warmer curve) to largest gap (colder curve)")
    for case, d in res.items():
        print(f"-- {case}")
        for N in FACTORS:
            for rd in READ:
                lo = min(e[f"x{N} {rd}"]["gap_geometric"] for e in d.values())
                hi = max(e[f"x{N} {rd}"]["gap_geometric_large"] for e in d.values())
                print(f"   x{N:<5} {rd}: {lo:6.1f} to {hi:6.1f}")
    print("\ncooling rate at the start (K/day)")
    for case, d in res.items():
        for h, e in d.items():
            print(f"{case:10s}{h:34s}" + "  ".join(f"{k}: {v:.3f}" for k, v in e["start_cooling_K_per_day"].items()))


if __name__ == "__main__":
    main(sys.argv[1:] or ["base4", "C15", "C15cold30"])
