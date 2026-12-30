"""
Step 5 add-on: how long would infrared cooling alone take to reach HCN saturation at geometric 300 km?
(added after the second external audit, 2026-12-30)

Same cached opacity columns, haze set and starting state as the 90-day tests, integrated to 1,500 days with no sunlight and no vertical
motion. Gases, haze and opacity stay fixed (the opacity check against rebuilding only covers the first 216 days), so the answer is a LOWER
BOUND on the time and a relaxation time, not a forecast. Reported for both ice curves: Yu 2023 is the warmer curve (shorter time, the verdict rule).

Cases: base4 (Feb 2012, 4 gases), 8gas (Feb 2012 HCN/C2H2/C2H6 plus CO2, C2H4, C4H2, HC3N at March 2015 values), C15 (2015 HCN, C2H2, C2H6).

    python -u step5_time_to_ice.py [case ...]      -> notes/step5_time_to_ice.json
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

import cloud_onset as co
import convergence_repeat as cr
import darkness_preview as dp
import hindcast as hc
import provenance as prov
import step3_build as s3
import step4_run as s4
import step5_scan as s5          # patches step4_run.get so that C15 resolves
import validate_band_radiation as val

OUT = Path(__file__).resolve().parent / "notes" / "step5_time_to_ice.json"
DAY, DT, T_END = 86400.0, 0.25, 1500.0


def load(case):
    if case == "8gas":
        atm, T0 = cr.atmosphere(p_bot=100.0)
        atm = s3.with_new_gases(atm, "Ls66")
        cols = pickle.loads(s3.CACHE_8GAS.read_bytes())
        prov.check_columns(cols, atm, T0, "step3 8-gas")
        return atm, T0, cols[:4]
    atm, T0, cache = s4.get(case)
    hazes = [a * val.haze_absorption(atm, s, b) for s, b, a, _ in dp.CASES]
    return atm, T0, prov.load_or_build_columns(cache, atm, T0, hazes, f"time to ice {case}")[:4]


def main(cases):
    OUT.parent.mkdir(exist_ok=True)
    res = {}
    for case in cases:
        atm, T0, cols = load(case)
        q_of = lambda p: float(np.exp(np.interp(np.log(p), np.log(atm.p_mid), np.log(atm.vmr["HCN"]))))
        res[case] = {}
        for c, col in zip(dp.CASES[:4], cols):
            _, Tt = col.integrate(T0, T_END * DAY, DT * DAY)
            days = {}
            for curve in ("hudson2023", "yu2023"):
                days[curve] = None
                for k in range(0, Tt.shape[0], int(1 / DT)):          # one check per day
                    Tg, pg = hc.at_300_km(atm, Tt[k])
                    if Tg <= co.saturation_temperature(pg, q_of(pg), curve):
                        days[curve] = k * DT
                        break
            res[case][dp.label(c)] = days
            print(f"{case:6s}{dp.label(c):34s} days to ice: Hudson 2023 {days['hudson2023']}, Yu 2023 {days['yu2023']}", flush=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or ["base4", "8gas", "C15"])
