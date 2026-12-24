"""
Darkness preview with the calibrated haze range (Step 4 preview)
================================================================
19 Feb 2012 profile at 81.5S, 100 mbar bottom, C2H2/C2H6/HCN condensed out below 30 mbar, four gases at their
February abundances, no sunlight, 90 days. One opacity build for all haze cases (gas opacity is shared).

Haze cases: the calibration's allowed set (notes/step1_haze_calibration.log): linear x0.3, flat x0.3, flat x0.1
(allowed at all three epochs), linear x1 (allowed at Ls 11 and Ls 25 only), and the zero-tail diagnostic.
Each is compared with the HCN saturation temperature at its own 300 km pressure with the February HCN there.
Reported at day 49 (the cloud was first imaged on 8 April 2012) and day 90 (the generous bound).

    python -u darkness_preview.py
"""

import json
import pickle
import time
from pathlib import Path

import numpy as np

import band_radiation as br
import cloud_onset as co
import convergence_repeat as cr
import hindcast as hc
import validate_band_radiation as val

DAY, N_DAYS, DT = 86400.0, 90, 0.25
CASES = [("linear", 2.0, 0.3, "all three"), ("flat", 2.0, 0.3, "all three"), ("flat", 2.0, 0.1, "all three"),
         ("linear", 2.0, 1.0, "Ls 11 + Ls 25"), ("flat", None, 1.0, "diagnostic only")]
HERE = Path(__file__).resolve().parent
CACHE, OUT = HERE / "data" / "darkness_preview_columns.pkl", HERE / "notes" / "darkness_preview.json"


def label(c):
    s, b, a, _ = c
    return f"{s} + {'no tail' if b is None else f'nu^{b:g} tail'} x{a:g}"


def main() -> None:
    t0 = time.time()
    atm, T0 = cr.atmosphere(p_bot=100.0)
    if CACHE.exists():
        cols = pickle.loads(CACHE.read_bytes())
    else:
        print("building opacity ...", flush=True)
        cols = br.build_columns(atm, T0, [a * val.haze_absorption(atm, s, b) for s, b, a, _ in CASES], workers=4)
        CACHE.write_bytes(pickle.dumps(cols))
        print(f"  done after {(time.time() - t0) / 60:.0f} min", flush=True)
    results = {}
    print(f"\nstart T(300 km) = {hc.at_300_km(atm, T0)[0]:.1f} K at p = {hc.at_300_km(atm, T0)[1]:.4f} mbar")
    print(f"{'haze case (allowed at)':46s}{'day':>4s}{'T300':>8s}{'p300':>8s}{'HCN q':>9s}{'Tsat H/Y':>12s}{'short by H/Y':>16s}")
    for c, col in zip(CASES, cols):
        _, Tt = col.integrate(T0, N_DAYS * DAY, DT * DAY)
        for day in (49, 90):
            T300, p300 = hc.at_300_km(atm, Tt[int(round(day / DT))])
            q = float(np.exp(np.interp(np.log(p300), np.log(atm.p_mid), np.log(atm.vmr["HCN"]))))
            h, y = float(co.saturation_temperature(p300, q)), float(co.saturation_temperature(p300, q, "yu2023"))
            results[f"{label(c)} day {day}"] = dict(T300=float(T300), p300=float(p300), q_hcn=q, Tsat_hudson=h, Tsat_yu=y)
            print(f"{label(c) + ' (' + c[3] + ')':46s}{day:4d}{T300:8.1f}{p300:8.4f}{q:9.1e}{h:7.1f}/{y:5.1f}"
                  f"{T300 - h:9.1f}/{T300 - y:5.1f}")
    OUT.write_text(json.dumps(results, indent=1))
    print(f"finished in {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
