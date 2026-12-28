"""
Step 1, revised: constrain the polar haze with Teanby et al. (2017) cooling rates
=================================================================================
Design fixed in notes/research_plan.md (2026-12-24) before this run. Not a validation of the model: the three
epochs were seen in earlier runs, so this is calibration, and the independent test is March 2015 (step 1b).

Setup: the Step 1 repeat's atmosphere (100 mbar bottom, deep extension from the Feb 2012 profile) with C2H2, C2H6
and HCN condensed out below 30 mbar. Four gases only (CH4, C2H2, C2H6, HCN).

Haze cases (amplitude x low-latitude profile, mid-IR shape, far-IR tail below 600 cm^-1):
  linear (nu/1090) with nu^2 tail : x1, x0.3, x0.1     smooth shape, the main family
  flat with nu^2 tail             : x1, x0.3, x0.1     the earlier shape
  flat, zero below 600 cm^-1      : x1                 diagnostic bound only (a step; not physical)
nu^1 tails are dropped: at equal amplitude they cool more than nu^2 and are nearly degenerate with a larger amplitude.

A case is ALLOWED at an epoch if model/Teanby is within 1.5 at 0.1 mbar and within 2 at 0.01 mbar (1 mbar reported only).
Reported: allowed at all three epochs; allowed at Ls 11 and Ls 25 only (Ls 5 is at 74S, Teanby's table is at 80S).

    python -u calibrate_haze.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.argv = [sys.argv[0], "repeat", "condensed"]        # the 100 mbar, condensed-gas setup of validate_polar_cooling.py
import band_radiation as br
import validate_band_radiation as val
import validate_polar_cooling as v

EPOCHS = {"Ls05": "2010/01", "Ls11": "2010/01", "Ls25": "2011/09"}
CASES = [("linear", 2.0, a) for a in (1.0, 0.3, 0.1)] + [("flat", 2.0, a) for a in (1.0, 0.3, 0.1)] + [("flat", None, 1.0)]
FACTOR = {0.01: 2.0, 0.1: 1.5}
OUT = Path(__file__).resolve().parent / "notes" / "step1_haze_calibration.json"


def label(case):
    shape, b, a = case
    return f"{shape} + {'no tail (diagnostic)' if b is None else f'nu^{b:g} tail'} x{a:g}"


def main() -> None:
    t0 = time.time()
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    for key in EPOCHS:
        if key in results:
            continue
        atm, T = v.epoch_atmosphere(key)
        print(f"\n{key}: building opacity for {len(CASES)} haze cases ...", flush=True)
        cols = br.build_columns(atm, T, [a * val.haze_absorption(atm, s, b) for s, b, a in CASES], workers=4)
        print(f"  done after {(time.time() - t0) / 60:.0f} min", flush=True)
        p = atm.p_mid
        results[key] = {label(c): [float(x) for x in np.exp(np.interp(
            np.log(v.LEVELS), np.log(p), np.log(np.clip(-col.heating_rate(T) * v.DAY, 1e-9, None))))]
            for c, col in zip(CASES, cols)}
        OUT.parent.mkdir(exist_ok=True)           # a fresh clone has no notes/ (it is git-ignored)
        OUT.write_text(json.dumps(results, indent=1))

    print("\nmodel / Teanby (K/day ratio) at 0.01, 0.1, 1 mbar; * = within the marks at that level")
    allowed = {k: {} for k in EPOCHS}
    for key, col_name in EPOCHS.items():
        target = v.TEANBY[col_name]
        print(f"\n{key} against Teanby {col_name}")
        for c in CASES:
            r = np.array(results[key][label(c)]) / target
            ok = all(1.0 / FACTOR[lev] <= r[i] <= FACTOR[lev] for i, lev in enumerate(v.LEVELS) if lev in FACTOR)
            allowed[key][label(c)] = ok
            print(f"  {label(c):40s}" + "".join(f"{x:7.2f}" for x in r) + ("   allowed" if ok else ""))
    print("\nAllowed haze cases")
    for c in CASES:
        l = label(c)
        print(f"  {l:40s} all three epochs: {all(allowed[k][l] for k in EPOCHS)!s:5}   Ls 11 and Ls 25 only: "
              f"{all(allowed[k][l] for k in ('Ls11', 'Ls25'))}")
    print(f"finished in {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
