"""
Step 2 repeat at the corrected baseline (bottom boundary 100 mbar)
==================================================================
The first pass (convergence.py) failed on the bottom boundary: 10 -> 100 mbar moved T(300 km) by -5.4 K.
This repeats the seven tests with the 100 mbar bottom as the baseline, same limits as before
(decisions recorded in notes/research_plan.md on 2026-12-24 before this run).

  baseline   50 layers, 1e-3 to 100 mbar (10 per decade), dt 0.25 d, 20 cm^-1 bins, 4 angles, frozen opacity
  layers 100 | top 1e-4 mbar (60 layers) | dt halved | rebuilt opacity | bins 10 cm^-1 | angles 8 | bottom 300 mbar

C2H2, C2H6 and HCN are condensed out (1e-12) below 30 mbar in every case, as validate_band_radiation.py does; the
first pass held them at their 3 mbar values to the bottom. The effect of that change is reported against the
first-pass 100 mbar result (limit 2 K). Everything is recomputed, nothing is reused from the first pass.
The first opacity build of the rebuilt-opacity case reuses the baseline opacity (identical atmosphere).

    python -u convergence_repeat.py
"""

import json
import pickle
import time
from pathlib import Path

import numpy as np

import band_radiation as br
import convergence as cv
from convergence import DAY, N_DAYS, build, feb_atmosphere, outcome, run_frozen, say

CONDENSE_BELOW_MBAR = 30.0       # gases below this pressure are condensed out (1e-12), as in validate_band_radiation.py
FIRST = cv.RESULTS
RESULTS = Path(__file__).resolve().parent / "notes" / "step2_repeat_results.json"
RESULTS.parent.mkdir(exist_ok=True)
CACHE = Path(__file__).resolve().parent / "data" / "step2_repeat_baseline.pkl"
LIMITS = {"layers 100": 2.0, "top 1e-4 mbar": 2.0, "dt halved": 0.5, "rebuilt opacity": 2.0,
          "bins 10 cm-1": 2.0, "angles 8": 1.0, "bottom 300 mbar": 2.0}


def atmosphere(**kw):
    """feb_atmosphere with C2H2, C2H6 and HCN condensed out (1e-12) where p > 30 mbar: at the 70 K tropopause
    they are far above saturation, and holding the 3 mbar values down to 100 mbar would leave unphysical absorbers."""
    atm, T = cv.feb_atmosphere(**kw)
    vmr = {g: (np.where(atm.p_mid < CONDENSE_BELOW_MBAR, q, 1e-12) if g != "CH4" else q) for g, q in atm.vmr.items()}
    return br.Atmosphere(atm.p_edges_mbar, atm.z_edges_km, vmr), T


def main() -> None:
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}

    def save(name, res):
        results[name] = res
        RESULTS.write_text(json.dumps(results, indent=1))
        say(f"{name}: T300 = {res['T300']:.2f} K (p300 {res['p300']:.4f} mbar)")

    atm, T0 = atmosphere(p_bot=100.0)
    if CACHE.exists():
        col0 = pickle.loads(CACHE.read_bytes())
        import provenance as prov
        prov.check_columns(col0, atm, T0, 'step 2 baseline')
    else:
        say("baseline: opacity")
        col0 = build(atm, T0)
        CACHE.write_bytes(pickle.dumps(col0))
    if "baseline" not in results:
        save("baseline", run_frozen(atm, T0, col0, 0.25))
    if "dt halved" not in results:
        save("dt halved", run_frozen(atm, T0, col0, 0.125))

    if "angles 8" not in results:
        say("angles 8: opacity")
        save("angles 8", run_frozen(atm, T0, build(atm, T0, n_angles=8), 0.25))

    if "bins 10 cm-1" not in results:
        say("bins 10: opacity")
        br.BIN_WIDTH = 10.0
        try:
            save("bins 10 cm-1", run_frozen(atm, T0, build(atm, T0), 0.25))
        finally:
            br.BIN_WIDTH = 20.0

    for name, kw in (("top 1e-4 mbar", dict(p_top=1e-4, p_bot=100.0)),
                     ("bottom 300 mbar", dict(p_bot=300.0)),
                     ("layers 100", dict(p_bot=100.0, n_layers=100))):
        if name not in results:
            say(f"{name}: opacity")
            a, T = atmosphere(**kw)
            save(name, run_frozen(a, T, build(a, T), 0.25))

    if "rebuilt opacity" not in results:
        say("rebuilt opacity: starts (rebuild when any layer drifts 10 K)")
        count = [0]

        def builder(a, T, **kw):
            count[0] += 1
            if count[0] == 1:                      # same atmosphere and temperature as col0: reuse it
                say("  opacity build 1: reusing the baseline opacity")
                return col0
            say(f"  opacity build {count[0]}")
            return build(a, T, T_bottom=kw.get("T_bottom"))

        _, live, rb = br.integrate_with_rebuild(atm, T0, N_DAYS * DAY, 0.25 * DAY, max_drift_K=10.0,
                                                builder=builder)
        res = outcome(atm, live[-1])
        res["rebuilds_days"] = [round(x / DAY, 1) for x in rb]
        save("rebuilt opacity", res)

    base = results["baseline"]["T300"]
    print(f"\nSTEP 2 REPEAT (100 mbar bottom): baseline T(300 km) = {base:.2f} K; change after each test")
    ok = True
    for name, lim in LIMITS.items():
        d = results[name]["T300"] - base
        good = abs(d) <= lim
        ok &= good
        print(f"  {name:18s} {d:+6.2f} K   limit {lim} K   {'pass' if good else 'FAIL'}")
    first = json.loads(FIRST.read_text()) if FIRST.exists() else {}
    if "bottom 100 mbar" in first:
        d = base - first["bottom 100 mbar"]["T300"]
        print(f"  condensing gases below {CONDENSE_BELOW_MBAR:.0f} mbar (baseline vs first-pass 100 mbar run, uncondensed): "
              f"{d:+.2f} K   limit 2.0 K   {'pass' if abs(d) <= 2.0 else 'FAIL'}")
        ok &= abs(d) <= 2.0
    print("STEP 2 REPEAT:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"finished in {(time.time() - t0) / 60:.0f} min")
