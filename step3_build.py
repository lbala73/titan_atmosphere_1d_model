"""
Step 3, part 2: add CO2, C2H4, C4H2, HC3N and time the opacity build
====================================================================
Same atmosphere as darkness_preview.py (19 Feb 2012, 81.5S, 100 mbar bottom, gases condensed below 30 mbar),
plus the four new gases at their HIGH abundance (March 2015, Ls 66; the LOW bracket is Sept 2011, Ls 25).
The high case keeps the most lines, so it is the slowest build. The abundance of the new gases in Feb 2012 was
not measured; it is bracketed (notes/research_plan.md, Step 3).

Stages (each timed, results saved to notes/step3_build.log):
  1  band check: for each new gas alone, where does it absorb most? (must be near its known band)
  2  timed 8-gas opacity build, 6 workers, the five darkness-preview haze cases -> data/step3_columns_high.pkl
  3  zero-gas check: new gases at q = 0 must reproduce the cached 4-gas result (darkness_preview columns)

    python -u step3_build.py
"""

import pickle
import sys
import time
from pathlib import Path

import numpy as np

import band_radiation as br
import convergence_repeat as cr
import polar_profiles as pp
import provenance as prov
import validate_band_radiation as val

HERE = Path(__file__).resolve().parent
CACHE_4GAS = HERE / "data" / "darkness_preview_columns.pkl"
CACHE_8GAS = HERE / "data" / "step3_columns_high.pkl"
NEW = ("CO2", "C2H4", "C4H2", "HC3N")
BAND = {"CO2": 667.0, "C2H4": 949.0, "C4H2": 628.0, "HC3N": 663.0}     # main bands, cm^-1
CONDENSE_BELOW_MBAR = cr.CONDENSE_BELOW_MBAR
WORKERS = 6
CASES = [("linear", 2.0, 0.3), ("flat", 2.0, 0.3), ("flat", 2.0, 0.1), ("linear", 2.0, 1.0), ("flat", None, 1.0)]


def say(msg):
    print(f"{time.strftime('%H:%M')}  {msg}", flush=True)


def mathe_profile(epoch, gas, p_mid):
    """Mathe et al. 2020 abundance on the layer midpoints (end values held outside the data, as for February)."""
    e = pp.EPOCHS[epoch]
    prof = pp.read_profile_file(pp.DATA_DIR / f"{e.abundance_stem}_profq_{gas}_MATHE2020.txt")
    q = np.where(prof["value"] > 0, prof["value"], 1e-14)
    return br.profile_on_layers(p_mid, prof["p_mbar"], q), prof


def with_new_gases(atm, epoch, scale=1.0):
    vmr = dict(atm.vmr)
    for g in NEW:
        q, _ = mathe_profile(epoch, g, atm.p_mid)
        vmr[g] = np.where(atm.p_mid < CONDENSE_BELOW_MBAR, q, 1e-12) * scale
    return br.Atmosphere(atm.p_edges_mbar, atm.z_edges_km, vmr)


def main():
    t_start = time.time()
    atm4, T0 = cr.atmosphere(p_bot=100.0)
    atm8 = with_new_gases(atm4, "Ls66")

    say("abundances of the new gases (mixing ratio) at 1, 0.1, 0.03 mbar; Ls66 (high) and Ls25 (low)")
    for ep in ("Ls66", "Ls25"):
        for g in NEW:
            q, prof = mathe_profile(ep, g, np.array([1.0, 0.1, 0.03]))
            flags = np.interp(np.log([1.0, 0.1, 0.03]), np.log(prof["p_mbar"]), prof["flag"]).round().astype(int)
            print(f"   {ep} {g:5s} " + "  ".join(f"{x:.2e}(f{f})" for x, f in zip(q, flags))
                  + f"   data {prof['p_mbar'].min():.1e}-{prof['p_mbar'].max():.1e} mbar", flush=True)

    # ---- 1. band check -------------------------------------------------------------------------------------
    say("stage 1: band check (one new gas at a time)")
    ok = True
    for g in NEW:
        solo = br.Atmosphere(atm8.p_edges_mbar, atm8.z_edges_km, {g: atm8.vmr[g]})
        centres = np.arange(BAND[g] - 100, BAND[g] + 101, 20.0)
        far = np.array([c for c in (310.0, 1150.0) if abs(c - BAND[g]) > 200])
        edges = np.concatenate([centres, far])
        mean_tau = []
        for c in edges:
            tau = br._bin_optical_depth(solo, T0, c - 10, c + 10, 0.5, 1e-6)
            mean_tau.append(0.0 if tau is None else float(tau.sum(axis=0).mean()))
        i = int(np.argmax(mean_tau))
        good = abs(edges[i] - BAND[g]) <= 30
        ok &= good
        say(f"  {g}: strongest bin centre {edges[i]:.0f} cm-1 (mean column tau {mean_tau[i]:.2e}); expected {BAND[g]:.0f}; "
            f"{'ok' if good else 'NOT NEAR EXPECTED BAND'}")
    say(f"band check: {'PASS' if ok else 'FAIL'}")
    if not ok:
        sys.exit("band check failed; stopping before the long build")

    # ---- 2. timed build ------------------------------------------------------------------------------------
    say(f"stage 2: timed 8-gas opacity build, {WORKERS} workers")
    t0 = time.time()
    hazes = [a * val.haze_absorption(atm8, s, b) for s, b, a in CASES]
    cols = prov.load_or_build_columns(CACHE_8GAS, atm8, T0, hazes, "step3 8-gas", workers=WORKERS, verbose=True)
    say(f"  8-gas build took {(time.time() - t0) / 60:.1f} min (4-gas builds took about 13)")

    # ---- 3. zero-gas check ---------------------------------------------------------------------------------
    say("stage 3: zero-gas check (new gases at q = 0 against the cached 4-gas columns, flat nu^2 x0.3 haze)")
    t0 = time.time()
    atm0 = with_new_gases(atm4, "Ls66", scale=0.0)
    col0 = br.build_columns(atm0, T0, [0.3 * val.haze_absorption(atm0, "flat", 2.0)], workers=WORKERS)[0]
    ref = pickle.loads(CACHE_4GAS.read_bytes())[1]          # darkness_preview CASES[1] = flat nu^2 x0.3
    a, b = col0.heating_rate(T0), ref.heating_rate(T0)
    rel = float(np.max(np.abs(a - b)) / np.max(np.abs(b)))
    say(f"  zero-gas check: max relative difference in heating rate {rel:.2e} -> {'PASS' if rel < 1e-6 else 'FAIL'}"
        f"  ({(time.time() - t0) / 60:.1f} min)")

    # ---- first look at what the new gases do at the starting temperature ---------------------------------------
    print("\ncooling at the start, K/day at selected pressures (flat nu^2 x0.3 haze), 4 gases vs 8 gases")
    c4 = -86400 * ref.heating_rate(T0)
    c8 = -86400 * cols[1].heating_rate(T0)
    for p in (0.01, 0.03, 0.1, 0.3, 1.0):
        j = int(np.argmin(np.abs(np.log(atm4.p_mid / p))))
        print(f"   p = {atm4.p_mid[j]:.3f} mbar   4 gases {c4[j]:6.3f}   8 gases {c8[j]:6.3f}   ratio {c8[j] / c4[j]:5.2f}")
    say(f"total {(time.time() - t_start) / 60:.0f} min")


if __name__ == "__main__":
    main()
