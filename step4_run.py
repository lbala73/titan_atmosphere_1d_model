"""
Step 4 runner (4-gas cases), following the pre-registration in notes/research_plan.md.

Cases (all: 19 Feb 2012 column, 100 mbar bottom, gases condensed below 30 mbar, no sunlight, 4 haze verdict cases + zero tail):
  base4      Feb gases as observed (uses the cached darkness_preview columns; must reproduce notes/darkness_preview.json)
  gas_plus   C2H2, C2H6, HCN at the q_max column of the Vinatier 2015 files (+1 sigma)
  gas_minus  same at q_min (-1 sigma)
  s86        86S composite (sensitivity a): T 10 K colder above 1 mbar, tapering to zero at 10 mbar (log p), gases x2

Readouts: day 49 and 90; also the x1.5 cooling times (73.5 and 135 d); primary = geometric 300 km, secondary = the starting
300 km pressure. Gap = T - T_sat(p, own HCN), Hudson and Yu. Results -> notes/step4_results.json (one key per case).

    python -u step4_run.py base4            # seconds, cached
    python -u step4_run.py gas_plus gas_minus s86
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

import band_radiation as br
import cloud_onset as co
import convergence as cv
import convergence_repeat as cr
import darkness_preview as dp
import hindcast as hc
import provenance as prov
import validate_band_radiation as val

HERE = Path(__file__).resolve().parent
OUT = HERE / "notes" / "step4_results.json"
OUT.parent.mkdir(exist_ok=True)
DAY, DT, WORKERS = 86400.0, 0.25, 6
CASES = dp.CASES                                   # the same five haze cases as the darkness preview
READ_DAYS = {"day 49": 49.0, "day 90": 90.0, "day 49 x1.5": 73.5, "day 90 x1.5": 135.0}
GASES = ("C2H2", "C2H6", "HCN")


def say(msg):
    print(f"{time.strftime('%H:%M')}  {msg}", flush=True)


def condense(atm):
    vmr = {g: (np.where(atm.p_mid < cr.CONDENSE_BELOW_MBAR, q, 1e-12) if g != "CH4" else q) for g, q in atm.vmr.items()}
    return br.Atmosphere(atm.p_edges_mbar, atm.z_edges_km, vmr)


def gas_sigma(which):
    """Feb 2012 column with the three gases at the q_min (-1) or q_max (+1) column of the Vinatier 2015 file."""
    atm, T0 = cv.feb_atmosphere(p_bot=100.0)
    col = {"minus": 4, "plus": 5}[which]
    vmr = dict(atm.vmr)
    for g in GASES:
        _, rows = cv.obs.read(f"{hc.STEM}_profq_{g}.txt")
        vmr[g] = br.profile_on_layers(atm.p_mid, rows[:, 1], rows[:, col])
    return condense(br.Atmosphere(atm.p_edges_mbar, atm.z_edges_km, vmr)), T0


def s86():
    """86S composite: 10 K colder above 1 mbar, tapering to zero at 10 mbar (linear in log p); gases x2; same 1 mbar altitude anchor."""
    atm, T0 = cr.atmosphere(p_bot=100.0)
    lp = np.log10(atm.p_mid)
    w = np.where(atm.p_mid <= 1.0, 1.0, np.clip(1.0 - lp, 0.0, 1.0))   # 1 at p<=1 mbar, 0 at p>=10 mbar
    T = T0 - 10.0 * w
    z1 = float(np.interp(0.0, np.log10(atm.p_edges_mbar), atm.z_edges_km))
    z = br.hydrostatic_altitude(atm.p_edges_mbar, T, anchor_p_mbar=1.0, anchor_z_km=z1)
    vmr = {g: (q * 2.0 if g in GASES else q) for g, q in atm.vmr.items()}
    for g in GASES:
        vmr[g] = np.where(atm.p_mid < cr.CONDENSE_BELOW_MBAR, vmr[g], 1e-12)
    return br.Atmosphere(atm.p_edges_mbar, z, vmr), T


def get(case):
    if case == "base4":
        a, T = cr.atmosphere(p_bot=100.0)
        return a, T, dp.CACHE
    if case == "gas_plus":
        a, T = gas_sigma("plus")
    elif case == "gas_minus":
        a, T = gas_sigma("minus")
    elif case == "s86":
        a, T = s86()
    else:
        sys.exit(f"unknown case {case}")
    return a, T, HERE / "data" / f"step4_columns_{case}.pkl"


def run(case):
    t0 = time.time()
    atm, T0, cache = get(case)
    say(f"{case}: start T300 = {hc.at_300_km(atm, T0)[0]:.1f} K at {hc.at_300_km(atm, T0)[1]:.4f} mbar; building/loading opacity")
    hazes = [a * val.haze_absorption(atm, s, b) for s, b, a, _ in CASES]
    cols = prov.load_or_build_columns(cache, atm, T0, hazes, f"step4 {case}", workers=WORKERS, verbose=True)
    say(f"{case}: opacity ready after {(time.time() - t0) / 60:.1f} min")
    p_start = hc.at_300_km(atm, T0)[1]
    q_of = lambda p: float(np.exp(np.interp(np.log(p), np.log(atm.p_mid), np.log(atm.vmr["HCN"]))))
    res = {}
    print(f"{'haze case':34s}{'readout':>12s}{'T300':>8s}{'p300':>8s}{'HCN q':>9s}{'gap H':>8s}{'gap Y':>8s}{'fixed-p gap H/Y':>18s}", flush=True)
    for c, col in zip(CASES, cols):
        _, Tt = col.integrate(T0, 135.0 * DAY, DT * DAY)
        for name, day in READ_DAYS.items():
            T = Tt[int(round(day / DT))]
            T300, p300 = hc.at_300_km(atm, T)
            q = q_of(p300)
            h, y = float(co.saturation_temperature(p300, q)), float(co.saturation_temperature(p300, q, "yu2023"))
            Tf = float(np.interp(np.log(p_start), np.log(atm.p_mid), T))
            qf = q_of(p_start)
            hf, yf = float(co.saturation_temperature(p_start, qf)), float(co.saturation_temperature(p_start, qf, "yu2023"))
            res[f"{dp.label(c)} {name}"] = dict(T300=float(T300), p300=float(p300), q_hcn=q, Tsat_hudson=h, Tsat_yu=y,
                                                gap_hudson=float(T300 - h), gap_yu=float(T300 - y),
                                                T_fixed_p=Tf, gap_fixed_hudson=Tf - hf, gap_fixed_yu=Tf - yf)
            print(f"{dp.label(c):34s}{name:>12s}{T300:8.1f}{p300:8.4f}{q:9.1e}{T300 - h:8.1f}{T300 - y:8.1f}"
                  f"{Tf - hf:10.1f}/{Tf - yf:6.1f}", flush=True)
    allres = json.loads(OUT.read_text()) if OUT.exists() else {}
    allres[case] = res
    OUT.write_text(json.dumps(allres, indent=1))
    say(f"{case}: finished in {(time.time() - t0) / 60:.1f} min")
    return res


if __name__ == "__main__":
    for c in sys.argv[1:]:
        run(c)
