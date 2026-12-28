"""
Step 1b: independent haze test, March 2015 (Ls 66), south pole
===============================================================
Pre-registered in notes/research_plan.md (Step 1b), rule fixed before the first run:
  Mathe 2020 temperature (Ls66, 78S) and gases (81S); haze = OBSERVED extinction at 1090 cm-1 from Vinatier et al. (2020),
  81.3S, 17 Mar 2015 (data/vinatier2020/..81S_Lon_126W_k_ext..). Teanby 2017 Table 1, 2015/03 long-wave cooling at 80S:
  0.1 mbar 0.11 K/day, 1 mbar 0.04 K/day (0.01 mbar 1.2 K/day reported only: propyne is missing here).
  PASS: primary haze case (flat above 600 cm-1, nu^2 tail) within 1/1.5 .. 1.5 of Teanby at BOTH 0.1 and 1 mbar. A fail is a fail.
  Expectation fixed in advance: missing gases (C3H4, C6H6, C3H8, CO) can only lower the model, so the ratio should be at or below 1;
  a ratio near 1 or above means the haze is compensating for something.
Deeper than the observed profile (1.75 mbar) the haze follows the low-latitude profile scaled to match at 1.75 mbar.
The 79S 'k_ext' file duplicates the mass-mixing-ratio file (checked: identical), so the 81S file is used.

    python -u step1b_haze_2015.py 4      # four gases, ~15-20 min
    python -u step1b_haze_2015.py 8      # plus CO2, C2H4, C4H2, HC3N (Ls66 abundances), ~1-2 h
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

import band_radiation as br
import polar_profiles as pp
import provenance as prov
import validate_band_radiation as val
import validate_polar_cooling as vc
import step3_build as s3

HERE = Path(__file__).resolve().parent
NGAS = sys.argv[1] if len(sys.argv) > 1 else "4"
MATCHED_T = len(sys.argv) > 2 and sys.argv[2] == "T81"      # deviation recorded 2026-12-25: temperature from the haze file (81.3S)
ALLOW_MISMATCH = "mismatch" in sys.argv[2:]                  # reproduces the first (mismatched) run; otherwise a mismatch stops the run
TAG = NGAS + ("_T81" if MATCHED_T else "")
LEVELS = np.array([0.01, 0.1, 1.0])
TEANBY = np.array([1.2, 0.11, 0.04])          # 2015/03, K/day
HAZES = [("gases only", None, None), ("flat, nu^2 tail (primary)", "flat", 2.0), ("linear, nu^2 tail", "linear", 2.0),
         ("flat, nu^1 tail", "flat", 1.0), ("flat, no tail (diagnostic)", "flat", None)]
PRIMARY = 1
FILE = pp.DATA_DIR.parent / "vinatier2020" / "Ls_066_Lat_81S_Lon_126W_k_ext_HAZE_VINATIER2020.txt"


def read_extinction(path):
    rows = []
    for line in path.read_text(encoding="latin-1").splitlines():
        s = line.split()
        if len(s) == 7 and s[0][0].isdigit():
            rows.append([float(x) for x in s])
    a = np.array(rows)
    return a[:, 1], a[:, 2], a[:, 6], a[:, 0]    # pressure [mbar], k_ext [cm-1], temperature [K], altitude [km]


def main():
    t0 = time.time()
    vc.REPEAT, vc.CONDENSED, vc.P_BOT = True, True, 100.0          # same setup as the Step 1 repeat
    atm, T = vc.epoch_atmosphere("Ls66")
    if NGAS == "8":
        atm = s3.with_new_gases(atm, "Ls66")
    p = atm.p_mid
    # observed haze on the layers
    po, ko, To, zo = read_extinction(FILE)
    if MATCHED_T:
        # Same 81.3S limb retrieval as the haze: its own temperature and altitude inside its pressure range; below it the old
        # profile plus the mismatch at the file's deepest level, tapering to zero at 20 mbar (as in the Step 1 repeat).
        lp = np.log(p)
        in_file = (p >= po.min()) & (p <= po.max())
        T_file = np.interp(lp, np.log(po), To)
        shift = np.interp(np.log(po.max()), np.log(po), To) - np.interp(np.log(po.max()), lp, T)
        w = np.clip((np.log(20.0) - lp) / (np.log(20.0) - np.log(po.max())), 0.0, 1.0)
        Tn = np.where(in_file, T_file, np.where(p > po.max(), T + shift * w, T_file))
        z_anchor = float(np.interp(np.log(1.0), np.log(po), zo))
        z = br.hydrostatic_altitude(atm.p_edges_mbar, Tn, anchor_p_mbar=1.0, anchor_z_km=z_anchor)
        atm = br.Atmosphere(atm.p_edges_mbar, z, atm.vmr)
        print("MATCHED temperature (81.3S, Vinatier 2020) used; old Mathe 78S values for comparison:", flush=True)
        for lev in (0.03, 0.1, 1.0):
            print(f"   {lev} mbar: {np.interp(np.log(lev), lp, Tn):.1f} K (was {np.interp(np.log(lev), lp, T):.1f} K)", flush=True)
        T = Tn
    try:
        d = prov.check_temperature_agreement('Step 1b temperature vs haze-file temperature', atm.p_mid, T, po, To)
        print('temperature agrees with the haze file column (K difference at 0.03/0.1/1 mbar):', {k: round(v, 1) for k, v in d.items()}, flush=True)
    except ValueError as err:
        if not ALLOW_MISMATCH:
            raise
        print('WARNING (allowed by the mismatch flag):', err, flush=True)
    k_model = val.haze_absorption(atm, "flat", None)[:, -1]       # model k at 1090 cm-1 (flat shape = 1 above 600)
    k_obs = np.exp(np.interp(np.log(p), np.log(po), np.log(ko)))
    deep = p > po.max()
    ratio = np.exp(np.interp(np.log(po.max()), np.log(p), np.log(k_obs / k_model)))
    k_obs[deep] = k_model[deep] * ratio
    scale = k_obs / k_model
    print(f"observed 1090 cm-1 extinction vs the low-latitude model profile (model x1):", flush=True)
    for lev in (0.03, 0.1, 0.3, 1.0):
        i = np.argmin(abs(np.log(p) - np.log(lev)))
        print(f"   {p[i]:.3f} mbar: observed {k_obs[i]:.2e} cm-1, model x1 {k_model[i]:.2e}, observed/model = {scale[i]:.2f}", flush=True)
    hazes = [None if s is None else val.haze_absorption(atm, s, b) * scale[:, None] for _, s, b in HAZES]
    cache = HERE / "data" / f"step1b_columns_{TAG}gas.pkl"
    cols = prov.load_or_build_columns(cache, atm, T, hazes, f"step1b {TAG}", workers=6, verbose=True)
    print(f"  opacity ready after {(time.time() - t0) / 60:.0f} min", flush=True)
    res = {}
    print(f"\nCooling [K/day] at the observed March 2015 state, {NGAS} gases (model / Teanby 2015/03 = ratio)")
    print(f"{'':32s}" + "".join(f"{x:>22.2f} mbar" for x in LEVELS))
    for (label, _, _), col in zip(HAZES, cols):
        cool = -col.heating_rate(T) * 86400.0
        m = np.exp(np.interp(np.log(LEVELS), np.log(p), np.log(np.clip(cool, 1e-9, None))))
        res[label] = m.tolist()
        print(f"{label:32s}" + "".join(f"{m[i]:9.3f} / {TEANBY[i]:5.2f} = {m[i] / TEANBY[i]:5.2f}" for i in range(3)), flush=True)
    m = np.array(res[HAZES[PRIMARY][0]])
    r = m / TEANBY
    ok = all(1 / 1.5 <= r[i] <= 1.5 for i in (1, 2))
    print(f"\nprimary: ratio {r[1]:.2f} at 0.1 mbar, {r[2]:.2f} at 1 mbar -> STEP 1b {'PASS' if ok else 'FAIL'} ({NGAS} gases)")
    (HERE / "notes").mkdir(exist_ok=True)
    json.dump(dict(ngas=NGAS, levels=LEVELS.tolist(), teanby=TEANBY.tolist(), cooling=res, ratio_primary=r.tolist(), passed=bool(ok)),
              open(HERE / "notes" / f"step1b_{TAG}gas.json", "w"), indent=1)
    print(f"finished in {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
