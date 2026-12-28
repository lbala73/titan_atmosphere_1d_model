"""
Step 5: what enrichment closes the gap? (design in notes/research_plan.md, "STEP 5 DESIGN")
Case names: C15 = measured Mar 2015 profiles of the three gases (added after the scan, 2026-12-27);  A<f> = C2H2, C2H6, HCN all x f;  B<f> = HCN alone x f.  Uses step4_run.run (same readouts); results -> notes/step5_results.json.

    python -u step5_scan.py A10 A100 A30 A3 B36 A300 B300
"""
import sys
from pathlib import Path

import numpy as np

import band_radiation as br
import convergence_repeat as cr
import step4_run as s4

HERE = Path(__file__).resolve().parent
s4.OUT = HERE / "notes" / "step5_results.json"
s4.OUT.parent.mkdir(exist_ok=True)
_orig_get = s4.get


def get5(case):
    if case.startswith("C15cold"):
        # C15 composition, start dT colder above 1 mbar (tapering to 0 at 10 mbar, linear in log p), same 1 mbar altitude anchor as the 86S composite
        dT = float(case[len("C15cold"):])
        atm, T0 = get5("C15")[:2]
        lp = np.log10(atm.p_mid)
        w = np.where(atm.p_mid <= 1.0, 1.0, np.clip(1.0 - lp, 0.0, 1.0))
        T = T0 - dT * w
        z1 = float(np.interp(0.0, np.log10(atm.p_edges_mbar), atm.z_edges_km))
        z = br.hydrostatic_altitude(atm.p_edges_mbar, T, anchor_p_mbar=1.0, anchor_z_km=z1)
        return br.Atmosphere(atm.p_edges_mbar, z, atm.vmr), T, HERE / "data" / f"step5_columns_{case}.pkl"
    if case == "C15":
        # measured composition: Mathe 2020 Mar 2015 (Ls66, 81S) profiles of HCN, C2H2, C2H6 in the Feb 2012 column, from day 0
        import step3_build as s3
        atm, T = cr.atmosphere(p_bot=100.0)
        vmr = dict(atm.vmr)
        for g in ("HCN", "C2H2", "C2H6"):
            q, _ = s3.mathe_profile("Ls66", g, atm.p_mid)
            vmr[g] = np.where(atm.p_mid < cr.CONDENSE_BELOW_MBAR, q, 1e-12)
        return br.Atmosphere(atm.p_edges_mbar, atm.z_edges_km, vmr), T, HERE / "data" / "step5_columns_C15.pkl"
    if case[0] not in "AB" or not case[1:].isdigit():
        return _orig_get(case)
    f = float(case[1:])
    atm, T = cr.atmosphere(p_bot=100.0)
    scaled = ("C2H2", "C2H6", "HCN") if case[0] == "A" else ("HCN",)
    vmr = {g: (np.where(atm.p_mid < cr.CONDENSE_BELOW_MBAR, q * f, q) if g in scaled else q) for g, q in atm.vmr.items()}
    return br.Atmosphere(atm.p_edges_mbar, atm.z_edges_km, vmr), T, HERE / "data" / f"step5_columns_{case}.pkl"


s4.get = get5

if __name__ == "__main__":
    for c in sys.argv[1:]:
        s4.run(c)
