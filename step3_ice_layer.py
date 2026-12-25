"""
Step 3, part 5: bounding test for an extra absorbing layer (ice or haze) at 300 km
===================================================================================
19 Feb 2012 column, 100 mbar bottom, four gases (the 8-gas change was -1.4 to -2.6 K), no sunlight, 90 days, base haze
flat + nu^2 tail x0.3 (a calibrated case). An extra grey absorber of vertical infrared optical depth EPS is spread over the layers
with 0.03 < p < 0.06 mbar (about 300 km), present from day 0. One opacity build serves all EPS values.
This is an upper bound on a precursor layer: real ice is not grey, only forms near saturation, and absorbs radiation
from its surroundings in the full model (it is included here); EPS is the quantity to compare with observed cloud/haze optical depth.

    python -u step3_ice_layer.py
"""
import json
import pickle
import time
import numpy as np
import band_radiation as br
import cloud_onset as co
import convergence_repeat as cr
import hindcast as hc
import provenance as prov
import validate_band_radiation as val

DAY, N_DAYS, DT = 86400.0, 90, 0.25
EPS = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
P_LO, P_HI = 0.03, 0.06
CACHE = "data/step3_ice_columns.pkl"
P_FIX = 0.0447                      # mbar, middle layer of the extra absorber (fixed-pressure readout)


def main():
    t0 = time.time()
    atm, T0 = cr.atmosphere(p_bot=100.0)
    base = 0.3 * val.haze_absorption(atm, "flat", 2.0)
    sel = (atm.p_mid > P_LO) & (atm.p_mid < P_HI)
    dz_cm = np.abs(np.diff(atm.z_edges_km)) * 1e5
    print(f"layers used for the extra absorber: p = {atm.p_mid[sel].round(4)} mbar, thickness {dz_cm[sel].sum() / 1e5:.0f} km", flush=True)
    hazes = []
    for e in EPS:
        k = np.zeros(len(atm.p_mid))
        k[sel] = e / dz_cm[sel].sum()
        hazes.append(base + k[:, None])
    cols = prov.load_or_build_columns(CACHE, atm, T0, hazes, "ice layer", workers=6, verbose=True)
    print(f"  opacity ready after {(time.time() - t0) / 60:.0f} min", flush=True)
    res = {}
    print(f"\nstart T(300 km) = {hc.at_300_km(atm, T0)[0]:.1f} K")
    print(f"{'EPS (IR optical depth)':>24s}{'day':>5s}{'T300':>8s}{'too warm by H/Y':>20s}")
    for e, col in zip(EPS, cols):
        _, Tt = col.integrate(T0, N_DAYS * DAY, DT * DAY)
        for d in (49, 90):
            Td = Tt[int(round(d / DT))]
            T, p = hc.at_300_km(atm, Td)
            q = float(np.exp(np.interp(np.log(p), np.log(atm.p_mid), np.log(atm.vmr["HCN"]))))
            h, y = float(co.saturation_temperature(p, q)), float(co.saturation_temperature(p, q, "yu2023"))
            # fixed-pressure readout (the one to use when a layer cools strongly: the geometric 300 km moves to lower pressure)
            Tf = float(np.interp(np.log(P_FIX), np.log(atm.p_mid), Td))
            qf = float(np.exp(np.interp(np.log(P_FIX), np.log(atm.p_mid), np.log(atm.vmr["HCN"]))))
            hf, yf = float(co.saturation_temperature(P_FIX, qf)), float(co.saturation_temperature(P_FIX, qf, "yu2023"))
            res[f"eps {e:g} day {d}"] = dict(T300=float(T), p300=float(p), gap_hudson=float(T - h), gap_yu=float(T - y),
                                             T_fixed_p=Tf, gap_fixed_hudson=Tf - hf, gap_fixed_yu=Tf - yf)
            print(f"{e:24g}{d:5d}{T:8.1f}{T - h:12.1f}/{T - y:5.1f}   fixed p {P_FIX:.4f} mbar: {Tf:7.1f} K, {Tf - hf:6.1f}/{Tf - yf:6.1f}", flush=True)
    for d in (49, 90):
        g = [res[f"eps {e:g} day {d}"]["gap_fixed_hudson"] for e in EPS]      # fixed-pressure readout (monotonic)
        pos = [i for i in range(1, len(EPS)) if g[i] <= 0 < g[i - 1]]
        txt = ("closes between EPS = %g and %g" % (EPS[pos[0] - 1], EPS[pos[0]])) if pos else (
            "closes only above EPS = %g" % EPS[-1] if g[-1] > 0 else "already closed")
        print(f"day {d}: gap with no extra layer {g[0]:.1f} K (Hudson); {txt}")
    open("notes/step3_ice_layer.json", "w").write(json.dumps(res, indent=1))
    print(f"finished in {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
