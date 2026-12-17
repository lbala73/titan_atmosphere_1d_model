"""
Two quick tests of what could close the gap between the 19 Feb 2012 profile and HCN saturation
===========================================================================================
Same setup as hindcast.py (80S profile, 90 days, frozen opacity, 10 mbar bottom, four gases).

 Test 1  Polar haze: scale the haze absorption by 1, 3, 10 (cooling only; the sunlight
         optical depth is scaled the same way) under three far-IR haze assumptions.
 Test 2  Gas enrichment: scale C2H2, C2H6 and HCN together by 10, 30, 100 (uniform in height,
         applied at day 0, so a generous bound) and compare with the freezing temperature
         for the enriched HCN as well as for February's.

Scenarios: A  no sunlight                 B  seasonal sunlight, no other heating.
(Scenario C is not used: its balance term cancels any change in cooling by construction.)

    python -u levers.py
"""

import pickle
import time
from pathlib import Path

import numpy as np

import band_radiation as br
import cloud_onset as co
import hindcast as hc
import solar_heating as sh
import validate_band_radiation as val


DAY = 86400.0
DATA = Path(__file__).resolve().parent / "data"
FAR_IR = (("far-IR cut", None), ("far-IR nu^2", 2.0), ("far-IR nu^1", 1.0))


def build_cached(name, atm, T0, hazes):
    path = DATA / f"levers_{name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    cols = br.build_columns(atm, T0, hazes, workers=4)
    path.write_bytes(pickle.dumps(cols))
    return cols


def evaluate(atm, T0, col, q_scale, haze_factor):
    """Day-90 temperature at geometric 300 km for scenarios A and B, with distance from saturation."""
    days = np.arange(0, hc.N_DAYS + hc.DT_DAYS, hc.DT_DAYS)
    p, q = atm.p_mid, atm.vmr["HCN"]

    def end(heating):
        extra = None
        if heating is not None:
            extra = lambda t: heating[min(int(round(t / DAY / hc.DT_DAYS)), len(days) - 1)]
        _, Tt = col.integrate(T0, hc.N_DAYS * DAY, hc.DT_DAYS * DAY, extra)
        T300, p300 = hc.at_300_km(atm, Tt[-1])
        qq = np.exp(np.interp(np.log(p300), np.log(p), np.log(q)))
        return T300, T300 - float(co.saturation_temperature(p300, qq))

    out = {"A": end(None)}
    B = [end(sh.heating_history(days, p, atm.z_mid, hc.LAT, hc.LS_START,
                                0.1 * haze_factor, which)) for which in ("low", "high")]
    out["B"] = (min(b[0] for b in B), max(b[0] for b in B), min(b[1] for b in B), max(b[1] for b in B))
    return out


def line(label, r):
    a, b = r["A"], r["B"]
    return (f"  {label:22s} A {a[0]:4.0f} K  short {a[1]:3.0f} K   |   "
            f"B {b[0]:4.0f}-{b[1]:3.0f} K  short {b[2]:3.0f}-{b[3]:3.0f} K")


def main() -> None:
    t0 = time.time()
    atm, T0 = hc.february_atmosphere()
    print(f"start: {T0[np.argmin(abs(atm.p_mid - 0.0549))]:.1f} K at 0.055 mbar; "
          f"HCN freezing temperature there 113 K (Feb HCN), 126 K (HCN = 1e-5)\n", flush=True)

    print("TEST 1: polar haze (Feb gases)")
    factors = (1.0, 3.0, 10.0)
    hazes = [val.haze_absorption(atm, "flat", b) * f for f in factors for _, b in FAR_IR]
    cols = build_cached("haze", atm, T0, hazes)
    print(f"  opacity ready after {(time.time() - t0) / 60:.0f} min", flush=True)
    i = 0
    for f in factors:
        for name, _ in FAR_IR:
            print(line(f"haze x{f:g}, {name}", evaluate(atm, T0, cols[i], 1.0, f)), flush=True)
            i += 1

    print("\nTEST 2: enrichment of C2H2 + C2H6 + HCN (haze as in the earlier runs)")
    for g in (10, 30, 100):
        vmr = dict(atm.vmr)
        for gas in ("C2H2", "C2H6", "HCN"):
            vmr[gas] = np.where(atm.p_mid < 30, atm.vmr[gas] * g, atm.vmr[gas])
        rich = br.Atmosphere(atm.p_edges_mbar, atm.z_edges_km, vmr)
        hz = [val.haze_absorption(rich, "flat", b) for _, b in FAR_IR[1:]]
        cols = build_cached(f"gas{g}", rich, T0, hz)
        print(f"  [{(time.time() - t0) / 60:.0f} min]", flush=True)
        for (name, _), col in zip(FAR_IR[1:], cols):
            print(line(f"gases x{g}, {name}", evaluate(rich, T0, col, g, 1.0)), flush=True)
    print(f"\nfinished in {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
