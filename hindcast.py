"""
Southern hindcast, first version: 19 February to 19 May 2012
============================================================
Starts from the Cassini/CIRS profile at 80S on 19 Feb 2012 (Vinatier et al. 2015),
when no cloud had formed, and integrates 90 days to about when ISS first saw the
HCN ice cloud. Three scenarios:

  A  no sunlight, no other heating               (limiting case)
  B  seasonal sunlight, no other heating         (no subsidence)
  C  seasonal sunlight, plus a constant heating that puts the February state in
     balance                                     (isolates the effect of fading sunlight)

B and C are run over the haze-opacity, latitude and heating-extrapolation brackets of
solar_heating.py, and everything over three far-IR haze assumptions.

Exploratory settings: four gases at their February abundances, frozen opacity,
bottom boundary at 10 mbar, low-latitude haze profile.

    python -u hindcast.py
"""

import time
from pathlib import Path

import numpy as np

import band_radiation as br
import check_feb2012 as obs
import cloud_onset as co
import solar_heating as sh
import validate_band_radiation as val


DAY = 86400.0
STEM = "80S_256E_Ls31_2012_02_19"
LAT, LS_START, N_DAYS, DT_DAYS = -81.5, 30.6, 90, 0.25
HAZES = [("no far-IR haze", None), ("some far-IR haze", 2.0), ("more far-IR haze", 1.0)]


def february_atmosphere():
    _, temp = obs.read(f"{STEM}_profT.txt")
    text = (obs.DATA_DIR / f"{STEM}_profT.txt").read_text(encoding="latin-1")
    deep = np.array([[float(x) for x in line.split()] for line in text.splitlines()
                     if len(line.split()) == 2 and all(s[0].isdigit() for s in line.split())])
    p_data = np.concatenate([temp[:, 1], deep[:, 0]])
    T_data = np.concatenate([temp[:, 2], deep[:, 1]])
    order = np.argsort(p_data)

    p_edges = np.geomspace(1e-3, 10.0, 41)
    pm = np.sqrt(p_edges[:-1] * p_edges[1:])
    T0 = np.interp(np.log(pm), np.log(p_data[order]), T_data[order])
    i = np.argmin(np.abs(temp[:, 1] - 1.0))
    z_edges = br.hydrostatic_altitude(p_edges, T0, anchor_p_mbar=temp[i, 1], anchor_z_km=temp[i, 0])

    vmr = {"CH4": np.full(len(pm), 1.48e-2)}
    for gas in ("C2H2", "C2H6", "HCN"):
        _, rows = obs.read(f"{STEM}_profq_{gas}.txt")
        vmr[gas] = br.profile_on_layers(pm, rows[:, 1], rows[:, 3])
    return br.Atmosphere(p_edges, z_edges, vmr), T0


def at_300_km(atm, T):
    """(temperature, pressure) at geometric 300 km for layer temperatures T."""
    p_edges = atm.p_edges_mbar
    z = br.hydrostatic_altitude(p_edges, T, anchor_p_mbar=p_edges[-1], anchor_z_km=atm.z_edges_km[-1])
    p300 = np.exp(np.interp(300.0, z[::-1], np.log(p_edges[::-1])))
    return np.interp(np.log(p300), np.log(atm.p_mid), T), p300


def opacity_columns(atm, T0):
    """Exchange matrices for the three haze cases, cached by input in data/."""
    import hashlib, pickle
    key = hashlib.sha256(b"".join(np.asarray(a, float).tobytes() for a in
                                  [T0, atm.p_edges_mbar, *[atm.vmr[g] for g in sorted(atm.vmr)]])).hexdigest()[:12]
    cache = Path(__file__).resolve().parent / "data" / f"hindcast_columns_{key}.pkl"
    if cache.exists():
        print(f"using cached opacity {cache.name}", flush=True)
        return pickle.loads(cache.read_bytes())
    cols = br.build_columns(atm, T0, [val.haze_absorption(atm, "flat", b) for _, b in HAZES], workers=4)
    cache.write_bytes(pickle.dumps(cols))
    return cols


def main() -> None:
    t_start = time.time()
    atm, T0 = february_atmosphere()
    cols = opacity_columns(atm, T0)
    print(f"opacity ready after {(time.time() - t_start) / 60:.0f} min", flush=True)

    days = np.arange(0, N_DAYS + DT_DAYS, DT_DAYS)
    p = atm.p_mid
    q_hcn = atm.vmr["HCN"]

    # Sunlight variants. "base" is 81.5S with flat extrapolation above 0.1 mbar; "wide" adds
    # 85.5S (closer to the cloud's centre, faster fading) and the steeper extrapolation.
    suns = {}
    for lat in (-81.5, -85.5):
        for extrap in (False, True):
            for tau in sh.TAU_200_BRACKET:
                for which in ("low", "high"):
                    suns[(lat, extrap, tau, which)] = sh.heating_history(
                        days, p, atm.z_mid, lat, LS_START, tau, which, extrap)
    base = [k for k in suns if k[0] == -81.5 and not k[1]]

    def run(col, heating):
        extra = None
        if heating is not None:
            extra = lambda t: heating[min(int(round(t / DAY / DT_DAYS)), len(days) - 1)]
        _, Tt = col.integrate(T0, N_DAYS * DAY, DT_DAYS * DAY, extra)
        T300, p300 = at_300_km(atm, Tt[-1])
        q300 = np.exp(np.interp(np.log(p300), np.log(p), np.log(q_hcn)))
        return T300, T300 - float(co.saturation_temperature(p300, q300))

    def span(results):
        T, gap = np.array(results).T
        if len(T) == 1:
            return f"{T[0]:4.0f} K            short {gap[0]:3.0f} K"
        return f"{T.min():4.0f} - {T.max():3.0f} K     short {gap.min():3.0f} - {gap.max():3.0f} K"

    print("\nT at geometric 300 km after 90 days (start 169.5 K); distance from HCN saturation, February HCN")
    for (label, _), col in zip(HAZES, cols):
        cooling0 = col.heating_rate(T0)
        C = {k: run(col, s - s[0] - cooling0) for k, s in suns.items()}
        print(f"\n{label}")
        print(f"  A  no sunlight                         {span([run(col, None)])}")
        print(f"  B  fading sunlight, base variants      {span([run(col, suns[k]) for k in base])}")
        print(f"  C  fading sunlight + Feb balance")
        print(f"       base variants                     {span([C[k] for k in base])}")
        print(f"       all variants (85.5S, steep, tau<=0.5)  {span(list(C.values()))}")
        if label == HAZES[-1][0]:
            print("       by haze opacity tau_200 (all other variants):")
            for tau in sh.TAU_200_BRACKET:
                print(f"         tau_200 = {tau:<4}                     "
                      f"{span([v for k, v in C.items() if k[2] == tau])}")
        print(flush=True)
    print(f"finished in {(time.time() - t_start) / 60:.0f} min")


if __name__ == "__main__":
    main()
