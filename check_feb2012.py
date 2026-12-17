"""
Was Titan's south polar stratosphere cold enough for HCN ice on 19 February 2012?

Uses the Cassini/CIRS retrievals of Vinatier et al. (2015, Icarus 250, 95), served
by VESPA. For each latitude, compares the retrieved temperature with the HCN ice
saturation temperature at every level where HCN was retrieved.

    python check_feb2012.py

"Best case" takes the bottom of the temperature error bar, the top of the HCN
error bar, and whichever vapor-pressure curve gives the higher saturation
temperature, i.e. all three choices pushed toward condensation.
"""

import urllib.request
from pathlib import Path

import numpy as np

import cloud_onset as co


DATA_DIR = Path(__file__).resolve().parent / "data" / "vinatier2015"
BASE_URL = "https://padc-web.obspm.fr/planeto/titan/profil/"
STEMS = ("65S_252E", "70S_253E", "75S_254E", "80S_256E")


def read(name: str):
    """Return (header text, rows with altitude) for one VESPA profile file."""
    path = DATA_DIR / name
    if not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(BASE_URL + name, timeout=60) as resp:
            path.write_bytes(resp.read())
    text = path.read_text(encoding="latin-1")
    rows = []
    for line in text.splitlines():
        try:
            values = [float(f) for f in line.split()]
        except ValueError:
            continue
        if len(values) >= 5:
            rows.append(values)
    return text, np.array(rows)


def load(stem: str) -> dict:
    header, hcn = read(f"{stem}_Ls31_2012_02_19_profq_HCN.txt")
    _, temp = read(f"{stem}_Ls31_2012_02_19_profT.txt")
    z, p, T, q, _, q_max = hcn.T
    order = np.argsort(temp[:, 1])
    lnp, t_row = np.log(temp[order, 1]), temp[order]
    # The deepest level can differ by <1% between the two files
    if p.min() < t_row[0, 1] * 0.99 or p.max() > t_row[-1, 1] * 1.01:
        raise ValueError(f"{stem}: HCN levels extend beyond the constrained temperature profile")
    err_low = np.interp(np.log(p), lnp, t_row[:, 2] - t_row[:, 3])
    lat = header.split("Latitude:")[1].split("S")[0].strip()
    return {"gas_lat": lat, "z": z, "p": p, "T": T, "T_min": T - err_low, "q": q, "q_max": q_max}


def main() -> None:
    print("Titan south polar stratosphere, 19 Feb 2012: how far above HCN ice saturation [K]\n")
    print(f"{'profile':8} {'HCN lat':>7}  {'T at 300 km':>11}  {'needed':>6}  "
          f"{'closest level':>22}  {'too warm by':>11}  {'best case':>9}")
    for stem in STEMS:
        d = load(stem)
        t_sat = co.saturation_temperature(d["p"], d["q"])
        margin = d["T"] - t_sat
        t_sat_best = np.max([co.saturation_temperature(d["p"], d["q_max"], c) for c in co.CURVES], axis=0)
        best = d["T_min"] - t_sat_best
        o = np.argsort(d["z"])
        if d["z"].min() <= 300 <= d["z"].max():
            T300 = f"{np.interp(300, d['z'][o], d['T'][o]):.0f} K"
            need = f"{np.interp(300, d['z'][o], t_sat[o]):.0f} K"
        else:
            T300 = need = "-"
        i = np.argmin(margin)
        where = f"{d['p'][i]:.2g} mbar ({d['z'][i]:.0f} km)"
        print(f"{stem[:3]:8} {d['gas_lat']:>6}S  {T300:>11}  {need:>6}  {where:>22}  "
              f"{margin[i]:+9.0f} K  {best.min():+7.0f} K")


if __name__ == "__main__":
    main()
