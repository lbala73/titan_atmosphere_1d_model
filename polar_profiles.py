"""
Titan south polar temperature and trace-gas profiles from Cassini/CIRS
======================================================================
Loads the limb retrievals of Mathe et al. (2020, Icarus 344, 113547,
doi:10.1016/j.icarus.2019.113547) for nine high-southern-latitude epochs,
from just after the August 2009 equinox (Ls = 1) into deep winter (Ls = 76),
and regrids them onto a common pressure grid as labeled xarray.Datasets.

The southern autumn is used as the seasonal analog for Titan's northern autumn
following the 2025 equinox. The Ls = 1 epoch is the t = 0 initial condition for
polar-night cooling runs; the later epochs are hindcast benchmarks.

The data are served by VESPA (Paris Astronomical Data Centre) and are not
redistributed with this repository. Fetch them once with

    python polar_profiles.py --fetch

Files are cached in data/mathe2020/ and verified against the SHA-256 checksums
in polar_profiles_manifest.json. Publications using them should cite Mathe et
al. (2020) and the VESPA "titan_profiles" service.

Conventions
-----------
* Pressure is in mbar (as in the source files), increasing downward.
* `flag` follows the source files where defined:
      1 = retrieved value with 1-sigma bounds
      2 = 2-sigma upper limit (NOT a detection)
      0 = retrieval a priori (NO information from the data)
      3 = between a retrieved level and an upper limit (values are NaN, since
          a 1-sigma bound and a 2-sigma limit cannot be interpolated together)
     -1 = outside the altitude coverage of the file (values are NaN)
  An interpolated level is flagged 1 or 2 only if both bracketing native levels
  are, and 0 if either is a priori.
* Temperature (CIRS FP4) and abundances (FP3) come from the same flyby, but
  their footprints can differ by a few degrees of latitude; both latitudes are
  kept in the Dataset attributes. Altitudes differ too (by up to ~8 km), and
  their coverage differs: `z` is from the temperature file and `z_q` is from
  each abundance file.
* Observed latitude changes between epochs (68S to 86S), so differences between
  epochs mix seasonal and latitudinal variation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import xarray as xr


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "mathe2020"
MANIFEST_PATH = ROOT / "polar_profiles_manifest.json"
TAP_URL = "http://voparis-tap-planeto.obspm.fr/tap/sync"

SPECIES = ("HCN", "C2H2", "C2H6", "C6H6", "C2H4", "C3H4", "C3H8", "C4H2", "HC3N", "CO2")

FLAG_OUTSIDE, FLAG_APRIORI, FLAG_MEASURED, FLAG_UPPER_LIMIT, FLAG_MIXED = -1, 0, 1, 2, 3

# Northern spring / southern autumn equinox
EQUINOX_2009 = datetime(2009, 8, 11)


@dataclass(frozen=True)
class Epoch:
    key: str
    temperature_stem: str   # file-name stem of the FP4 temperature profile
    abundance_stem: str     # file-name stem of the FP3 abundance profiles


EPOCHS: dict[str, Epoch] = {e.key: e for e in (
    Epoch("Ls01",  "Ls_001_Lat_68S_Lon_081W", "Ls_001_Lat_70S_Lon_084W"),
    Epoch("Ls02",  "Ls_002_Lat_72S_Lon_222W", "Ls_002_Lat_72S_Lon_241W"),
    Epoch("Ls05",  "Ls_005_Lat_74S_Lon_068W", "Ls_005_Lat_76S_Lon_061W"),
    Epoch("Ls11",  "Ls_011_Lat_81S_Lon_013W", "Ls_011_Lat_80S_Lon_356W"),
    Epoch("Ls25",  "Ls_025_Lat_86S_Lon_209W", "Ls_025_Lat_84S_Lon_219W"),
    Epoch("Ls66",  "Ls_066_Lat_78S_Lon_135W", "Ls_066_Lat_81S_Lon_137W"),
    Epoch("Ls72",  "Ls_072_Lat_86S_Lon_067W", "Ls_072_Lat_84S_Lon_053W"),
    Epoch("Ls76a", "Ls_076_Lat_86S_Lon_142W", "Ls_076_Lat_84S_Lon_135W"),
    Epoch("Ls76b", "Ls_076_Lat_80S_Lon_210W", "Ls_076_Lat_80S_Lon_196W"),
)}

INITIAL_EPOCH = "Ls01"


def default_pressure_grid(n_levels: int = 161) -> np.ndarray:
    """Log-spaced grid [mbar], 1e-5 to 10 mbar (20 levels per decade by default)."""
    return np.geomspace(1e-5, 10.0, n_levels)


def _expected_files() -> list[str]:
    names = []
    for e in EPOCHS.values():
        names.append(f"{e.temperature_stem}_profT_MATHE2020.txt")
        names += [f"{e.abundance_stem}_profq_{s}_MATHE2020.txt" for s in SPECIES]
    return sorted(names)


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def fetch_data() -> None:
    """Download any missing profile files from VESPA and verify checksums."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text()) if MANIFEST_PATH.exists() else {}
    expected = _expected_files()

    urls = {name: entry["url"] for name, entry in manifest.items()}
    if set(urls) != set(expected):
        query = urllib.parse.urlencode({
            "REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv",
            "QUERY": "SELECT access_url FROM titan_profiles.epn_core "
                     "WHERE access_format = 'text/plain'",
        })
        with urllib.request.urlopen(f"{TAP_URL}?{query}", timeout=120) as resp:
            rows = csv.DictReader(io.StringIO(resp.read().decode("utf-8")))
            catalog = {r["access_url"].rsplit("/", 1)[-1]: r["access_url"] for r in rows}
        missing = [n for n in expected if n not in catalog]
        if missing:
            raise RuntimeError(f"Files no longer listed by VESPA: {missing}")
        urls = {n: catalog[n] for n in expected}

    new_manifest = {}
    for i, name in enumerate(expected, 1):
        path = DATA_DIR / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urllib.request.urlopen(urls[name], timeout=60) as resp:
                data = resp.read()
        digest = hashlib.sha256(data).hexdigest()
        pinned = manifest.get(name, {}).get("sha256")
        if pinned and pinned != digest:
            raise RuntimeError(
                f"{name}: checksum {digest} does not match the manifest ({pinned}). "
                "The upstream file may have been revised; inspect it before using it."
            )
        path.write_bytes(data)
        new_manifest[name] = {"url": urls[name], "sha256": digest}
        print(f"\r{i}/{len(expected)} files", end="", flush=True)
    print(f"\nData ready in {DATA_DIR}")

    if not manifest:
        MANIFEST_PATH.write_text(json.dumps(new_manifest, indent=1) + "\n")
        print(f"Wrote {MANIFEST_PATH.name}")


# ---------------------------------------------------------------------------
# Parse and regrid
# ---------------------------------------------------------------------------
def read_profile_file(path: Path) -> dict:
    """
    Parse one VESPA profile file. Returns header fields plus arrays
    z_km, p_mbar, value, lo, hi, flag, sorted by increasing pressure.
    """
    header: dict[str, str] = {}
    rows: list[list[float]] = []
    for line in Path(path).read_text(encoding="latin-1").splitlines():
        if "::" in line:
            k, v = line.split("::", 1)
            header[k.strip()] = v.strip()
        else:
            fields = line.split()
            if len(fields) == 6:
                try:
                    rows.append([float(f) for f in fields])
                except ValueError:
                    pass  # column-title line
    if not rows:
        raise ValueError(f"No data rows found in {path}")

    a = np.array(rows)
    a = a[np.argsort(a[:, 1])]
    if np.any(np.diff(a[:, 1]) <= 0):
        raise ValueError(f"Duplicate pressure levels in {path}")

    lat = re.match(r"(\d+)\s*([NS])", header["Latitude"])
    date = re.match(r"(\d{4}-\d{2}-\d{2})", header["Observation date (UT)"])
    if not lat or not date:
        raise ValueError(f"Could not parse latitude or date in {path}")

    return {
        "latitude_deg": float(lat[1]) * (-1 if lat[2] == "S" else 1),
        "date": date[1],
        "Ls_deg": float(header["Solar longitude"]),
        "z_km": a[:, 0], "p_mbar": a[:, 1],
        "value": a[:, 2], "lo": a[:, 3], "hi": a[:, 4],
        "flag": a[:, 5].astype(int),
    }


def regrid(prof: dict, p_grid: np.ndarray, log_values: bool) -> dict[str, np.ndarray]:
    """
    Interpolate a parsed profile onto p_grid [mbar], linearly in ln(p).
    Mixing ratios (log_values=True) are interpolated in ln(q) on every interval
    whose two endpoints are positive, and linearly on intervals touching zero.
    Levels outside the native pressure range are NaN with flag -1; levels
    between a retrieved value and an upper limit are NaN with flag 3.
    """
    x, xg = np.log(prof["p_mbar"]), np.log(p_grid)
    inside = (xg >= x[0]) & (xg <= x[-1])

    i_hi = np.clip(np.searchsorted(x, xg, side="left"), 0, len(x) - 1)
    exact = np.isclose(x[i_hi], xg, rtol=0, atol=1e-12)
    i_lo = np.where(exact, i_hi, np.clip(i_hi - 1, 0, len(x) - 1))
    f_lo, f_hi = prof["flag"][i_lo], prof["flag"][i_hi]
    flag = np.where(
        (f_lo == FLAG_APRIORI) | (f_hi == FLAG_APRIORI), FLAG_APRIORI,
        np.where(f_lo == f_hi, f_lo, FLAG_MIXED),
    )
    flag = np.where(inside, flag, FLAG_OUTSIDE).astype(np.int8)
    usable = inside & (flag != FLAG_MIXED)

    out = {"flag": flag}
    for name in ("value", "lo", "hi"):
        y = prof[name]
        yg = np.interp(xg, x, y)
        if log_values:
            log_ok = (y[i_lo] > 0) & (y[i_hi] > 0)
            log_y = np.log(np.where(y > 0, y, 1.0))
            yg = np.where(log_ok, np.exp(np.interp(xg, x, log_y)), yg)
        out[name] = np.where(usable, yg, np.nan)
    return out


def load_epoch(
    key: str,
    p_grid_mbar: np.ndarray | None = None,
    data_dir: Path = DATA_DIR,
) -> xr.Dataset:
    """
    Return temperature and all trace-gas profiles for one epoch on a common grid.

    Variables: T, T_lo, T_hi, T_flag, z (altitude of the temperature retrieval),
    and q, q_lo, q_hi, q_flag, z_q with dimensions (species, pressure).
    """
    epoch = EPOCHS[key]
    p = default_pressure_grid() if p_grid_mbar is None else np.asarray(p_grid_mbar, float)
    t_path = Path(data_dir) / f"{epoch.temperature_stem}_profT_MATHE2020.txt"
    if not t_path.exists():
        raise FileNotFoundError(
            f"{t_path} not found. Run `python polar_profiles.py --fetch` first."
        )

    tp = read_profile_file(t_path)
    T = regrid(tp, p, log_values=False)
    x = np.log(tp["p_mbar"])
    z = np.interp(np.log(p), x, tp["z_km"], left=np.nan, right=np.nan)

    q_parts, q_lats, q_alts = [], [], []
    for s in SPECIES:
        qp = read_profile_file(Path(data_dir) / f"{epoch.abundance_stem}_profq_{s}_MATHE2020.txt")
        if qp["date"] != tp["date"]:
            raise ValueError(f"{key}/{s}: abundance date {qp['date']} != temperature date {tp['date']}")
        q_parts.append(regrid(qp, p, log_values=True))
        q_lats.append(qp["latitude_deg"])
        q_alts.append(np.interp(np.log(p), np.log(qp["p_mbar"]), qp["z_km"],
                                left=np.nan, right=np.nan))

    def stack(name: str) -> np.ndarray:
        return np.stack([part[name] for part in q_parts])

    P, SP = "pressure", ("species", "pressure")
    days = (datetime.fromisoformat(tp["date"]) - EQUINOX_2009).days
    return xr.Dataset(
        {
            "T": (P, T["value"], {"units": "K"}),
            "T_lo": (P, T["lo"], {"units": "K"}),
            "T_hi": (P, T["hi"], {"units": "K"}),
            "T_flag": (P, T["flag"]),
            "z": (P, z, {"units": "km"}),
            "q": (SP, stack("value"), {"units": "mol mol-1"}),
            "q_lo": (SP, stack("lo"), {"units": "mol mol-1"}),
            "q_hi": (SP, stack("hi"), {"units": "mol mol-1"}),
            "q_flag": (SP, stack("flag")),
            "z_q": (SP, np.stack(q_alts), {"units": "km"}),
        },
        coords={
            "pressure": (P, p, {"units": "mbar"}),
            "species": ("species", list(SPECIES)),
        },
        attrs={
            "epoch": key,
            "date": tp["date"],
            "Ls_deg": tp["Ls_deg"],
            "days_since_equinox": days,
            "latitude_T_deg": tp["latitude_deg"],
            "latitude_q_deg": float(np.median(q_lats)),
            "source": "Mathe et al. (2020), doi:10.1016/j.icarus.2019.113547, via VESPA titan_profiles",
        },
    )


def initial_condition(p_grid_mbar: np.ndarray | None = None) -> xr.Dataset:
    """The t = 0 state for polar-night runs: 25 August 2009, Ls = 1, ~70S."""
    return load_epoch(INITIAL_EPOCH, p_grid_mbar)


def measured(ds: xr.Dataset, species: str | None = None) -> xr.DataArray:
    """T (species=None) or one species' mixing ratio, NaN wherever not a real retrieval."""
    if species is None:
        return ds["T"].where(ds["T_flag"] == FLAG_MEASURED)
    sub = ds.sel(species=species)
    return sub["q"].where(sub["q_flag"] == FLAG_MEASURED)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--fetch", action="store_true", help="download and verify the VESPA files")
    args = ap.parse_args()
    if args.fetch:
        fetch_data()

    def span(flag: xr.DataArray) -> str:
        ok = flag["pressure"].values[flag.values == FLAG_MEASURED]
        return f"{ok.min():.0e} - {ok.max():.0e}" if ok.size else "none"

    print(f"{'epoch':6} {'date':10} {'Ls':>3} {'lat':>4}  {'T [mbar]':15} "
          f"{'HCN [mbar]':15} {'C2H2 [mbar]':15} {'C6H6 [mbar]':15}")
    for key in EPOCHS:
        ds = load_epoch(key)
        cols = [span(ds["T_flag"])] + [span(ds["q_flag"].sel(species=s)) for s in ("HCN", "C2H2", "C6H6")]
        print(f"{key:6} {ds.attrs['date']:10} {ds.attrs['Ls_deg']:3.0f} "
              f"{-ds.attrs['latitude_T_deg']:3.0f}S  " + " ".join(f"{c:15}" for c in cols))


if __name__ == "__main__":
    main()
