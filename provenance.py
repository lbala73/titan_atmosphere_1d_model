"""
Input-consistency and cache checks (added 2026-12-25 after the scoped code audit)
================================================================================
Two failure modes found in this project:
  * Step 1b first run paired a temperature profile at 78S (149.5 K at 0.1 mbar) with a haze retrieval at 81.3S whose own temperature
    column says 116.0 K. Nothing in the code noticed. -> check_temperature_agreement, check_epoch_pairing.
  * Opacity caches were reloaded by file name only, so a changed temperature, grid, gas profile or haze would silently reuse stale
    opacity. -> check_columns (compares the stored atmosphere and reference temperature) and load_or_build_columns (also stores a
    fingerprint of the haze arrays in a sidecar file; a cache built before this module has no fingerprint and only gets a warning).
"""
import hashlib
import json
import pickle
import warnings
from pathlib import Path

import numpy as np

import band_radiation as br


def _same(a, b, rtol):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.allclose(a, b, rtol=rtol, atol=0.0, equal_nan=True)


def check_columns(cols, atm, T, label="", rtol=1e-7):
    """Raise ValueError if the cached columns were not built for this atmosphere and reference temperature."""
    cols = list(cols) if isinstance(cols, (list, tuple)) else [cols]
    bad = []
    for i, c in enumerate(cols):
        if not _same(c.atm.p_edges_mbar, atm.p_edges_mbar, rtol):
            bad.append(f"column {i}: pressure grid")
        if not _same(c.atm.z_edges_km, atm.z_edges_km, rtol):
            bad.append(f"column {i}: altitude grid")
        if set(c.atm.vmr) != set(atm.vmr):
            bad.append(f"column {i}: gases {sorted(c.atm.vmr)} != {sorted(atm.vmr)}")
        else:
            bad += [f"column {i}: {g} profile" for g in atm.vmr if not _same(c.atm.vmr[g], atm.vmr[g], rtol)]
        if not _same(c.T_reference, T, rtol):
            bad.append(f"column {i}: reference temperature (max difference "
                       f"{np.max(np.abs(np.asarray(c.T_reference) - np.asarray(T))):.2f} K)")
    if bad:
        raise ValueError(f"stale opacity cache{' (' + label + ')' if label else ''}: " + "; ".join(bad[:6]))


def haze_fingerprint(hazes):
    h = hashlib.sha256()
    for x in hazes:
        h.update(b"none" if x is None else np.ascontiguousarray(x, float).tobytes())
    return h.hexdigest()[:16]


def load_or_build_columns(path, atm, T, hazes, label="", **build_kwargs):
    """Load cached columns after checking them against the current inputs, or build and cache them with a haze fingerprint."""
    path = Path(path)
    side = path.with_suffix(".fp.json")
    fp = haze_fingerprint(hazes)
    if path.exists():
        cols = pickle.loads(path.read_bytes())
        check_columns(cols, atm, T, label or path.name)
        if len(cols) != len(hazes):
            raise ValueError(f"stale opacity cache ({label or path.name}): {len(cols)} haze cases stored, {len(hazes)} requested")
        if side.exists():
            if json.loads(side.read_text()).get("haze") != fp:
                raise ValueError(f"stale opacity cache ({label or path.name}): haze arrays changed")
        else:
            warnings.warn(f"{path.name}: built before fingerprints existed; atmosphere and temperature match, haze NOT verified", stacklevel=2)
        return cols
    cols = br.build_columns(atm, T, hazes, **build_kwargs)
    path.write_bytes(pickle.dumps(cols))
    side.write_text(json.dumps({"haze": fp, "label": label}))
    return cols


def check_temperature_agreement(label, p_layers, T_used, p_ref, T_ref, levels=(0.03, 0.1, 1.0), tol_K=10.0):
    """Raise if the temperature used differs from the reference retrieval (for example the haze file's own column) by more than tol_K."""
    diffs = {lev: float(np.interp(np.log(lev), np.log(p_layers), T_used) - np.interp(np.log(lev), np.log(p_ref), T_ref)) for lev in levels}
    if max(abs(d) for d in diffs.values()) > tol_K:
        raise ValueError(f"{label}: temperature used differs from the reference retrieval by more than {tol_K} K: "
                         + ", ".join(f"{lev} mbar {d:+.1f} K" for lev, d in diffs.items()))
    return diffs


def check_epoch_pairing(label, sources, max_lat_deg=3.5, max_days=7.0):
    """sources: {name: (latitude_deg, datetime or None)}. Raise if the sources are further apart than the limits."""
    lats = [abs(v[0]) for v in sources.values()]
    if max(lats) - min(lats) > max_lat_deg:
        raise ValueError(f"{label}: latitudes differ by {max(lats) - min(lats):.1f} deg: " + ", ".join(f"{k} {abs(v[0]):.1f}" for k, v in sources.items()))
    dates = [v[1] for v in sources.values() if v[1] is not None]
    if len(dates) > 1 and (max(dates) - min(dates)).total_seconds() / 86400.0 > max_days:
        raise ValueError(f"{label}: dates differ by more than {max_days} days")
