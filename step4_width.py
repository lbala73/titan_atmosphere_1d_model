"""
Step 4 width check (pre-registration change of 2026-12-25): scale the Lorentz widths of C4H2 and HC3N by x0.5 and x2,
rebuild ONLY the spectral bins where those two gases have lines, splice them into the cached 8-gas columns
(Ls66 "high" abundances, Feb 2012 column), and rerun the 90-day darkness integration for the five haze cases.

Control: a rebuild of one bin at scale 1.0 must reproduce the cached bin. Trigger rule: if the day-90 gap moves by
more than about 2 K for any verdict haze case, run ONE full width build (the direction that cools more).

    python -u step4_width.py
"""

import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import band_radiation as br
import cloud_onset as co
import convergence_repeat as cr
import darkness_preview as dp
import hindcast as hc
import provenance as prov
import step3_build as s3
import validate_band_radiation as val

HERE = Path(__file__).resolve().parent
OUT = HERE / "notes" / "step4_width.json"
OUT.parent.mkdir(exist_ok=True)
WORKERS, DAY, DT = 6, 86400.0, 0.25
READ = {"day 49": 49.0, "day 90": 90.0, "day 49 x1.5": 73.5, "day 90 x1.5": 135.0}
TAU_KEEP = 1e-2            # rebuild bins holding a C4H2/HC3N line with peak optical depth > 0.01; thinner lines do not depend on width (19 of 75 bins)


def say(msg):
    print(f"{time.strftime('%H:%M')}  {msg}", flush=True)


def line_bins(atm8, T0, edges):
    """Bins holding at least one C4H2/HC3N line whose peak optical depth (column sum, as in band_radiation) exceeds TAU_KEEP."""
    molecules = atm8.mass_per_area / br.MU_AIR * br.N_AVOGADRO * 1e-4
    p_atm = atm8.p_mid / 1013.25
    hit = np.zeros(len(edges) - 1, bool)
    for iso in br.ISOTOPOLOGUES:
        if iso.gas not in ("C4H2", "HC3N"):
            continue
        lines = br.load_lines(iso.hitran_id)
        S = np.stack([br.line_intensity(lines, iso.hitran_id, t) for t in T0])
        SN = S * (molecules * atm8.vmr[iso.gas] * iso.abundance_scale)[:, None]
        dop = lines["nu"][None, :] / 2.99792458e8 * np.sqrt(br.K_BOLTZ * T0[:, None] / (iso.molar_mass * 1e-3 / br.N_AVOGADRO))
        lor = lines["gamma"] * p_atm[:, None] * (br.T_HITRAN / T0[:, None]) ** lines["n"]
        peak = (SN / (np.sqrt(2 * np.pi) * dop + np.pi * lor)).sum(axis=0)
        idx = np.searchsorted(edges, lines["nu"][peak > TAU_KEEP], side="right") - 1
        hit[idx[(idx >= 0) & (idx < len(hit))]] = True
    return [int(b) for b in np.flatnonzero(hit)]


def rebuild(atm8, T0, tau_hazes_per_bin, bins, scale):
    jobs = [(atm8, T0, lo, hi, tau_hazes_per_bin[b], 0.5, 1e-6, 4, scale) for b, (lo, hi) in bins]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        return list(pool.map(br._bin_transmission, jobs))


def spliced(cols, bins, results):
    """Copies of the cached columns with the rebuilt bins swapped in."""
    out = []
    for c, col in enumerate(cols):
        M, mb, nu = col.M.copy(), col.m_bottom.copy(), col.nu
        for (b, (lo, hi)), res in zip(bins, results):
            centre = 0.5 * (lo + hi)
            i = np.flatnonzero(np.isclose(nu, centre))
            if res[c] is None:
                raise RuntimeError(f"bin {centre} became transparent")
            if len(i) != 1:
                raise RuntimeError(f"bin {centre} not in the cached column")
            M[i[0]], mb[i[0]] = br.net_flux_matrix(res[c])
        out.append(br.Column(col.atm, col.T_reference.copy(), col.T_bottom, nu, M, mb))
    return out


def main():
    atm4, T0 = cr.atmosphere(p_bot=100.0)
    atm8 = s3.with_new_gases(atm4, "Ls66")
    hazes = [a * val.haze_absorption(atm8, s, b) for s, b, a in s3.CASES]
    cols = prov.load_or_build_columns(s3.CACHE_8GAS, atm8, T0, hazes, "step3 8-gas")
    edges = np.arange(br.NU_MIN, br.NU_MAX + br.BIN_WIDTH, br.BIN_WIDTH)
    all_bins = list(zip(edges[:-1], edges[1:]))
    n_layers = len(T0)
    tau_h = [[(h if h.ndim == 1 else h[:, b]) * np.abs(np.diff(atm8.z_edges_km)) * 1e5 for h in hazes] for b in range(len(all_bins))]

    t0 = time.time()
    keep = line_bins(atm8, T0, edges)
    bins = [(b, all_bins[b]) for b in keep]
    say(f"{len(bins)} of {len(all_bins)} bins carry C4H2/HC3N lines (centres {[round(0.5*(lo+hi)) for _, (lo, hi) in bins]}); scan {(time.time()-t0)/60:.1f} min")

    # control: one bin at scale 1.0 reproduces the cache
    ctl = [bins[-1]]
    r = rebuild(atm8, T0, tau_h, ctl, None)
    chk = spliced(cols, ctl, r)
    rel = max(float(np.max(np.abs(a.heating_rate(T0) - b.heating_rate(T0))) / np.max(np.abs(b.heating_rate(T0)))) for a, b in zip(chk, cols))
    say(f"control (bin {0.5*sum(ctl[0][1]):.0f} cm-1, scale 1): max relative heating-rate difference {rel:.1e} -> {'PASS' if rel < 1e-6 else 'FAIL'}")
    if rel >= 1e-6:
        raise SystemExit("control failed")

    q_of = lambda p: float(np.exp(np.interp(np.log(p), np.log(atm8.p_mid), np.log(atm8.vmr["HCN"]))))
    res_all = {}
    for name, scale in (("x1 (cached)", None), ("x0.5", {"C4H2": 0.5, "HC3N": 0.5}), ("x2", {"C4H2": 2.0, "HC3N": 2.0})):
        t1 = time.time()
        use = cols if scale is None else spliced(cols, bins, rebuild(atm8, T0, tau_h, bins, scale))
        if scale is not None:
            say(f"width {name}: rebuilt {len(bins)} bins in {(time.time()-t1)/60:.1f} min")
        res_all[name] = {}
        for c, col in zip(dp.CASES, use):
            _, Tt = col.integrate(T0, 135.0 * DAY, DT * DAY)
            for rd, day in READ.items():
                T300, p300 = hc.at_300_km(atm8, Tt[int(round(day / DT))])
                q = q_of(p300)
                h, y = float(co.saturation_temperature(p300, q)), float(co.saturation_temperature(p300, q, "yu2023"))
                res_all[name][f"{dp.label(c)} {rd}"] = dict(T300=float(T300), gap_hudson=float(T300 - h), gap_yu=float(T300 - y))
        OUT.write_text(json.dumps(res_all, indent=1))

    print(f"\n{'haze case':32s}{'readout':>12s}" + "".join(f"{n:>16s}" for n in res_all) + "   (T300, K)", flush=True)
    base = res_all["x1 (cached)"]
    worst = 0.0
    for k in base:
        row = [res_all[n][k]["T300"] for n in res_all]
        worst = max(worst, max(abs(row[1] - row[0]), abs(row[2] - row[0])) if "day 90" in k and "x1.5" not in k and "no tail" not in k else 0.0)
        if "day 90" in k and "x1.5" not in k:
            print(f"{k:44s}" + "".join(f"{v:16.2f}" for v in row), flush=True)
    say(f"largest day-90 change in T300 over the verdict hazes: {worst:.2f} K -> "
        f"{'above the 2 K trigger: run one full width build' if worst > 2.0 else 'below the 2 K trigger'}")


if __name__ == "__main__":
    main()
