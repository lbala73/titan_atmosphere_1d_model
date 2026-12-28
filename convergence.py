"""
Step 2: numerical convergence of the 90-day darkness hindcast
=============================================================
Pass marks fixed in notes/research_plan.md before this run. Test case: 19 Feb 2012 profile at 81.5S,
no sunlight, far-IR haze rolling off as nu^2 (the plan's primary haze), four gases, 90 days.
Quantity: temperature at geometric 300 km after 90 days, change from the baseline.

  baseline   40 layers, 1e-3 to 10 mbar, dt 0.25 d, 20 cm^-1 bins, 4 angles, frozen opacity
  limits     layers 80: 2 K | bottom 100 mbar: 2 K | top 1e-4 mbar: 2 K | dt/2: 0.5 K
             rebuilt opacity: 2 K | bin width 10 cm^-1: 2 K | angles 8: 1 K

Layer density is kept at 10 per decade of pressure when the pressure range changes, so those
two tests change the range and not the resolution. Above the data (top 1e-4 mbar) the
temperature is held at its 1e-3 mbar value; below the 1.5 bar data limit nothing is needed.
Each result is saved as it finishes, so the run can be restarted.

    python -u convergence.py            (hours; about 4 to 6)
"""

import json
import time
from pathlib import Path

import numpy as np

import band_radiation as br
import check_feb2012 as obs
import hindcast as hc
import validate_band_radiation as val

DAY = 86400.0
N_DAYS = 90
RESULTS = Path(__file__).resolve().parent / "notes" / "step2_results.json"
RESULTS.parent.mkdir(exist_ok=True)
LIMITS = {"layers 80": 2.0, "bottom 100 mbar": 2.0, "top 1e-4 mbar": 2.0, "dt halved": 0.5,
          "rebuilt opacity": 2.0, "bins 10 cm-1": 2.0, "angles 8": 1.0}
B = 2.0                                      # far-IR haze roll-off, the plan's primary case


def feb_atmosphere(p_top=1e-3, p_bot=10.0, n_layers=None):
    """The February 2012 column on a chosen pressure range (same data and anchor as hindcast.py)."""
    stem = hc.STEM
    _, temp = obs.read(f"{stem}_profT.txt")
    text = (obs.DATA_DIR / f"{stem}_profT.txt").read_text(encoding="latin-1")
    deep = np.array([[float(x) for x in line.split()] for line in text.splitlines()
                     if len(line.split()) == 2 and all(s[0].isdigit() for s in line.split())])
    p_data = np.concatenate([temp[:, 1], deep[:, 0]])
    T_data = np.concatenate([temp[:, 2], deep[:, 1]])
    order = np.argsort(p_data)
    if n_layers is None:
        n_layers = int(round(10 * np.log10(p_bot / p_top)))
    p_edges = np.geomspace(p_top, p_bot, n_layers + 1)
    pm = np.sqrt(p_edges[:-1] * p_edges[1:])
    T0 = np.interp(np.log(pm), np.log(p_data[order]), T_data[order])
    i = np.argmin(np.abs(temp[:, 1] - 1.0))
    z_edges = br.hydrostatic_altitude(p_edges, T0, anchor_p_mbar=temp[i, 1], anchor_z_km=temp[i, 0])
    vmr = {"CH4": np.full(len(pm), 1.48e-2)}
    for gas in ("C2H2", "C2H6", "HCN"):
        _, rows = obs.read(f"{stem}_profq_{gas}.txt")
        vmr[gas] = br.profile_on_layers(pm, rows[:, 1], rows[:, 3])
    return br.Atmosphere(p_edges, z_edges, vmr), T0


def outcome(atm, T_final):
    T300, p300 = hc.at_300_km(atm, T_final)
    return {"T300": float(T300), "p300": float(p300)}


def build(atm, T0, T_bottom=None, workers=4, n_angles=4):
    return br.build_columns(atm, T0, [val.haze_absorption(atm, "flat", B)], T_bottom=T_bottom,
                            workers=workers, n_angles=n_angles)[0]


def run_frozen(atm, T0, col, dt_days):
    _, Tt = col.integrate(T0, N_DAYS * DAY, dt_days * DAY)
    return outcome(atm, Tt[-1])


def say(msg):
    print(f"{time.strftime('%H:%M')}  {msg}", flush=True)


def main() -> None:
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}

    def save(name, res):
        results[name] = res
        RESULTS.write_text(json.dumps(results, indent=1))
        say(f"{name}: T300 = {res['T300']:.2f} K (p300 {res['p300']:.4f} mbar)")

    def todo(name):
        return name not in results

    atm, T0 = feb_atmosphere()
    if todo("baseline"):
        col0 = hc.opacity_columns(atm, T0)[1]        # cached; index 1 is the nu^2 haze
        save("baseline", run_frozen(atm, T0, col0, 0.25))
    else:
        col0 = None
    if todo("dt halved"):
        col0 = col0 or hc.opacity_columns(atm, T0)[1]
        save("dt halved", run_frozen(atm, T0, col0, 0.125))

    if todo("angles 8"):
        say("angles 8: opacity")
        save("angles 8", run_frozen(atm, T0, build(atm, T0, n_angles=8), 0.25))

    if todo("bins 10 cm-1"):
        say("bins 10: opacity")
        br.BIN_WIDTH = 10.0
        try:
            save("bins 10 cm-1", run_frozen(atm, T0, build(atm, T0), 0.25))
        finally:
            br.BIN_WIDTH = 20.0

    for name, kw in (("layers 80", dict(n_layers=80)),
                     ("bottom 100 mbar", dict(p_bot=100.0)),
                     ("top 1e-4 mbar", dict(p_top=1e-4)),
                     ("bottom 300 mbar", dict(p_bot=300.0))):
        if todo(name):
            say(f"{name}: opacity")
            a, T = feb_atmosphere(**kw)
            save(name, run_frozen(a, T, build(a, T), 0.25))

    if todo("rebuilt opacity"):
        say("rebuilt opacity: starts (rebuild when any layer drifts 10 K)")
        count = [0]

        def builder(a, T, **kw):
            count[0] += 1
            say(f"  opacity build {count[0]}")
            return build(a, T, T_bottom=kw.get("T_bottom"))

        _, live, rb = br.integrate_with_rebuild(atm, T0, N_DAYS * DAY, 0.25 * DAY, max_drift_K=10.0,
                                                builder=builder)
        res = outcome(atm, live[-1])
        res["rebuilds_days"] = [round(x / DAY, 1) for x in rb]
        save("rebuilt opacity", res)

    base = results["baseline"]["T300"]
    print("\nSTEP 2 convergence: change in T(300 km) after 90 days from baseline")
    ok = True
    for name, lim in LIMITS.items():
        if name not in results:
            print(f"  {name:18s} not run")
            ok = False
            continue
        d = results[name]["T300"] - base
        good = abs(d) <= lim
        ok &= good
        print(f"  {name:18s} {d:+6.2f} K   limit {lim} K   {'pass' if good else 'FAIL'}")
    # Follow-up after the 100 mbar failure: is 100 mbar itself converged? (limit 2 K, plan rule)
    if "bottom 300 mbar" in results and "bottom 100 mbar" in results:
        d = results["bottom 300 mbar"]["T300"] - results["bottom 100 mbar"]["T300"]
        print(f"  follow-up: bottom 100 -> 300 mbar {d:+6.2f} K   limit 2.0 K   {'pass' if abs(d) <= 2.0 else 'FAIL'}")
    print("STEP 2:", "PASS" if ok else "FAIL (adopt the finer setting for that item and repeat)")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"finished in {(time.time() - t0) / 60:.0f} min")
