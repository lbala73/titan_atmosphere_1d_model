"""
Step 6: conditions checklist for a northern-winter cloud, built only from Steps 4-5 and the saturation curves.
No dates are claimed. Writes notes/step6_checklist.md.

  1. ice conditions: HCN and benzene saturation temperature at 300 km pressures, by mixing ratio (Hudson 2023 / Yu 2023 curves)
  2. what Steps 4-5 say it takes to get from the 81.5S start (169.5 K) to ice at 300 km in 90 days (radiation-only column)
  3. the sunlight difference between the matched season in the north and the south (orbit factor of solar_heating.py)
"""
import io, contextlib, json
from pathlib import Path
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import benzene_ice_check as bc
import cloud_onset as co
import solar_heating as sh

HERE = Path(__file__).resolve().parent
P = (0.03, 0.045)
out = ["# Step 6: conditions checklist (computed from Steps 4-5; no date claimed)\n"]

out.append("## 1. HCN ice: saturation temperature (K) at 300 km pressures (Hudson 2023 / Yu 2023)\n")
out.append("| HCN mixing ratio | 0.03 mbar | 0.045 mbar | where it comes from |\n|---|---|---|---|")
for q, note in ((1.8e-7, "Feb 2012, 78.5S (Vinatier 2015)"), (1e-6, ""), (6.7e-6, "Mar 2015, 81S (Mathe 2020), x36"),
                (2e-5, "Series A x100 start"), (6e-5, "Series A x300 start")):
    cells = [f"{co.saturation_temperature(p, q):.1f} / {co.saturation_temperature(p, q, 'yu2023'):.1f}" for p in P]
    out.append(f"| {q:.1e} | {cells[0]} | {cells[1]} | {note} |")

out.append("\n## 2. Benzene ice: saturation temperature (K), Yu 2023 / Hudson 2022\n")
out.append("| benzene mixing ratio | 0.03 mbar | 0.045 mbar | where it comes from |\n|---|---|---|---|")
for q, note in ((2e-10, "Mathe upper limit, Ls25 (Sep 2011) and Ls66 (Mar 2015)"), (1.6e-8, "Mathe Ls72 (Sep 2015)"),
                (1.8e-7, "Mathe Ls76a (Jan 2016)"), (1e-6, "assumed"), (2e-6, "Vinatier 2018, May 2013, 0.03 mbar")):
    cells = [f"{bc.tsat(p, q, 'yu2023'):.1f} / {bc.tsat(p, q, 'hudson2022'):.1f}" for p in P]
    out.append(f"| {q:.1e} | {cells[0]} | {cells[1]} | {note} |")

R = json.loads((HERE / "notes" / "step5_map.json").read_text())
hz = ["linear + nu^2 tail x0.3", "flat + nu^2 tail x0.3", "flat + nu^2 tail x0.1", "linear + nu^2 tail x1"]
res = json.loads((HERE / "notes" / "step5_results.json").read_text())
base = json.loads((HERE / "notes" / "step4_results.json").read_text())["base4"]
g = lambda d, k: min(d[k]["gap_hudson"], d[k]["gap_yu"])
out.append("\n## 3. What Steps 4-5 say it takes (radiation-only column, start 169.5 K at 300 km, 4 gases, smallest curve, range over the four allowed hazes)\n")
out.append("| composition | gap day 49 (K) | gap day 90 (K) | extra cooling needed, day 49 (K/day) | extra cooling needed, day 90 (K/day) |\n|---|---|---|---|---|")
def rng(vals):
    """Range of the extra cooling needed (K/day). None = the case did not close within the grid (top 1.6 K/day), so never drop it silently."""
    if any(v is None for v in vals):
        return "more than 1.6 in at least one case"
    return "none needed" if max(vals) <= 0.005 else f"{min(vals):.2f}-{max(vals):.2f}"
for name, key, src in (("Feb 2012 gases (observed)", "base4", base), ("HCN x36 alone (B36)", "B36", res["B36"]),
                       ("2015 HCN, C2H2, C2H6 only (C15)", "C15", res["C15"]), ("HCN x300 alone (B300)", "B300", res["B300"]),
                       ("all three gases x30 (A30)", "A30", res["A30"]), ("all three gases x100 (A100)", "A100", res["A100"])):
    gp = [(g(src, h + " day 49"), g(src, h + " day 90")) for h in hz]
    cn = [R[key][h][rd]["c_needed"] for h in hz for rd in ("day 49",)], [R[key][h][rd]["c_needed"] for h in hz for rd in ("day 90",)]
    out.append(f"| {name} | {min(x[0] for x in gp):.0f} to {max(x[0] for x in gp):.0f} | {min(x[1] for x in gp):.0f} to {max(x[1] for x in gp):.0f} | {rng(cn[0])} | {rng(cn[1])} |")
cc = res["C15cold30"]
out.append(f"| 2015 HCN, C2H2, C2H6 only, start 30 K colder (C15cold30) | {min(g(cc, h+' day 49') for h in hz):.1f} to {max(g(cc, h+' day 49') for h in hz):.1f} | "
           f"{min(g(cc, h+' day 90') for h in hz):.1f} to {max(g(cc, h+' day 90') for h in hz):.1f} | (not mapped) | (not mapped) |")
out.append("\nReference scale: Teanby et al. 2017 neglect temperature changes below 0.1 K/day in their budget. Closing the gap by gas enrichment alone needs C2H2 and C2H6 to grow by tens to hundreds of times (Series A), far above the observed x2.7 and x0.9 (Feb 2012 to Mar 2015 at 0.04 mbar).\n")

e, lp = sh.ECCENTRICITY, sh.LS_PERIHELION_DEG
f = lambda Ls: float(sh.orbit_factor(Ls))
Ls_s = 30.6
out.append("## 4. Sunlight difference from Saturn's orbit (solar_heating.orbit_factor, e = %.4f, perihelion Ls = %.0f)\n" % (e, lp))
out.append(f"South, 19 Feb 2012 (Ls {Ls_s}): relative flux {f(Ls_s):.4f}. Matched season in the north (Ls {Ls_s + 180}): {f(Ls_s + 180):.4f}. "
           f"Ratio north/south = {f(Ls_s + 180) / f(Ls_s):.4f}, i.e. +{100 * (f(Ls_s + 180) / f(Ls_s) - 1):.1f}% more sunlight at the same season (the north is closer to the Sun in its autumn).")
out.append("Not computed: the sunlit fraction at 300 km (geometry), which needs solar_heating with the polar column; the sunlight cases are outside Steps 4-5.\n")
(HERE / "notes" / "step6_checklist.md").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
