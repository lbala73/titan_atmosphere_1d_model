"""
Step 4b: how fast did the polar gases actually grow near 80S, from observed profiles?
Mixing ratios at 300 km (0.03-0.055 mbar) from Mathe et al. 2020 (CIRS, many epochs) and Vinatier et al. 2015 (19 Feb 2012).
Only profiles at similar latitude are chained into a growth rate; the two retrievals are different products (a systematic offset is possible).
"""
import numpy as np
import check_feb2012 as obs
import polar_profiles as pp

P = np.array([0.03, 0.04, 0.055])
GASES = ("HCN", "C2H2", "C2H6", "C3H4", "C4H2", "C2H4", "HC3N", "CO2", "C6H6")


def mathe(ep, g):
    e = pp.EPOCHS[ep]
    pr = pp.read_profile_file(pp.DATA_DIR / f"{e.abundance_stem}_profq_{g}_MATHE2020.txt")
    q = np.where(pr["value"] > 0, pr["value"], 1e-14)
    return np.exp(np.interp(np.log(P), np.log(pr["p_mbar"]), np.log(q))), pr["latitude_deg"], pr["date"], pr["p_mbar"].min() < P.min()


def vinatier(stem, g):
    _, rows = obs.read(f"{stem}_profq_{g}.txt")
    o = np.argsort(rows[:, 1])
    return np.exp(np.interp(np.log(P), np.log(rows[o, 1]), np.log(rows[o, 3])))


EP = [("Ls05", "2010-01"), ("Ls11", "2010-07"), ("Ls25", "2011-09"), ("Ls66", "2015-03"), ("Ls72", "2015-09"), ("Ls76a", "2016-01"), ("Ls76b", "2016-02")]
print("mixing ratio at 0.04 mbar (about 300 km); latitude of the gas profile in brackets\n")
print(f"{'':16s}" + "".join(f"{g:>10s}" for g in GASES[:4]))
rows = {}
for ep, dt in EP:
    vals = [mathe(ep, g) for g in GASES[:4]]
    lat = vals[0][1]
    rows[ep] = {g: v[0][1] for g, v in zip(GASES[:4], vals)}
    print(f"{ep + ' ' + dt:12s}({lat:3.0f}) " + "".join(f"{v[0][1]:10.1e}" for v in vals))
stems = {"78.5S": "80S_256E_Ls31_2012_02_19", "75S": "75S_254E_Ls31_2012_02_19", "70S": "70S_253E_Ls31_2012_02_19", "65S": "65S_252E_Ls31_2012_02_19"}
feb = {}
for lab, s in stems.items():
    row = {}
    for g in ("HCN", "C2H2", "C2H6"):
        try:
            row[g] = vinatier(s, g)[1]
        except Exception:
            row[g] = np.nan
    feb[lab] = row
    print(f"{'Feb12 ' + lab:18s}" + "".join(f"{row.get(g, np.nan):10.1e}" for g in GASES[:4]))

months = {"Ls11": 0, "Feb12": 19, "Ls66": 19 + 37, "Ls76b": 19 + 37 + 11}     # months since July 2010
print("\nchained growth at about 80S (Jul 2010 -> Feb 2012 -> Mar 2015 -> Feb 2016), factor per period and per month")
for g in ("HCN", "C2H2", "C2H6", "C3H4"):
    q = [rows["Ls11"][g], feb["78.5S"].get(g, np.nan) if g != "C3H4" else np.nan, rows["Ls66"][g], rows["Ls76b"][g]]
    names = ["Jul2010", "Feb2012", "Mar2015", "Feb2016"]
    m = [0, 19, 56, 67]
    out = []
    for i in range(3):
        if np.isfinite(q[i]) and np.isfinite(q[i + 1]):
            f = q[i + 1] / q[i]
            out.append(f"{names[i]}->{names[i + 1]}: x{f:.2f} ({f ** (1 / (m[i + 1] - m[i])):.3f}/month)")
    print(f"  {g:5s} " + "   ".join(out))
    if g != "C3H4":
        f = q[2] / q[1]
        mo = 37
        r = f ** (1 / mo)
        print(f"        implied from Feb 2012 -> Mar 2015 average: x{r ** 1.6:.2f} in 49 d, x{r ** 3.0:.2f} in 90 d")
