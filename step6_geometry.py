"""
Step 6: Earth/Saturn viewing geometry for the northern winter pole in 2027-2028 (approximate; good to about a degree).
Keplerian mean elements (JPL, 1800-2050 AD) for Earth-Moon barycentre and Saturn; Saturn pole from IAU (alpha 40.589, delta 83.537, J2000).
Titan's pole is taken as Saturn's. Prints: validation against known dates, then a table and JWST windows (solar elongation 85-135 deg).

    python step6_geometry.py
"""
import datetime as dt
import numpy as np

EL = {  # a, e, I, L, varpi, Omega  and their rates per Julian century (deg for angles, AU for a)
    "earth": ([1.00000261, 0.01671123, -0.00001531, 100.46457166, 102.93768193, 0.0],
              [0.00000562, -0.00004392, -0.01294668, 35999.37306329, 0.32327364, 0.0]),
    "saturn": ([9.53667594, 0.05386179, 2.48599187, 49.95424423, 92.59887831, 113.66242448],
               [-0.00125060, -0.00050991, 0.00193609, 1222.49362201, -0.41897216, -0.28867794]),
}
EPS = np.radians(23.43928)
POLE = np.array([np.cos(np.radians(83.537)) * np.cos(np.radians(40.589)), np.cos(np.radians(83.537)) * np.sin(np.radians(40.589)), np.sin(np.radians(83.537))])
OBL, R_TITAN, LS_PERI = 26.73, 2574.7, 279.0


def jd(d):
    return (d - dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400.0 + 2451545.0


def helio(body, d):
    T = (jd(d) - 2451545.0) / 36525.0
    a, e, I, L, vp, Om = [v0 + v1 * T for v0, v1 in zip(*EL[body])]
    M = np.radians((L - vp + 180) % 360 - 180)
    E = M
    for _ in range(30):
        E = M + e * np.sin(E) - 0.0 * E
        E = E  # fixed-point iteration converges for small e
    xp, yp = a * (np.cos(E) - e), a * np.sqrt(1 - e * e) * np.sin(E)
    nu = np.arctan2(np.sqrt(1 - e * e) * np.sin(E), np.cos(E) - e)
    w, O, i = np.radians(vp - Om), np.radians(Om), np.radians(I)
    x = (np.cos(w) * np.cos(O) - np.sin(w) * np.sin(O) * np.cos(i)) * xp + (-np.sin(w) * np.cos(O) - np.cos(w) * np.sin(O) * np.cos(i)) * yp
    y = (np.cos(w) * np.sin(O) + np.sin(w) * np.cos(O) * np.cos(i)) * xp + (-np.sin(w) * np.sin(O) + np.cos(w) * np.cos(O) * np.cos(i)) * yp
    z = (np.sin(w) * np.sin(i)) * xp + (np.cos(w) * np.sin(i)) * yp
    v = np.array([x, y * np.cos(EPS) - z * np.sin(EPS), y * np.sin(EPS) + z * np.cos(EPS)])     # equatorial J2000
    return v, np.degrees(nu) % 360


def geom(d):
    S, nu = helio("saturn", d)
    E, _ = helio("earth", d)
    se, ss = E - S, -S                                   # Saturn->Earth, Saturn->Sun
    dE, dS = np.linalg.norm(se), np.linalg.norm(ss)
    uE, uS = se / dE, ss / dS
    BE, BS = np.degrees(np.arcsin(POLE @ uE)), np.degrees(np.arcsin(POLE @ uS))
    phase = np.degrees(np.arccos(np.clip(uE @ uS, -1, 1)))
    elong = np.degrees(np.arccos(np.clip((-se) @ (-E) / (dE * np.linalg.norm(E)), -1, 1)))   # angle Sun-Earth-Saturn
    Ls = (nu + LS_PERI) % 360
    return dict(BE=BE, BS=BS, phase=phase, elong=elong, Ls=Ls, dist=dE, r=dS)


def scan(d0, d1, step_days):
    out, d = [], d0
    while d <= d1:
        out.append((d, geom(d)))
        d += dt.timedelta(days=step_days)
    return out


def first_zero(series, key, d0, d1):
    s = scan(d0, d1, 0.5)
    for (da, ga), (db, gb) in zip(s[:-1], s[1:]):
        if ga[key] * gb[key] <= 0:
            return da + (db - da) * (abs(ga[key]) / (abs(ga[key]) + abs(gb[key])))
    return None


def main():
    print("VALIDATION (known dates; the approximate elements should agree to within days)")
    z = first_zero(None, "BS", dt.datetime(2025, 4, 1), dt.datetime(2025, 6, 1))
    print(f"  sub-solar latitude crosses 0 (Saturn northern-autumn equinox): {z:%Y-%m-%d}   known 2025-05-06")
    z = first_zero(None, "BE", dt.datetime(2025, 2, 1), dt.datetime(2025, 5, 1))
    print(f"  sub-Earth latitude crosses 0 (ring-plane crossing seen from Earth): {z:%Y-%m-%d}   known 2025-03-23")
    z = first_zero(None, "BS", dt.datetime(2009, 6, 1), dt.datetime(2009, 10, 1))
    print(f"  sub-solar latitude crosses 0 (2009 equinox, Ls 0): {z:%Y-%m-%d}   known 2009-08-11")
    for yr, known in ((2025, "2025-09-21"), (2026, "2026-10-04"), (2027, "2027-10-18"), (2028, "2028-10-30")):
        s = scan(dt.datetime(yr, 8, 1), dt.datetime(yr, 12, 31), 0.5)
        d, g = max(s, key=lambda t: t[1]["elong"])
        print(f"  opposition {yr}: {d:%Y-%m-%d} (elongation {g['elong']:.1f}), known {known}")
    g = geom(dt.datetime(2012, 2, 19)); print(f"  19 Feb 2012: Ls (orbit) {g['Ls']:.1f}, sub-solar lat {g['BS']:.1f}, sub-Earth lat {g['BE']:.1f}   (known Ls 30.6; declination from Ls {np.degrees(np.arcsin(np.sin(np.radians(OBL))*np.sin(np.radians(30.6)))):.1f})")

    print("\nMATCHED SEASON (Feb 2012 Ls 30.6; cloud first imaged 8 Apr 2012 Ls 32.1; ISS limb detection 6 May 2012 Ls 33.1) -> northern autumn Ls + 180")
    for lab, ls in (("Feb 2012 analogue", 210.6), ("first imaging analogue", 212.1), ("ISS limb detection analogue", 213.1)):
        s = scan(dt.datetime(2027, 1, 1), dt.datetime(2029, 6, 1), 1.0)
        d, g = min(s, key=lambda t: abs(((t[1]["Ls"] - ls + 180) % 360) - 180))
        h = (R_TITAN + 300) * np.cos(np.radians(g["BE"])) - R_TITAN
        print(f"  {lab:28s} Ls {ls:5.1f}: {d:%Y-%m-%d}  sub-Earth lat {g['BE']:+.1f}  sub-solar lat {g['BS']:+.1f}  phase {g['phase']:.1f}  elongation {g['elong']:.0f}  Saturn-Earth {g['dist']:.2f} AU  "
              f"{'north pole beyond limb by %.1f deg; 300 km pole point projects %.0f km above limb' % (-g['BE'], h) if g['BE'] < 0 else 'north pole on the disk'}")

    print("\nTABLE every 30 days, 2027-2028  (JWST can observe when the solar elongation is 85-135 deg)")
    print("  date        Ls    sub-Earth lat  sub-solar lat  phase  elong  JWST  300km-pole-above-limb(km)  Titan(arcsec)")
    for d, g in scan(dt.datetime(2027, 1, 1), dt.datetime(2028, 12, 31), 30):
        ok = 85 <= g["elong"] <= 135
        h = (R_TITAN + 300) * np.cos(np.radians(g["BE"])) - R_TITAN if g["BE"] < 0 else float("nan")
        ang = 2 * R_TITAN / (g["dist"] * 1.495978707e8) * 206265
        print(f"  {d:%Y-%m-%d} {g['Ls']:6.1f} {g['BE']:+9.1f}      {g['BS']:+9.1f}    {g['phase']:5.1f} {g['elong']:6.0f}  {'yes' if ok else ' no'}   {h:10.0f}                {ang:.2f}")

    print("\nJWST WINDOWS (elongation 85-135 deg), 2027-2028")
    s = scan(dt.datetime(2027, 1, 1), dt.datetime(2028, 12, 31), 1.0)
    start = None
    for d, g in s + [(s[-1][0] + dt.timedelta(days=1), dict(elong=0))]:
        ok = 85 <= g["elong"] <= 135
        if ok and start is None:
            start = d
        if not ok and start is not None:
            gs = geom(start); ge = geom(d - dt.timedelta(days=1))
            print(f"  {start:%Y-%m-%d} to {(d - dt.timedelta(days=1)):%Y-%m-%d}  ({(d - start).days} days)  Ls {gs['Ls']:.0f}-{ge['Ls']:.0f}  sub-Earth lat {gs['BE']:+.1f} to {ge['BE']:+.1f}")
            start = None


if __name__ == "__main__":
    main()
