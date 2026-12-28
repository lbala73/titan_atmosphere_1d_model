"""Step 3, part 4: three cheap tests of what could account for the temperature gap (8 gases, high abundance, darkness).
 1  does the gap depend on the altitude chosen (250-325 km)?
 2  how much does an enriched HCN amount raise the ice temperature (target only; cooling not changed)?
 3  how much vertical motion (upwelling, cooling) would close the gap, from the adiabatic term -w (dT/dz + g/cp)?
Reuses the cached columns data/step3_columns_high.pkl; no new opacity build."""
import json, pickle
import numpy as np
import band_radiation as br
import cloud_onset as co
import convergence_repeat as cr
import step3_build as s3
import darkness_preview as dp

DAY = 86400.0
atm4, T0 = cr.atmosphere(p_bot=100.0)
atm8 = s3.with_new_gases(atm4, "Ls66")
cols = pickle.loads(s3.CACHE_8GAS.read_bytes())
import provenance as prov
prov.check_columns(cols, atm8, T0, 'step3 8-gas')
ALLOWED = [0, 1, 2, 3]            # the four calibrated haze cases (diagnostic excluded)
NAMES = [dp.label(dp.CASES[i]) for i in ALLOWED]
runs = {}
for i in ALLOWED:
    _, Tt = cols[i].integrate(T0, dp.N_DAYS * DAY, dp.DT * DAY)
    runs[i] = {d: Tt[int(round(d / dp.DT))] for d in (0, 49, 90)}


def at_z(T, z_km):
    z = br.hydrostatic_altitude(atm8.p_edges_mbar, T, anchor_p_mbar=atm8.p_edges_mbar[-1], anchor_z_km=atm8.z_edges_km[-1])
    p = np.exp(np.interp(z_km, z[::-1], np.log(atm8.p_edges_mbar[::-1])))
    return float(np.interp(np.log(p), np.log(atm8.p_mid), T)), float(p)


def q_hcn(p):
    return float(np.exp(np.interp(np.log(p), np.log(atm8.p_mid), np.log(atm8.vmr["HCN"]))))


out = {}
print("TEST 1: too warm by (K, Hudson/Yu) at several altitudes, 8 gases, February HCN\n")
print(f"{'haze case':30s}{'day':>4s}" + "".join(f"{z:>17d} km" for z in (250, 275, 300, 325)))
for i, nm in zip(ALLOWED, NAMES):
    for d in (0, 49, 90):
        row = f"{nm:30s}{d:4d}"
        for z in (250, 275, 300, 325):
            T, p = at_z(runs[i][d], z)
            h, y = float(co.saturation_temperature(p, q_hcn(p))), float(co.saturation_temperature(p, q_hcn(p), "yu2023"))
            row += f"{T - h:10.1f}/{T - y:5.1f}  "
            out[f"t1 {nm} day {d} z{z}"] = dict(T=T, p=p, gap_hudson=T - h, gap_yu=T - y)
        print(row)
print("   (the day 0 row is the starting gap before any cooling; T and pressure at each altitude are in the json)\n")

print("TEST 2: ice temperature raised by more HCN (cooling unchanged), gap at 300 km, Hudson/Yu\n")
facts = [1, 2, 5, 10, 30, 100]
print(f"{'haze case':30s}{'day':>4s}" + "".join(f"{'HCN x' + str(f):>15s}" for f in facts))
for i, nm in zip(ALLOWED, NAMES):
    for d in (49, 90):
        T, p = at_z(runs[i][d], 300.0)
        q0 = q_hcn(p)
        row = f"{nm:30s}{d:4d}"
        for f in facts:
            h = float(co.saturation_temperature(p, min(q0 * f, 0.5)))
            y = float(co.saturation_temperature(p, min(q0 * f, 0.5), "yu2023"))
            row += f"{T - h:9.1f}/{T - y:4.1f} "
            out[f"t2 {nm} day {d} x{f}"] = dict(q=q0 * f, gap_hudson=T - h, gap_yu=T - y)
        print(row)
print(f"   (February HCN at 300 km is about {q_hcn(at_z(T0, 300.0)[1]):.1e}; x50 is about 1e-5)\n")

print("TEST 3: steady upwelling that would supply the gap by itself, from dT/dt = -w (dT/dz + g/cp)\n")
g_cp = br.G0 / br.CP * 1000.0                      # K/km at the surface value; correction below
print(f"{'haze case':30s}{'day':>4s}{'gap H/Y (K)':>14s}{'dT/dz':>9s}{'g/cp':>7s}{'w needed (mm/s) H/Y':>26s}")
for i, nm in zip(ALLOWED, NAMES):
    for d in (49, 90):
        T = runs[i][d]
        z_e = br.hydrostatic_altitude(atm8.p_edges_mbar, T, anchor_p_mbar=atm8.p_edges_mbar[-1], anchor_z_km=atm8.z_edges_km[-1])
        zm = 0.5 * (z_e[:-1] + z_e[1:])
        k = int(np.argmin(np.abs(zm - 300.0)))
        dTdz = (T[k + 1] - T[k - 1]) / (zm[k + 1] - zm[k - 1])          # K/km
        gcp = br.G0 * (br.R_TITAN_KM / (br.R_TITAN_KM + 300.0)) ** 2 / br.CP * 1000.0
        Tz, p = at_z(T, 300.0)
        gh = Tz - float(co.saturation_temperature(p, q_hcn(p)))
        gy = Tz - float(co.saturation_temperature(p, q_hcn(p), "yu2023"))
        Gam = dTdz + gcp
        w = lambda gap: gap / (d * DAY) / Gam * 1e6 if Gam > 0 else float("nan")   # K -> mm/s ( (K/s)/(K/km) = km/s; x1e6 = mm/s )
        print(f"{nm:30s}{d:4d}{gh:8.1f}/{gy:5.1f}{dTdz:9.2f}{gcp:7.2f}{w(gh):14.1f}/{w(gy):5.1f}")
        out[f"t3 {nm} day {d}"] = dict(gap_hudson=gh, gap_yu=gy, dTdz=float(dTdz), g_cp=float(gcp), w_mm_s_hudson=w(gh), w_mm_s_yu=w(gy))
dp.HERE.joinpath("notes").mkdir(exist_ok=True)
dp.HERE.joinpath("notes", "step3_cheap.json").write_text(json.dumps(out, indent=1))
