"""Benzene ice saturation temperature at ~300 km, three published vapour-pressure curves.
Curves (all pressures converted to mbar):
  yu2023   Dykyj 1999 as adopted by Yu et al. 2023: log10 P[bar] = 6.72391 - 2107.85/(T-16.45)
  hudson2022  Hudson et al. 2022 (QCM, 135-160 K): ln P[Torr] = -5978.2/T + 25.6
  dubois2021  Dubois et al. 2021 (T<146 K): log10 P[mbar] = 9.22 - 2150/T   (disputed by Hudson 2022)
"""
import numpy as np
from scipy.optimize import brentq
TORR = 1.33322  # mbar per Torr
CURVES = {
 "yu2023":     lambda T: 10**(6.72391 - 2107.85/(T-16.45))*1000.0,
 "hudson2022": lambda T: np.exp(-5978.2/T + 25.6)*TORR,
 "dubois2021": lambda T: 10**(9.22 - 2150.0/T),
}
def tsat(p, q, c):
    return brentq(lambda T: CURVES[c](T) - q*p, 90, 250)
def qsat(p, T, c):
    return CURVES[c](T)/p

print("== Check against published tables ==")
print("Hudson 2022 Table 3 (1e-8 Torr): 135:0.754 140:3.67 145:16.0 150:63.2 155:229")
print("this code (hudson):", {T: round(CURVES['hudson2022'](T)/TORR*1e8,3) for T in (135,140,145,150,155)})
print("Hudson Table 2 Ruzicka column at 142.5 K 9.91e-8 Torr; Dubois table at 142.5: 95.4e-8 Torr")
print("this code (yu/Dykyj) 142.5 K [1e-8 Torr]:", round(CURVES['yu2023'](142.5)/TORR*1e8,2), " dubois:", round(CURVES['dubois2021'](142.5)/TORR*1e8,1))
print("Dubois 2021 Table 3 at 142.5 K: 1.27e-6 mbar; this code dubois:", CURVES['dubois2021'](142.5))
print("Yu 2023 rounded table: ~1e-10 bar at 140 K ->", CURVES['yu2023'](140)/1000, "bar")

print("\n== Literature case checks ==")
# Vinatier 2018: May 2013, ~0.03 mbar, saturated vmr ~2e-6 (their own T profile, F&S09-type curve); implied T:
for c in ("yu2023","hudson2022","dubois2021"):
    print(f"  q=2e-6, p=0.03 mbar -> T_sat {tsat(0.03,2e-6,c):.1f} K ({c})")
# Mathe 2020 Ls76a: C6H6 1.8e-7 at 0.04 mbar, T = 148.4 K (86S); saturation ratio:
for c in ("yu2023","hudson2022","dubois2021"):
    S = 1.8e-7*0.04/CURVES[c](148.4)
    print(f"  Mathe Ls76a 1.8e-7 @0.04 mbar, T=148.4 K: S = {S:.2f} ({c})  T_sat={tsat(0.04,1.8e-7,c):.1f} K")

print("\n== Saturation temperature (K) at 300 km pressures, by benzene mixing ratio ==")
qs = [1e-10, 2e-10, 1e-9, 1e-8, 1.6e-8, 1e-7, 1.8e-7, 1e-6, 2e-6, 1e-5, 1e-4]
for p in (0.030, 0.045):
    print(f"p = {p} mbar")
    print("   q        " + "  ".join(f"{c:>11s}" for c in CURVES))
    for q in qs:
        print(f"  {q:8.1e}  " + "  ".join(f"{tsat(p,q,c):11.1f}" for c in CURVES))

print("\n== Mixing ratio needed for ice at T (S=1) ==")
for T in (169.5, 150, 140, 135, 130):
    print(f" T={T}: " + ", ".join(f"{c} p=0.03: {qsat(0.03,T,c):.1e}" for c in CURVES))
print("\nBenzene mixing ratio of 1 (pure) at 169.5 K needs p >", {c: f"{CURVES[c](169.5):.1e} mbar" for c in CURVES})
