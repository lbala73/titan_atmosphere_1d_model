"""Compare the model's haze (and the extra 3e-4 layer) with CIRS extinction numbers (Vinatier 2015)."""
import numpy as np
import convergence_repeat as cr
import validate_band_radiation as val
atm, T0 = cr.atmosphere(p_bot=100.0)
dz = np.abs(np.diff(atm.z_edges_km))*1e5
sel = (atm.p_mid>0.03)&(atm.p_mid<0.06)
zmid = 0.5*(atm.z_edges_km[:-1]+atm.z_edges_km[1:])
for shape in ("flat","linear"):
    h = val.haze_absorption(atm, shape, 2.0)
    for ib in (np.argmin(abs(np.arange(h.shape[1])-0),),):
        pass
    print(shape, "extinction by layer (cm-1), per-bin column nearest 1090 cm-1 (bin index from band_radiation grid unknown -> print max over bins above 600)")
    print("  layers p_mid:", atm.p_mid[sel].round(4), "z_km", zmid[sel].round(0))
    print("  x1 haze, max over bins:", h[sel].max(axis=1))
    print("  x1 haze, vertical tau over layer:", float((h[sel].max(axis=1)*dz[sel]).sum()))
k = 3e-4/dz[sel].sum()
print("extra layer extinction (grey) cm-1:", k, " thickness km:", dz[sel].sum()/1e5)
print("CIRS (Vinatier 2015) mid-lat extinction minimum at 330-350 km, 1090 cm-1: ~1e-11 cm-1; at 400 km 8.4e-12")
print("ratio extra layer / CIRS minimum:", k/1e-11)
print("UV/IR cross-section ratio for haze (Vinatier 2015, 343 nm vs 1090 cm-1): 835 ->  tau_343 for tau_IR=3e-4:", 3e-4*835)
