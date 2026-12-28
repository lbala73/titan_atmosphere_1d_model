"""
Cooling x1.5 stress test of the darkness preview (the Step 4 verdict rule's allowance for missing coolers)
==========================================================================================================
With frozen opacity and no time-dependent forcing, dT/dt = f(T) is autonomous, so multiplying the net
infrared heating rate by 1.5 gives T_1.5(t) = T(1.5 t). We therefore integrate the cached columns of
darkness_preview.py to 135 days and read day 73.5 (for day 49) and day 135 (for day 90).
Opacity is not rebuilt (the rebuilt-opacity test in Step 2 changes T300 by 0.3 K at 90 days).

    python -u cooling_x15.py
"""
import json
import pickle
from pathlib import Path

import numpy as np

import cloud_onset as co
import convergence_repeat as cr
import darkness_preview as dp
import hindcast as hc

DAY, DT = 86400.0, 0.25
atm, T0 = cr.atmosphere(p_bot=100.0)
cols = pickle.loads(dp.CACHE.read_bytes())
import provenance as prov
prov.check_columns(cols, atm, T0, 'darkness preview')
out = {}
print(f"{'haze case (allowed at)':46s}{'day':>5s}{'x1.5 T300':>10s}{'Tsat H/Y':>12s}{'short by H/Y':>16s}")
for c, col in zip(dp.CASES, cols):
    _, Tt = col.integrate(T0, 135 * DAY, DT * DAY)
    for day, eq in ((49, 73.5), (90, 135.0)):
        T300, p300 = hc.at_300_km(atm, Tt[int(round(eq / DT))])
        q = float(np.exp(np.interp(np.log(p300), np.log(atm.p_mid), np.log(atm.vmr["HCN"]))))
        h, y = float(co.saturation_temperature(p300, q)), float(co.saturation_temperature(p300, q, "yu2023"))
        out[f"{dp.label(c)} day {day}"] = dict(T300=float(T300), p300=float(p300), Tsat_hudson=h, Tsat_yu=y)
        print(f"{dp.label(c) + ' (' + c[3] + ')':46s}{day:5d}{T300:10.1f}{h:7.1f}/{y:5.1f}{T300 - h:9.1f}/{T300 - y:5.1f}")
(Path(__file__).resolve().parent / "notes").mkdir(exist_ok=True)
(Path(__file__).resolve().parent / "notes" / "cooling_x15.json").write_text(json.dumps(out, indent=1))
