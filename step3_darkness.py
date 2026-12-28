"""Step 3, part 3: 90-day darkness test with 8 gases (high abundance), using the cached columns from step3_build.py.
Same set-up and readouts as darkness_preview.py; compares with its 4-gas numbers (notes/darkness_preview.json)."""
import json
import pickle
import numpy as np
import convergence_repeat as cr
import cloud_onset as co
import hindcast as hc
import step3_build as s3
import darkness_preview as dp

DAY = 86400.0
atm4, T0 = cr.atmosphere(p_bot=100.0)
atm8 = s3.with_new_gases(atm4, "Ls66")
cols = pickle.loads(s3.CACHE_8GAS.read_bytes())
import provenance as prov
prov.check_columns(cols, atm8, T0, 'step3 8-gas')
old = json.loads(dp.OUT.read_text())
res = {}
print(f"{'haze case':32s}{'day':>4s}{'4-gas T300':>11s}{'8-gas T300':>11s}{'change':>8s}{'8-gas too warm by H/Y':>26s}")
for c, col in zip(dp.CASES, cols):
    _, Tt = col.integrate(T0, dp.N_DAYS * DAY, dp.DT * DAY)
    for day in (49, 90):
        T300, p300 = hc.at_300_km(atm8, Tt[int(round(day / dp.DT))])
        q = float(np.exp(np.interp(np.log(p300), np.log(atm8.p_mid), np.log(atm8.vmr["HCN"]))))
        h, y = float(co.saturation_temperature(p300, q)), float(co.saturation_temperature(p300, q, "yu2023"))
        k = f"{dp.label(c)} day {day}"
        res[k] = dict(T300=float(T300), p300=float(p300), q_hcn=q, Tsat_hudson=h, Tsat_yu=y)
        t4 = old[k]["T300"]
        print(f"{dp.label(c):32s}{day:4d}{t4:11.1f}{T300:11.1f}{T300 - t4:8.1f}{T300 - h:15.1f}/{T300 - y:5.1f}")
(dp.HERE / "notes").mkdir(exist_ok=True)
(dp.HERE / "notes" / "step3_darkness.json").write_text(json.dumps(res, indent=1))
