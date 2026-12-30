# Radiative Bounds on Titan's High-Altitude Polar Clouds

This repository investigates a central puzzle in Titan's seasonal climate: **what cooled Titan's south polar stratopause (~300 km) from ~170 K to hydrogen cyanide (HCN) ice condensation within months in early 2012—and what does that bound imply for the northern autumn cloud expected after the 2025 equinox?**

The project is organized as a **two-stage progression**, moving from a foundational global-mean model to a spectrally resolved line-by-line polar radiative-transfer investigation:

1. **Stage 1 — Foundational 1D Grey Climate Model (`titan_RT.py`, `app.py`, Figs. 1–4):** Reproduces the classic two-channel shortwave + grey thermal-IR benchmark of **Robinson & Catling (2012)** against **Huygens HASI** observations (with an interactive **Streamlit + Plotly** web app). *Why it leads to Stage 2:* a grey model captures Titan's greenhouse/anti-greenhouse balance (`RMSE = 4.70 K`), but lumping all infrared wavelengths together misses the stratopause and cannot capture stratospheric radiative cooling timescales—showing why line-by-line spectroscopy is required to study a 49–90 day polar freeze.
2. **Stage 2 — 1D Line-by-Line Polar Radiative Transfer (`band_radiation.py`, Steps 1–6, Figs. 5–7):** Computes HITRAN line-by-line thermal-IR exchange matrices across 75 spectral bins (20 cm⁻¹, 10–1510 cm⁻¹) for eight gases plus photochemical haze, benchmarked against **Bézard et al. (2018)** and **Teanby et al. (2017)**, coupled with Cassini/CIRS south-polar limb retrievals (**Vinatier et al. 2015, 2020**; **Mathé et al. 2020**) and modern laboratory vapor-pressure curves (**Hudson & Gerakines 2023**; **Yu et al. 2023**; **Hudson et al. 2022**).

![1D Polar Column Radiative Bound](figures/07_1d_column_radiative_schematic.png)

---

## The Science Question & Literature Context

In **2012** (early southern autumn), Cassini found a massive **HCN ice cloud** near **300 km** altitude over Titan's south pole (**de Kok et al. 2014**; **West et al. 2016**). The first unambiguous detection is **6 May 2012** (West et al. 2016; day 77 of our 90-day run); **Hanson et al. (2025)** find possible evidence in an image from **8 April 2012** (day 49) but cannot rule out limb brightening of the detached haze, so we call day 49 the *earliest possible* detection. On **19 February 2012**, the closest Cassini/CIRS limb retrieval (81.5°S) measured ~170 K at 300 km (**Vinatier et al. 2015**)—roughly 55 K too warm for February's HCN mixing ratio (~1.8 × 10⁻⁷) to freeze.

Because Saturn takes 29.5 Earth years to orbit the Sun, Titan's **north pole** is now entering the same early-autumn season following the 2025 equinox. Current literature highlights a sharp radiative and microphysical tension:
- **de Batz de Trenquelléon et al. (2025, *Nat. Commun.*)** reproduce the 2012 southern cloud in the 3D Titan PCM (radiating with four gases: CH₄, C₂H₆, C₂H₂, HCN) and predict the northern counterpart to form "around the end of 2027" and to be detectable from Earth during 2028 (JWST NIRSpec for HCN ice), triggered by cooling lower down (~200 km) and benzene (C₆H₆) nucleating first to seed HCN near ~130 K.
- **Teanby et al. (2017, *Nat. Commun.*)** showed that polar subsidence enriches short-lived trace gases in the winter vortex, boosting mesospheric infrared cooling while simultaneously warming the column adiabatically.
- **Hanson et al. (2023, *PSJ*)** found that reproducing the observed particle sizes and number densities of the 2012 cloud with pure HCN microphysics requires **97–107 K**—substantially colder than equilibrium saturation (~125 K).

### Why a 1D Line-by-Line Column Model?
In a 3D global climate model, winds, adiabatic subsidence warming, gas advection, haze transport, and coarse band radiation are tightly coupled—making it difficult to isolate how much cooling thermal infrared emission can actually supply on its own.

Sunlight and polar subsidence both *warm* this level, so a column with zero insolation and zero subsidence omits two heating terms. **It is therefore a cold-leaning test of what infrared emission alone can do, not a proof.** Its limits, stated up front:
- The omitted heating is not small: a rough solar-heating estimate at 0.055 mbar is comparable to the radiative cooling itself (unvalidated), so every "extra cooling needed" number below is a lower bound ("at least").
- The model **cools more slowly than published rates** in two benchmarks (see *Model Verification*): 0.57× Teanby et al. at 0.1 mbar for the March 2015 state, and below the Bézard et al. floor at 5 mbar for linear haze. A `×1.75–2.4` cooling stress test (`step5_stress.py`) is reported in the table below; those factors come from the cold 2015 state and are a worst case for a warm start.
- C₃H₄ (propyne), C₃H₈ and C₆H₆ are not included. Teanby et al. (2017) name C₃H₄, C₄H₂ and HC₃N as the main coolers **at 0.01 mbar** (about 380 km); at 0.1 mbar their Table 1 gives only about +10% (0.50 to 0.55 K/day) for 2015 against 2011 gases. Mathé et al. (2020) retrieve C₃H₄ only above 353 km (7.3 × 10⁻⁸ there in March 2015). *If* the 300 km amount is no larger, an optically thin estimate from the ν₉ band strength (Blanquet et al. 1992) gives at most about 0.02–0.06 K/day, against the 0.24–0.41 K/day that `C15` needs. So C₃H₄ is not a main reason for doubt at 300 km, and it cannot explain the 0.1 mbar benchmark miss either (the amount at 300 km is unmeasured, so this is a bound, not a result). Teanby's doubling at 0.01 mbar is not reproduced here: the start cooling at 0.01 mbar is 0.61 K/day for the February gases and 0.58 K/day for `C15` (linear ×1 haze). That does not affect 300 km.
- Some gas amounts near 300 km are upper limits used as values: HC₃N and C₂H₄ (2σ limits in the March 2015 profiles) and C₄H₂ (retrieved only down to 388 km, held constant below). This adds cooling, so it favours closing the gap.
- The ice temperature is for pure HCN. Co-condensation with other species, or nucleation on benzene (de Batz de Trenquelléon et al. 2025), would let HCN freeze at warmer temperatures; that is not tested here.
- Starting temperature (81.5°S) and gases (78.5°S) come from different latitudes, and the 2012 vortex edge is not known.

The supported statement is: **starting from the 19 February 2012 profile near 80°S, clear-sky infrared cooling by the gases included here does not reach HCN saturation at 300 km within 90 days.** Continued to 1,500 days with the same fixed opacity, every case does reach it, but only after about 170 to 1,100 days (see *How long would radiation alone take?* below), which is 2 to 10 times too slow. The wider claim that radiation is ruled out under any realistic sunlight or subsidence is *not* supported.

---

## Part I: Line-by-Line Polar Radiative Transfer & 2012 Cloud Bounds

### Headline Findings (Steps 1–6)

Every test below starts from the 19 February 2012 Cassini/CIRS profile (169.5 K at 300 km, 100 mbar cold tropopause floor, trace gases condensed below 30 mbar, hydrostatic *z*(*p*, *t*) contraction tracked) with **zero insolation and zero subsidence**, evaluated against each run's own equilibrium HCN saturation temperature (Hudson 2023 / Yu 2023):

*Gaps are in K, from the smallest gap (warmer ice curve, the verdict rule) to the largest gap (colder ice curve) over the four tuned hazes; every row uses both ice curves (Hudson 2023 and Yu 2023). The verdict rests on the lower end.*

| Radiative Lever Tested | Too warm at Day 49 (8 Apr, earliest possible detection) | Too warm at Day 90 (19 May) | Physical Takeaway |
| :--- | :---: | :---: | :--- |
| **Fading sunlight alone** (`hindcast.py`, Scenario C; *exploratory*) | — | Cools ≤ 6.5 K total | Early version: **10 mbar floor and gases not condensed**, i.e. not the final 100 mbar setup (the 10 mbar floor caused a −5.4 K bias in the darkness run). Geometrically sunlit, but light crosses a long haze path (35% mean transmission for τ = 0.1 above 200 km, 6% for 0.5). Not rerun. |
| **4 baseline gases + tuned polar haze** (`darkness_preview.py`) | **31–43 K** | **22–37 K** | Even in total darkness, baseline radiation is far too weak (`0.4–1.1 K/day` extra cooling needed). |
| **8 gases (+ CO₂, C₂H₄, C₄H₂, HC₃N at 2015 high/UL)** (`step3_darkness.py`) | **30–41 K** | **21–34 K** | Four minor coolers add only **1.4–2.6 K**; shortfall holds across 250–325 km and `×1.5` cooling (`14–29 K` at day 90). |
| **HCN enrichment alone, up to ×300** (`step5_scan.py`, `B36`–`B300`) | **13–31 K** | **4–24 K** | HCN raises the frost point by ~10–15 K but adds almost no cooling; fails even at ×300. |
| **Uniform enrichment of HCN + C₂H₂ + C₂H₆** (`step5_scan.py`, Series A) | Closes at **×100–300** | Closes at **×44–85** | **Unphysical:** Cassini observed polar C₂H₂ growing only ~×2.7 and C₂H₆ ~×0.9–1.9 (not ×45–300). |
| **2015 HCN, C₂H₂ and C₂H₆ only (`C15`)** from day 0, other gases at February values (`step5_scan.py`; Mathé et al. 2020, Ls 66) | **19–29 K** | **10–22 K** | Realistic polar enrichment cuts the gap mainly via the +11 K frost-point shift (only 2–4 K extra cooling); still needs **at least 0.24–0.41 K/day** extra cooling at day 90 (**0.66–0.84 K/day** at day 49). **The model under-cools the 2015 benchmark (see next row), so this is not established for the real 2015 atmosphere; C₃H₄ is not the likely reason at 300 km (see Limits).** |
| **Cooling stress test** (`step5_stress.py`; cooling ×1.75 = 1/0.57, ×2.4 = 1/0.42; a worst case for a warm start) | Feb 2012 gases: **18–33 K** (×2.4). `C15`: **6–18 K** (×2.4) | Feb 2012 gases: **7–26 K** (×2.4). `C15`: **−4 to +10 K** (×2.4), **−1 to +13 K** (×2.0), **+1 to +14 K** (×1.75) | Feb 2012 gases stay too warm at every factor. `C15` closes at day 90 only for the thickest haze (`linear ×1`) and only at ×2.0 or more; at day 49 it never closes. The 2015-gas result is therefore sensitive to the model's cooling deficit. |
| **`C15` at 200 km** (`step6_200km.py`; exploratory, same haze set) | **13–17 K** (HCN held at the 233 km value); **21–25 K** (February HCN) | **9–15 K**; **17–23 K** | The Mathé et al. March 2015 HCN profile ends at 0.17 mbar (233 km). The first value holds HCN at 3.4 × 10⁻⁶ down to 200 km, 11 times the February value there, which raises the ice temperature by about 7–8 K and is not measured. With the February HCN, 200 km is about as far from freezing as 300 km. Pure 1D radiation does not reach saturation at either value. |
| **`C15` + 30 K colder initial vortex core** (`step5_scan.py`) | **0.6–7.6 K** | **−4.5 to +5.3 K** | Within about ±5 K of closing at day 90, but requires ~133 K at 300 km on Feb 19 (~36 K colder than retrieved at 81.5°S). A quantification only. No 2012 profile shows such a core (CIRS, 19 Feb 2012: 167.6–169.9 K at 300 km from 65°S to 80°S), but steep polar gradients were seen later: in March 2015 the temperature at 0.1 mbar was 149.5 K at 78°S (Mathé et al. 2020) and 116 K at 81.3°S (Vinatier et al. 2020), and by then the 0.05 mbar level had sunk to about 250 km. |
| **86°S composite** (`step4_run.py s86`; 4 gases, 10 K colder above 1 mbar, gases ×2) | **22–33 K** | **14.5–27 K** | The most favourable single composition change in the Step 4 set still leaves the layer too warm (8 K at day 90 with cooling ×1.5, thickest haze). |

### How long would radiation alone take? (`step5_time_to_ice.py`)
The same cached columns were integrated to 1,500 days (fixed opacity, no sunlight, no vertical motion, gases and haze fixed). Every case reaches HCN saturation at geometric 300 km, but much later than the 49–90 days observed. Days to ice, range over the four tuned hazes:

| Gases | Yu 2023 curve (warmer; verdict rule) | Hudson 2023 curve | Times 90 days (Yu) |
| :--- | :---: | :---: | :---: |
| February 2012, 4 gases | 302–922 | 350–1,090 | 3–10 |
| February 2012 HCN, C₂H₂, C₂H₆ plus CO₂, C₂H₄, C₄H₂, HC₃N at March 2015 values (8 gases) | 276–680 | 318–790 | 3–8 |
| `C15` (2015 HCN, C₂H₂, C₂H₆) | 169–395 | 189–455 | 2–4 |

These are lower bounds on the time, not forecasts: sunlight and subsidence would slow the cooling, and composition and haze are held fixed for hundreds of days. The opacity check against rebuilding covers 90 days (+0.3 K); an independent audit found +0.7 K for `C15` to 216 days. Radiation from the observed February state is therefore **too slow by about a factor of 2 to 10**, which is the 90-day gap stated as a time. With the model's cooling multiplied by ×2.4, each time shrinks by that factor.

### Model Verification & Numerical Checks
- **Low-latitude benchmark (`validate_band_radiation.py`) — one pre-set criterion missed:** Compared with **Bézard et al. (2018)**, with haze, relaxation times agree within the pre-set factor of 1.5 (0.1 mbar: 15.7–16.3 d against the paper's 16.1 d; 5 mbar: 264–281 d against 215 d). The 5 mbar *cooling rate* for linear haze is **3.56 × 10⁻⁷ K/s against a floor of 3.8 × 10⁻⁷ (FAIL)**; flat haze gives 4.1 × 10⁻⁷ (PASS) but, like linear haze, sits below the published 5.7–10 × 10⁻⁷ K/s range. At 0.1 mbar the model sits inside the range. A likely cause is the missing nitrile haze and the missing C₃H₄/C₃H₈ (Bézard's model includes them). The script prints "DOES NOT MEET ALL PRE-SET CRITERIA".
- **Polar haze tuning & March 2015 test (`calibrate_haze.py`, `step1b_haze_2015.py`):** Low-latitude `flat ×1` haze over-cooled **Teanby et al. (2017)** 2010–2011 polar rates at every epoch (1.60–1.93×). Tuning a 6-case smooth haze family constrains polar far-IR haze to ~0.1–0.55× low-latitude (3 of 6 cases consistent across all epochs; 4 of 6 at latitude-matched epochs). Testing on **March 2015** (`81.3°S` matched temperature + observed **Vinatier et al. 2020** haze, zero tuned knobs) yields **0.57× at 0.1 mbar** and **0.79× at 1.0 mbar** (0.42× at 0.01 mbar). The pre-set pass mark was 0.67–1.5×, so **the 0.1 mbar test FAILED** (1 mbar passed); the model cools too slowly for this state, with 8 gases as well as 4 (0.56×). The same test showed far-IR haze `< 600 cm⁻¹` drives ~90% of cooling at 116 K. A first run paired a 78°S temperature profile with an 81.3°S haze; the matched-temperature rerun is the one reported (both are kept in `notes/`). Because the misses are toward too little cooling, they favour an "insufficient" verdict; the stress test above removes that tilt as far as it can.
- **Numerical convergence (`convergence_repeat.py`):** Extending the lower boundary from 10 mbar (which imposed an artificial 132 K floor causing a −5.4 K bias) to the cold ~70 K tropopause at **100 mbar** passes all 7 convergence tests (`dt/2`, 8 angles, 10 cm⁻¹ bins, 10⁻⁴ mbar top, 300 mbar bottom, 100 layers, and rebuilt opacity across 6 builds) plus `< 30 mbar` condensation within **< 0.4 K** (largest shift +0.31 K).
- **Sensitivity checks (`step4_run.py`, `step4_width.py`, `benzene_ice_check.py`):** `C₄H₂`/`HC₃N` Lorentz line widths shift day-90 *T*(300 km) by **≤ 0.05 K** (Doppler-broadened at 300 km); `±1σ` gas retrieval uncertainties shift the gap by **±1–2 K**; benzene ice is thermodynamically impossible at 169.5 K (and at February's 2 × 10⁻¹⁰ upper limit requires 116–118 K on the Yu 2023 and Hudson 2022 curves, 105 K on the Dubois 2021 curve).

### Implications for the 2027 Northern Autumn Onset (Step 6)
At the matched northern autumn season (*L*<sub>s</sub> = 210.6°, mid-October 2027), Saturn's orbital eccentricity provides **about 8–9% more sunlight** than in southern autumn (*L*<sub>s</sub> = 30.6°), slightly opposing early cooling. **de Batz de Trenquelléon et al. (2025)** predict the northern cloud around the end of 2027 and say it should be detectable from Earth during 2028 with JWST. This work does not test that prediction; it gives temperature and gas *conditions* a northern cloud would need. Because the 2012 gases do not reach saturation by radiation alone in this column, and the 2015-gas result is sensitive to the model's cooling deficit, observations matched to real facility limits (`step6_geometry.py`, approximate ephemeris, good to about a degree and a few days) are the next test:
- **Geometry:** In the 2027–28 matched-season windows the sub-Earth latitude is −12° to −14° (−19° in 2028), so the north pole sits 12–19° behind the limb and a 300 km cloud over the pole projects about 140–240 km above the geometric limb. JWST can observe (solar elongation 85–135°) 16 Jul – 5 Sep 2027, 30 Nov 2027 – 17 Jan 2028, 29 Jul – 18 Sep 2028 and 12–31 Dec 2028. The 2027 windows fall in JWST Cycle 6 (proposal deadline passed, 30 Sep 2026); the 2028 windows fall in Cycle 7.
- **JWST NIRSpec / MIRI and ground-based adaptive optics:** can test whether and when a northern polar cloud appears and, with NIRSpec, whether it shows HCN ice (de Batz et al. say it should). They cannot separate 200 from 300 km (0.1″ elements are about 620 km at 8.6 AU) and MIRI's field blends the polar cloud with the disk.
- **ALMA (Cycle 14: proposals due 22 Apr 2027, observing from Oct 2027):** published Titan beams are 0.15–0.5″ and smooth 10–20° of latitude, so it constrains hemispheric mesospheric HCN and temperature, not the polar cap or a few-hundred-km cold core.
- **A future Titan orbiter** with an infrared limb sounder is the only route to resolve the polar structure directly.

### Polar Pipeline Figures (`figures/`)

#### Figure 5. Cassini/CIRS South Polar Evolution (`figures/05_polar_profiles_cirs.png`)
![Cassini CIRS South Polar Profiles](figures/05_polar_profiles_cirs.png)

**How to read this plot:** Four vertical profiles of Titan's south polar middle atmosphere from 10 mbar (lower stratosphere) up to 10⁻⁵ mbar (upper mesosphere), generated by `generate_polar_figures.py` from **Mathé et al. (2020)**. Colors progress chronologically from **light cyan (Aug 2009, right after southern autumn equinox, *L*<sub>s</sub> = 1°)** through **teal (Sep 2011, *L*<sub>s</sub> = 25°)** and **medium blue (Mar 2015, *L*<sub>s</sub> = 66°)** to **deep indigo (Jan 2016, deep winter, *L*<sub>s</sub> = 76°)**, with shaded bands indicating 1σ retrieval uncertainties. **Panel (a)** shows temperature; **Panels (b)–(d)** show volume mixing ratios for HCN, acetylene (C₂H₂), and benzene (C₆H₆). In Panel (d), **left-pointing triangles** indicate 2σ upper limits (non-detections).

**What this means for Titan:** Between equinox and mid-winter, the polar middle stratosphere (0.1–10 mbar) cools from ~180 K down to ~115 K while **polar subsidence** (descending air) maintains a warm stratopause pocket near ~0.01 mbar through **adiabatic warming**. That same descending circulation transports photochemical trace gases down from high altitudes, enriching HCN, C₂H₂, and benzene by **10× to 1,000×** inside the polar vortex—raising the frost point of cloud-forming vapors and accelerating thermal-IR cooling.

---

#### Figure 6. Spectrally Resolved Cooling Benchmark Against Bézard et al. (2018) (`figures/06_band_radiation_validation.png`)
![Band Radiation Validation](figures/06_band_radiation_validation.png)

**How to read this plot:** A two-panel validation of our line-by-line thermal infrared model against **Bézard, Vinatier & Achterberg (2018)** at low latitudes (20°S, March 2007, Vinatier et al. 2010 profiles), from 20 mbar up to 0.01 mbar. **Panel (a)** shows **radiative relaxation time** (Earth days)—the characteristic timescale for a small temperature perturbation to decay by thermal-IR emission. **Panel (b)** shows the **thermal-IR cooling rate** (K s⁻¹). Curves step from **light cyan** (four baseline gases only: CH₄, C₂H₂, C₂H₆, HCN), to **teal** (gases + linear haze), to **deep indigo** (gases + flat mid-IR haze). **Open black circles** and **black horizontal bars** mark the Bézard et al. (2018) reference values.

**What this means for Titan:** Thin air in the upper stratosphere (0.1 mbar) adjusts to temperature perturbations in **~16 Earth days**, whereas denser air lower down (5 mbar) takes **~215 days**—a vertical contrast that grey models cannot capture. Including photochemical haze brings the 0.1 mbar relaxation time and cooling rate onto the published low-latitude benchmark; at 5 mbar the cooling rate for linear haze misses its pre-set floor (see *Model Verification*).

---

#### Figure 7. 1D Polar Column Architecture & 90-Day Darkness Bound (`figures/07_1d_column_radiative_schematic.png`)
*(Shown at the top of this README; generated by `generate_schematic_figure.py` directly from the 100 mbar February 2012 atmosphere and cached 8-gas columns.)*

**How to read this plot:** **Panel (a)** illustrates the 50 log-pressure layers stretching from the cold **100 mbar (~70 K, ~47 km) tropopause floor** up to **10⁻³ mbar (~485 km)**, highlighting the **300 km cloud level (0.055 mbar, 169.5 K initial temperature)**, internal layer-to-layer IR exchange, and outgoing thermal IR across 75 × 20 cm⁻¹ HITRAN bins (10–1510 cm⁻¹). **Panel (b)** plots the exact 90-day temperature evolution at geometric 300 km under zero insolation and zero subsidence across the four tuned polar haze cases (`flat ×0.1` to `linear ×1`, shaded cyan envelope) with 8 gases. Vertical dashed lines mark **Day 49** (8 April 2012, earliest possible ISS detection, Hanson et al. 2025; the first unambiguous detection is 6 May, day 77) and **Day 90** (19 May 2012); the green band marks equilibrium HCN saturation for February HCN (111.6–115.1 K), and the dotted line marks the frost point for enriched vortex HCN (10⁻⁵, ~125 K).

**What this means for Titan:** Even when all warming sources (sunlight and adiabatic subsidence) are switched off, fixed pre-cloud gases plus tuned polar haze leave the 300 km level **30–41 K too warm at day 49** and **21–34 K too warm at day 90**—showing that, in this column and with the gases included, baseline thermal-IR cooling alone does not form the 2012 cloud.

---

### Polar Pipeline Modules & Roadmap

| Module | Role |
| :--- | :--- |
| `polar_profiles.py` | Downloads (from VESPA, verified via SHA-256 checksums) and regrids 9 Cassini/CIRS south-polar epochs from **Mathé et al. (2020)** (*L*<sub>s</sub> = 1°–76°, 68°S–86°S) into `xarray.Dataset` objects, preserving detection and 2σ upper-limit flags. |
| `band_radiation.py` | Line-by-line HITRAN Voigt opacity (CH₄, C₂H₆, C₂H₂, HCN, CO₂, C₂H₄, C₄H₂, HC₃N + isotopologues) reduced to 20 cm⁻¹ layer-to-layer exchange matrices (Bézard et al. 2018), analytic Jacobian, relaxation times, linearly implicit Euler time stepping, and 1/*r*² hydrostatic altitude contraction. |
| `validate_band_radiation.py` | Low-latitude benchmark against **Bézard et al. (2018)** (Fig. 6). |
| `validate_polar_cooling.py`, `calibrate_haze.py`, `step1b_haze_2015.py` | Polar haze tuning against **Teanby et al. (2017)** (2010–2011) and independent test on March 2015 with observed **Vinatier et al. (2020)** haze. |
| `convergence.py`, `convergence_repeat.py` | 7-test numerical convergence suite at the 100 mbar lower boundary (`< 0.4 K` max shift). |
| `solar_heating.py`, `cloud_onset.py`, `check_feb2012.py`, `benzene_ice_check.py` | Spherical-geometry insolation, HCN & benzene laboratory saturation curves (**Hudson 2022, 2023**; **Yu 2023**; **Dubois 2021**), and static Feb 2012 checks. |
| `step3_build.py`, `step3_darkness.py`, `step3_cheap.py`, `step3_ice_layer.py` | 8-gas opacity build, 90-day 8-gas darkness test, altitude/frost-point/dynamics diagnostics, and extra-absorber bounding test. |
| `step4_run.py`, `step4_width.py`, `step4b_growth.py`, `provenance.py` | Step 4 verdict suite (`±1σ` gases, `86°S` composite, `C₄H₂`/`HC₃N` line-width check), observed 2012–2015 growth bounds, and content-hashed opacity caches. |
| `step5_scan.py`, `step5_map.py`, `step5_stress.py`, `step5_time_to_ice.py`, `step6_checklist.py`, `step6_200km.py`, `step6_geometry.py` | Gas-enrichment scan (Series A, Series B, `C15` = 2015 HCN, C₂H₂, C₂H₆ only, colder-start `C15 − 30 K`), extra-cooling map, cooling stress test (×1.5–2.4), days to ice (1,500-day runs), 2027 northern conditions checklist, 200 km readout, and 2027–28 viewing geometry. |
| `plot_style.py`, `generate_polar_figures.py`, `generate_schematic_figure.py` | Shared *PSJ / Icarus / Nature* publication style module and polar figure generators. |

| Phase | Status | Summary |
| :--- | :--- | :--- |
| **Phase A (Steps 0–2)** | **Done** | 51 unit tests passing; polar haze tuned; 7-test convergence passed (`< 0.4 K` at 100 mbar). |
| **Phase B (Steps 3, 1b)** | **Done** | 4 minor coolers added (`+1.4–2.6 K`); March 2015 benchmark **missed its pre-set pass mark** at 0.1 mbar (`0.57× / 0.79×`); Bézard 5 mbar cooling floor missed for linear haze. |
| **Phase C (Steps 4, 4b, 5)** | **Done** | Verdict `INSUFFICIENT` for the February 2012 gases (robust to cooling ×2.4); `C15` (2015 HCN, C₂H₆, C₂H₂ only) still `10–22 K` too warm at day 90 but sensitive to the cooling deficit (closes only for the thickest haze at ×2 or more); C₃H₄ not included (not a main factor at 300 km, see Limits). |
| **Phase D (Step 6 & Write-up)** | **In progress** | 2027 northern checklist table, 200 km readout, orbital insolation (about 8–9%) and 2027–28 viewing geometry done; IAU GA 2027 abstract (Rome); an optional C₃H₄-inclusive rerun and colder-start runs with rebuilt opacity before any preprint. |

---

## Part II: Foundational 1D Grey RCE Model & Interactive Explorer

Before building the line-by-line polar solver, `titan_RT.py` and `app.py` establish Titan's global-mean vertical thermal structure using the semi-analytical two-channel shortwave + grey thermal-IR formalism of **Robinson & Catling (2012)**. All profiles, fluxes, and heating rates are packaged as labeled `xarray.Dataset` objects.

> **Interactive Web Explorer (`app.py`):** Launch the included **Streamlit + Plotly** web app (`streamlit run app.py` or `py -m streamlit run app.py` on Windows) to adjust model parameters within literature bounds, switch between presets, compare live profiles against Huygens HASI, and export CSVs.

![Titan 1D RCE Diagnostics](titan_rt_diagnostics.png)

### Grey Model Equations
- **Grey thermal-IR optical depth** (diffusivity factor *D* = 1.66):

```math
\tau(p) = \tau_0 \left(\frac{p}{p_0}\right)^n, \qquad n = \frac{4}{3}
```

- **Two-channel shortwave attenuation** (*F*<sub>abs</sub> = ¼ *S*<sub>Titan</sub>(1 − *A*), split between upper haze *F*₁ = *f*₁*F*<sub>abs</sub> and deep window *F*₂ = (1 − *f*₁)*F*<sub>abs</sub>):

```math
F_{\text{SW}}(\tau) = F_1 e^{-k_1 \tau} + F_2 e^{-k_2 \tau}
```

- **Radiative–convective matching & gravity:** Solved numerically (`scipy.optimize.brentq`) with moist convective scaling β = α(*R*<sub>spec</sub> / *c*<sub>p</sub>), α = 0.77, and spherical gravity decline *g*(*z*) = *g*<sub>0</sub>[*R*<sub>Titan</sub> / (*R*<sub>Titan</sub> + *z*)]².

### Benchmark Reproduction (`titan_RT.py`)

| Quantity | This Model | Reference | Notes |
| :--- | :---: | :---: | :--- |
| Absorbed solar flux *F*<sub>abs</sub> | 2.60 W m⁻² | 2.6 W m⁻² (R&C 2012) | *T*<sub>eff</sub> = 82.29 K |
| Surface temperature *T*<sub>surf</sub> | 94.00 K | 94 K (R&C 2012); 93.65 K (HASI) | Fitted benchmark input in R&C 2012 |
| Radiative–convective boundary | 1.40 bar, τ<sub>rc</sub> = 4.83 | 1.4 bar, τ<sub>rc</sub> = 4.8 (R&C 2012) | Convectively stable above *p*<sub>rc</sub> |
| Tropopause (*T*, *p*, *z*) | 71.11 K, 60.7 mbar, 56.8 km | 70.43 K, 115 mbar, 44 km (HASI) | Temperature close; altitude offset |
| Sunlight reaching surface | 10.2% (0.38 W m⁻²) | ~10% (Huygens DISR) | Moving *f*₁ → 0 raises *T*<sub>surf</sub> by +17.0 K to 111.05 K |

*Key limitations that motivated Part I:* the grey model reproduces global-mean tropospheric structure (`RMSE = 4.70 K`) but approaches an isothermal top (176.9 K) with **no stratopause**, omits wavelength-dependent gas and haze bands, and its Panel C spectrum is purely schematic.

### Foundational Figures (`generate_figures.py`)

#### Figure 1. Greenhouse vs. Anti-Greenhouse Climate Map
![Greenhouse vs Anti-Greenhouse Regime](figures/01_greenhouse_antigreenhouse_regime.png)

**How to read this plot:** Maps equilibrium surface temperature (*T*<sub>surf</sub>) across two competing radiative properties at fixed Bond albedo (*A* = 0.304): grey thermal-IR optical depth τ₀ (greenhouse strength, horizontal) and upper-haze shortwave absorption fraction *f*₁ (anti-greenhouse strength, vertical). White lines are isotherms; the **dashed cyan curve** marks *T*<sub>eff</sub> = 82.3 K (where warming and cooling cancel). The yellow star marks the Robinson & Catling (2012) benchmark (94.0 K), and the vertical arrow shows the +17.0 K warming (to 111.0 K) when *f*₁ → 0 at fixed albedo and τ₀.

**What this means for Titan:** Titan's dense lower atmosphere traps outgoing infrared heat (**greenhouse warming**), while its upper photochemical haze absorbs sunlight before it reaches the ground (**anti-greenhouse cooling**). Present-day Titan (94 K) sits in the balance between the two.

---

#### Figure 2. Solar Deposition & Vertical Energy Budget
![Solar Deposition and Energy Budget](figures/02_solar_deposition_and_energy_budget.png)

**How to read this plot:** **Panel (a)** tracks downward solar flux (*F*<sub>SW</sub>, solid indigo) from 280 km to the surface, split into the upper-haze channel (rose, *F*₁) and deeper window channel (teal, *F*₂). **Panel (b)** compares upwelling (dashed rose) and downwelling (dotted teal) thermal-IR fluxes, whose net difference (solid indigo) balances solar flux (dash-dot gold) everywhere above the **radiative–convective boundary** (1.40 bar, ~1.4 km), below which convection (purple wedge) carries heat upward.

**What this means for Titan:** Roughly 58% of absorbed sunlight is deposited in the stratospheric haze above ~60 km, leaving only ~10% of incident sunlight to reach the surface. Convection is therefore confined to a shallow near-surface layer below ~1.4 km.

---

#### Figure 3. Stratospheric Inversion Sweep & Huygens HASI Residuals
![Thermal Structure and HASI Residuals](figures/03_thermal_structure_and_hasi_residuals.png)

**How to read this plot:** **Panel (a)** sweeps the upper-haze solar absorption fraction *f*₁ from 0.00 (light cyan) to 0.75 (rose), with the thick indigo curve showing the Robinson & Catling (2012) benchmark (*f*₁ = 0.58) and open circles showing Huygens HASI (10°S). **Panel (b)** plots Δ*T* = *T*<sub>RCE</sub> − *T*<sub>HASI</sub> (red = model warmer, blue = model colder).

**What this means for Titan:** Temperature falls through the troposphere to ~70 K at 44 km, then inverts and warms to ~186 K because photochemical haze absorbs sunlight directly in the stratosphere. The grey benchmark achieves `RMSE = 4.70 K` overall but cannot reproduce the real stratopause peak near 250 km.

---

#### Figure 4. Optical Depth Hierarchy & Radiative Weighting Functions
![Optical Depth and Weighting Functions](figures/04_optical_depth_and_weighting_functions.png)

**How to read this plot:** **Panel (a)** compares effective optical depth τ<sub>eff</sub>(*p*) for the upper-haze solar channel (rose), grey thermal IR (indigo), and deep solar window (teal), with filled circles marking unit optical depth (τ<sub>eff</sub> = 1). **Panel (b)** plots the normalized weighting functions −*d*(exp(−τ<sub>eff</sub>))/*d*(ln *p*), showing where each channel deposits or emits energy.

**What this means for Titan:** Because the upper haze becomes opaque to sunlight much higher (~94 km) than the thermal-IR photosphere (~31 km), while a deeper window transmits ~10% of sunlight near the surface (~1 km), Titan maintains both a warm stratosphere and a greenhouse-warmed surface.

---

## Installation & Usage

### Prerequisites
Python 3.10+ with the packages in `requirements.txt`:
```bash
pip install -r requirements.txt
```

### Run the Grey RCE Model & Interactive Web App
```bash
python titan_RT.py
python generate_figures.py
streamlit run app.py        # or: py -m streamlit run app.py on Windows
```

### Run the Line-by-Line Polar Pipeline & Tests
```bash
# 1. Fetch Cassini/CIRS polar profiles once (cached in data/mathe2020/)
python polar_profiles.py --fetch

# 2. Regenerate polar figures and benchmarks
python generate_polar_figures.py
python validate_band_radiation.py
python generate_schematic_figure.py

# 3. Run haze tuning, convergence, darkness bound, enrichment scan, stress test and 2027 checklist
#    (scripts create notes/ themselves; it is git-ignored. Opacity builds take 15-70 min each; later steps reuse the caches in data/.)
python -u calibrate_haze.py
python -u step1b_haze_2015.py 4          # 4 gases (or 8); needs data/vinatier2020/ (Vinatier et al. 2020 haze retrieval, 81S, 17 Mar 2015); there is no download script for it yet
python -u convergence_repeat.py
python -u darkness_preview.py            # 4-gas columns; step3_build.py and step3_darkness.py need its output
python -u step3_build.py
python -u step3_darkness.py
python -u step4_run.py base4 gas_plus gas_minus s86
python -u step5_scan.py A3 A10 A30 A100 A300 B36 B300 C15 C15cold30
python -u step5_map.py
python -u step5_stress.py
python -u step5_time_to_ice.py
python -u step6_200km.py
python -u step6_checklist.py             # needs the C15cold30 result above
python -u step6_geometry.py

# 4. Run the unit test suite (51 tests; the ones that need the Cassini profile files skip until `python polar_profiles.py --fetch` has run; an independent fresh-clone run reported 45 of 51 running)
python -m unittest discover tests -v
```

---

## References

- **Anderson, C. M., & Samuelson, R. E. (2011).** Titan's aerosol and stratospheric ice opacities between 18 and 500 μm: Vertical and spectral characteristics from Cassini CIRS. *Icarus*, 212(2), 762–778.
- **Bézard, B., Vinatier, S., & Achterberg, R. K. (2018).** Seasonal radiative modeling of Titan's stratospheric temperatures at low latitudes. *Icarus*, 302, 437–450. https://doi.org/10.1016/j.icarus.2017.11.034
- **Creecy, E. C., et al. (2021).** Seasonal Variations of Titan's Brightness. *Geophysical Research Letters*, 48(23), e2021GL095356. https://doi.org/10.1029/2021GL095356
- **de Batz de Trenquelléon, B., Rannou, P., Lebonnois, S., & Vinatier, S. (2025).** Origin, evolution, and fate of Titan's polar clouds. *Nature Communications*. https://doi.org/10.1038/s41467-025-66955-7
- **de Kok, R. J., Teanby, N. A., Maltagliati, L., Irwin, P. G. J., & Vinatier, S. (2014).** HCN ice in Titan's high-altitude southern polar cloud. *Nature*, 514, 65–67. https://doi.org/10.1038/nature13789
- **Dubois, D., et al. (2021).** Investigating the Condensation of Benzene (C₆H₆) in Titan's South Polar Cloud System. *The Planetary Science Journal*, 2(4), 121.
- **Fulchignoni, M., et al. (2005).** In situ measurements of the physical characteristics of Titan's environment. *Nature*, 438, 785–791. https://doi.org/10.1038/nature04314
- **Gordon, I. E., et al. (2022).** The HITRAN2020 molecular spectroscopic database. *JQSRT*, 277, 107949.
- **Hanson, L. E., Waugh, D., Barth, E., & Anderson, C. M. (2023).** Investigation of Titan's South Polar HCN Cloud during Southern Fall Using Microphysical Modeling. *The Planetary Science Journal*, 4, 237. https://doi.org/10.3847/PSJ/ad0837
- **Hanson, L. E., French, R. S., Waugh, D. W., Barth, E. L., & Anderson, C. M. (2025).** The Evolution of Titan's Cold South Polar Cloud. *Geophysical Research Letters*, e2024GL113415. https://doi.org/10.1029/2024gl113415
- **Hudson, R. L., Yarnall, Y. Y., & Gerakines, P. A. (2022).** Benzene Vapor Pressures at Titan Temperatures: First Microbalance Results. *The Planetary Science Journal*, 3(5), 120. https://doi.org/10.3847/PSJ/ac67a5
- **Hudson, R. L., & Gerakines, P. A. (2023).** Infrared Spectra and Vapor Pressures of Crystalline C₂N₂, with Comparisons to Crystalline HCN. *The Planetary Science Journal*, 4, 205.
- **Mathé, C., et al. (2020).** Seasonal changes in the middle atmosphere of Titan from Cassini/CIRS observations: Temperature and trace species abundance profiles from 2004 to 2017. *Icarus*, 344, 113547. https://doi.org/10.1016/j.icarus.2019.113547
- **McKay, C. P., Pollack, J. B., & Courtin, R. (1991).** The Greenhouse and Antigreenhouse Effects on Titan. *Science*, 253(5024), 1118–1121. https://doi.org/10.1126/science.11538492
- **Robinson, T. D., & Catling, D. C. (2012).** An Analytic Radiative-Convective Model for Planetary Atmospheres. *The Astrophysical Journal*, 757(1), 104. https://doi.org/10.1088/0004-637X/757/1/104
- **Teanby, N. A., et al. (2017).** The formation and evolution of Titan's winter polar vortex. *Nature Communications*, 8, 1586. https://doi.org/10.1038/s41467-017-01839-z
- **Vinatier, S., et al. (2010).** Analysis of Cassini/CIRS limb spectra of Titan acquired during the nominal mission I. *Icarus*, 205(2), 559–570. https://doi.org/10.1016/j.icarus.2009.08.013
- **Vinatier, S., et al. (2015).** Seasonal variations in Titan's middle atmosphere during the northern spring derived from Cassini/CIRS observations. *Icarus*, 250, 95–115. https://doi.org/10.1016/j.icarus.2014.11.019
- **Vinatier, S., Mathé, C., Bézard, B., Vatant d'Ollone, J., & Lebonnois, S. (2020).** Temperature and chemical species distributions in the middle atmosphere observed during Titan's late northern spring to early summer. *Astronomy & Astrophysics*, 641, A116. https://doi.org/10.1051/0004-6361/202038411
- **West, R. A., et al. (2016).** Cassini Imaging Science Subsystem observations of Titan's south polar cloud. *Icarus*, 270, 399–408. https://doi.org/10.1016/j.icarus.2014.11.038
- **Yu, X., et al. (2023).** Material Properties of Organic Liquids, Ices, and Hazes on Titan. *The Astrophysical Journal Supplement Series*, 266(2), 30. https://doi.org/10.3847/1538-4365/acc6cf

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
