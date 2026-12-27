# Radiative Bounds on Titan's High-Altitude Polar Clouds

This repository investigates a central puzzle in Titan's seasonal climate: **what cooled Titan's south polar stratopause (~300 km) from ~170 K to hydrogen cyanide (HCN) ice condensation within months in early 2012—and what does that bound imply for the northern autumn cloud expected after the 2025 equinox?**

The project is organized as a **two-stage progression**, moving from a foundational global-mean model to a spectrally resolved line-by-line polar radiative-transfer investigation:

1. **Stage 1 — Foundational 1D Grey Climate Model (`titan_RT.py`, `app.py`, Figs. 1–4):** Reproduces the classic two-channel shortwave + grey thermal-IR benchmark of **Robinson & Catling (2012)** against **Huygens HASI** observations (with an interactive **Streamlit + Plotly** web app). *Why it leads to Stage 2:* a grey model captures Titan's greenhouse/anti-greenhouse balance (`RMSE = 4.70 K`), but lumping all infrared wavelengths together misses the stratopause and cannot capture stratospheric radiative cooling timescales—showing why line-by-line spectroscopy is required to study a 49–90 day polar freeze.
2. **Stage 2 — 1D Line-by-Line Polar Radiative Transfer (`band_radiation.py`, Steps 1–6, Figs. 5–7):** Computes HITRAN line-by-line thermal-IR exchange matrices across 75 spectral bins (20 cm⁻¹, 10–1510 cm⁻¹) for eight gases plus photochemical haze, benchmarked against **Bézard et al. (2018)** and **Teanby et al. (2017)**, coupled with Cassini/CIRS south-polar limb retrievals (**Vinatier et al. 2015, 2020**; **Mathé et al. 2020**) and modern laboratory vapor-pressure curves (**Hudson & Gerakines 2023**; **Yu et al. 2023**; **Hudson et al. 2022**).

![1D Polar Column Radiative Bound](figures/07_1d_column_radiative_schematic.png)

---

## The Science Question & Literature Context

In **April–May 2012** (early southern autumn), Cassini discovered a massive **HCN ice cloud** near **300 km** altitude over Titan's south pole (**de Kok et al. 2014**; **West et al. 2016**). Just 49 days earlier, on **19 February 2012**, the closest Cassini/CIRS limb retrieval (81.5°S) measured ~170 K at 300 km (**Vinatier et al. 2015**)—roughly 55 K too warm for February's HCN mixing ratio (~1.8 × 10⁻⁷) to freeze.

Because Saturn takes 29.5 Earth years to orbit the Sun, Titan's **north pole** is now entering the same early-autumn season following the 2025 equinox. Current literature highlights a sharp radiative and microphysical tension:
- **de Batz de Trenquelléon et al. (2025, *Nat. Commun.*)** reproduce the 2012 southern cloud in the 3D Titan PCM (radiating with four gases: CH₄, C₂H₆, C₂H₂, HCN) and predict the northern counterpart beginning in **2027**, triggered by cooling lower down (~200 km) and benzene (C₆H₆) nucleating first to seed HCN near ~130 K.
- **Teanby et al. (2017, *Nat. Commun.*)** showed that polar subsidence enriches short-lived trace gases in the winter vortex, boosting mesospheric infrared cooling while simultaneously warming the column adiabatically.
- **Hanson et al. (2023, *PSJ*)** found that reproducing the observed particle sizes and number densities of the 2012 cloud with pure HCN microphysics requires **97–110 K**—substantially colder than equilibrium saturation (~125 K).

### Why a 1D Line-by-Line Column Model?
In a 3D global climate model, winds, adiabatic subsidence warming, gas advection, haze transport, and coarse band radiation are tightly coupled—making it difficult to isolate how much cooling thermal infrared emission can actually supply on its own.

Because descending polar air (**polar subsidence**) drives **adiabatic warming** and the 300 km level at 81.5°S remained illuminated above Titan's geometric shadow through May 2012, **a 1D line-by-line radiative column with zero insolation and zero subsidence establishes a conservative lower bound on temperature**. If even this most cooling-favorable limit stays well above HCN saturation, baseline radiative cooling alone is ruled out under *any* realistic sunlight or subsidence.

---

## Part I: Line-by-Line Polar Radiative Transfer & 2012 Cloud Bounds

### Headline Findings (Steps 1–6)

Every test below starts from the 19 February 2012 Cassini/CIRS profile (169.5 K at 300 km, 100 mbar cold tropopause floor, trace gases condensed below 30 mbar, hydrostatic *z*(*p*, *t*) contraction tracked) with **zero insolation and zero subsidence**, evaluated against each run's own equilibrium HCN saturation temperature (Hudson 2023 / Yu 2023):

| Radiative Lever Tested | Shortfall at Day 49 (8 Apr) | Shortfall at Day 90 (19 May) | Physical Takeaway |
| :--- | :---: | :---: | :--- |
| **Fading sunlight alone** (`hindcast.py`, Scenario C) | — | Cools ≤ 6.5 K total | 300 km remained sunlit above Titan's shadow; fading sunlight is minor. |
| **4 baseline gases + tuned polar haze** (`darkness_preview.py`) | **31–43 K** | **22–37 K** | Even in total darkness, baseline radiation is far too weak (`0.4–1.1 K/day` extra cooling needed). |
| **8 gases (+ CO₂, C₂H₄, C₄H₂, HC₃N at 2015 high/UL)** (`step3_darkness.py`) | **30–41 K** | **21–34 K** | Four minor coolers add only **1.4–2.6 K**; shortfall holds across 250–325 km and `×1.5` cooling (`14–29 K` at day 90). |
| **HCN enrichment alone, up to ×300** (`step5_scan.py`, `B36`–`B300`) | **13–31 K** | **4–24 K** | HCN raises the frost point by ~10–15 K but adds almost no cooling; fails even at ×300. |
| **Uniform enrichment of HCN + C₂H₂ + C₂H₆** (`step5_scan.py`, Series A) | Closes at **×100–300** | Closes at **×44–85** | **Unphysical:** Cassini observed polar C₂H₂ growing only ~×2.7 and C₂H₆ ~×0.9–1.9 (not ×45–300). |
| **Measured March 2015 gases (`C15`) from day 0** (`step5_scan.py`) | **19–27 K** | **10–20 K** | Realistic polar enrichment cuts the gap mainly via the +11 K frost-point shift (only 2–4 K extra cooling); still needs **at least 0.24–0.41 K/day** extra cooling at day 90 (**0.66–0.84 K/day** at day 49). |
| **Measured 2015 gases (`C15`) at 200 km** (`step6_checklist.py`) | — | **9–14 K** | 200 km is 3–11 K closer to freezing than 300 km, but pure 1D radiation does not reach saturation there either. |
| **`C15` + 30 K colder initial vortex core** (`step5_scan.py`) | **0.6–5.8 K** | **−4.5 to +3.4 K** | Within ±3 K of closing at day 90, but requires ~133 K at 300 km on Feb 19 (~36 K colder than retrieved at 81.5°S). |

### Model Verification & Numerical Checks
- **Low-latitude validation (`validate_band_radiation.py`):** Reproduces **Bézard et al. (2018)** relaxation times (~16 d at 0.1 mbar, ~215 d at 5 mbar) and cooling rates (Fig. 6).
- **Polar haze tuning & March 2015 test (`calibrate_haze.py`, `step1b_haze_2015.py`):** Low-latitude `flat ×1` haze over-cooled **Teanby et al. (2017)** 2010–2011 polar rates at every epoch (1.60–1.93×). Tuning a 6-case smooth haze family constrains polar far-IR haze to ~0.1–0.55× low-latitude (3 of 6 cases consistent across all epochs; 4 of 6 at latitude-matched epochs). Testing on **March 2015** (`81.3°S` matched temperature + observed **Vinatier et al. 2020** haze, zero tuned knobs) yields **0.57× at 0.1 mbar** and **0.79× at 1.0 mbar** (within a factor of 2 of Teanby, and demonstrating that far-IR haze `< 600 cm⁻¹` drives ~90% of cooling at 116 K).
- **Numerical convergence (`convergence_repeat.py`):** Extending the lower boundary from 10 mbar (which imposed an artificial 132 K floor causing a −5.4 K bias) to the cold ~70 K tropopause at **100 mbar** passes all 7 convergence tests (`dt/2`, 8 angles, 10 cm⁻¹ bins, 10⁻⁴ mbar top, 300 mbar bottom, 100 layers, and rebuilt opacity across 6 builds) plus `< 30 mbar` condensation within **< 0.4 K** (largest shift +0.31 K).
- **Sensitivity checks (`step4_run.py`, `step4_width.py`, `benzene_ice_check.py`):** `C₄H₂`/`HC₃N` Lorentz line widths shift day-90 *T*(300 km) by **≤ 0.05 K** (Doppler-broadened at 300 km); `±1σ` gas retrieval uncertainties shift the gap by **±1–2 K**; benzene ice is thermodynamically impossible at 169.5 K (and at February's 2 × 10⁻¹⁰ upper limit requires 116–118 K).

### Implications for the 2027 Northern Autumn Onset (Step 6)
At the matched northern autumn season (*L*<sub>s</sub> = 210.6°, late 2027), Saturn's orbital eccentricity provides **+8.7% more sunlight** than in southern autumn (*L*<sub>s</sub> = 30.6°), slightly opposing early cooling. Because neither fixed gases nor observed 2015 enrichment close the 300 km gap by clear-sky radiation alone, the 2027–2028 transition motivates complementary observations matched to real telescope capabilities:
- **ALMA (sub-mm interferometry):** Resolves Titan's polar vortex spatially (`~0.02–0.10"`) and retrieves vertical **temperature (CO) and HCN / HC₃N profiles across 200–300 km** via pressure-broadened line wings—directly testing polar enrichment and temperature drop.
- **JWST NIRSpec & ground-based AO (Keck/VLT):** Track **3.21 μm HCN ice cloud onset** above the northern polar limb (a 300 km cloud projects ~224 km above Titan's geometric limb even when the northern surface tilts away from Earth after equinox).
- **JWST MIRI MRS:** Monitors disk-integrated mid-IR hydrocarbon and nitrile trends (`CH₄`, `C₂H₂`, `C₂H₆`, `HCN`, `C₆H₆`), motivating a future Titan orbiter with an infrared limb sounder capable of simultaneously resolving polar temperature, nonpolar hydrocarbons, and polar haze at ~40 km vertical resolution.

### Polar Pipeline Figures (`figures/`)

#### Figure 5. Cassini/CIRS South Polar Evolution (`figures/05_polar_profiles_cirs.png`)
![Cassini CIRS South Polar Profiles](figures/05_polar_profiles_cirs.png)

**How to read this plot:** Four vertical profiles of Titan's south polar middle atmosphere from 10 mbar (lower stratosphere) up to 10⁻⁵ mbar (upper mesosphere), generated by `generate_polar_figures.py` from **Mathé et al. (2020)**. Colors progress chronologically from **light cyan (Aug 2009, right after southern autumn equinox, *L*<sub>s</sub> = 1°)** through **teal (Sep 2011, *L*<sub>s</sub> = 25°)** and **medium blue (Mar 2015, *L*<sub>s</sub> = 66°)** to **deep indigo (Jan 2016, deep winter, *L*<sub>s</sub> = 76°)**, with shaded bands indicating 1σ retrieval uncertainties. **Panel (a)** shows temperature; **Panels (b)–(d)** show volume mixing ratios for HCN, acetylene (C₂H₂), and benzene (C₆H₆). In Panel (d), **left-pointing triangles** indicate 2σ upper limits (non-detections).

**What this means for Titan:** Between equinox and mid-winter, the polar middle stratosphere (0.1–10 mbar) cools from ~180 K down to ~115 K while **polar subsidence** (descending air) maintains a warm stratopause pocket near ~0.01 mbar through **adiabatic warming**. That same descending circulation transports photochemical trace gases down from high altitudes, enriching HCN, C₂H₂, and benzene by **10× to 1,000×** inside the polar vortex—raising the frost point of cloud-forming vapors and accelerating thermal-IR cooling.

---

#### Figure 6. Spectrally Resolved Cooling Benchmark Against Bézard et al. (2018) (`figures/06_band_radiation_validation.png`)
![Band Radiation Validation](figures/06_band_radiation_validation.png)

**How to read this plot:** A two-panel validation of our line-by-line thermal infrared model against **Bézard, Vinatier & Achterberg (2018)** at low latitudes (20°S, March 2007, Vinatier et al. 2010 profiles), from 20 mbar up to 0.01 mbar. **Panel (a)** shows **radiative relaxation time** (Earth days)—the characteristic timescale for a small temperature perturbation to decay by thermal-IR emission. **Panel (b)** shows the **thermal-IR cooling rate** (K s⁻¹). Curves step from **light cyan** (four baseline gases only: CH₄, C₂H₂, C₂H₆, HCN), to **teal** (gases + linear haze), to **deep indigo** (gases + flat mid-IR haze). **Open black circles** and **black horizontal bars** mark the Bézard et al. (2018) reference values.

**What this means for Titan:** Thin air in the upper stratosphere (0.1 mbar) adjusts to temperature perturbations in **~16 Earth days**, whereas denser air lower down (5 mbar) takes **~215 days**—a vertical contrast that grey models cannot capture. Including photochemical haze brings both relaxation times and cooling rates directly onto the published low-latitude benchmark before we apply the solver to the winter pole.

---

#### Figure 7. 1D Polar Column Architecture & 90-Day Darkness Bound (`figures/07_1d_column_radiative_schematic.png`)
*(Shown at the top of this README; generated by `generate_schematic_figure.py` directly from the 100 mbar February 2012 atmosphere and cached 8-gas columns.)*

**How to read this plot:** **Panel (a)** illustrates the 50 log-pressure layers stretching from the cold **100 mbar (~70 K, ~47 km) tropopause floor** up to **10⁻³ mbar (~485 km)**, highlighting the **300 km cloud level (0.055 mbar, 169.5 K initial temperature)**, internal layer-to-layer IR exchange, and outgoing thermal IR across 75 × 20 cm⁻¹ HITRAN bins (10–1510 cm⁻¹). **Panel (b)** plots the exact 90-day temperature evolution at geometric 300 km under zero insolation and zero subsidence across the four tuned polar haze cases (`flat ×0.1` to `linear ×1`, shaded cyan envelope) with 8 gases. Vertical dashed lines mark **Day 49** (8 April 2012, first Cassini ISS cloud detection) and **Day 90** (19 May 2012); the green band marks equilibrium HCN saturation for February HCN (111.6–115.1 K), and the dotted line marks the frost point for enriched vortex HCN (10⁻⁵, ~125 K).

**What this means for Titan:** Even when all warming sources (sunlight and adiabatic subsidence) are switched off, fixed pre-cloud gases plus tuned polar haze leave the 300 km level **30–41 K too warm at day 49** and **21–34 K too warm at day 90**—demonstrating that baseline thermal-IR cooling alone cannot form the 2012 cloud.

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
| `step5_scan.py`, `step5_map.py`, `step6_checklist.py` | Gas-enrichment scan (Series A, Series B, measured 2015 `C15`, colder-start `C15 − 30 K`), extra-cooling map, and 2027 northern conditions checklist. |
| `plot_style.py`, `generate_polar_figures.py`, `generate_schematic_figure.py` | Shared *PSJ / Icarus / Nature* publication style module and polar figure generators. |

| Phase | Status | Summary |
| :--- | :--- | :--- |
| **Phase A (Steps 0–2)** | **Done** | 51 unit tests passing; polar haze tuned; 7-test convergence passed (`< 0.4 K` at 100 mbar). |
| **Phase B (Steps 3, 1b)** | **Done** | 4 minor coolers added (`+1.4–2.6 K`); March 2015 test consistent within ×2 (`0.57× / 0.79×`). |
| **Phase C (Steps 4, 4b, 5)** | **Done** | Verdict `INSUFFICIENT` for fixed gases; measured 2015 `C15` still `10–20 K` short (`≥ 0.24–0.41 K/day`); `C15 − 30 K` reaches within ±3 K at day 90. |
| **Phase D (Step 6 & Write-up)** | **In progress** | 2027 northern checklist table + 200 km & orbital insolation (`+8.7%`) done; 2027–2028 Earth/JWST viewing geometry, IAU GA 2027 abstract (Rome), and preprint next. |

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

# 3. Run haze tuning, convergence, 8-gas darkness bound, enrichment scan, and 2027 checklist
python -u calibrate_haze.py
python -u convergence_repeat.py
python -u step3_build.py
python -u step3_darkness.py
python -u step4_run.py base4 gas_plus gas_minus s86
python -u step5_scan.py A3 A10 A30 A100 A300 B36 B300 C15
python -u step5_map.py
python -u step6_checklist.py

# 4. Run the unit test suite (51 tests)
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
