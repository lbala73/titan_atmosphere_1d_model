# Titan 1D Atmospheric Radiative Transfer Models

This repository contains two complementary 1D radiative-transfer models of Titan's atmosphere:

1. **Global-Mean 1D Grey Radiative-Convective Equilibrium (RCE) Model** (`titan_RT.py`, `app.py`, `generate_figures.py`): Reproduces the analytic two-channel shortwave + grey thermal-IR benchmark of **Robinson & Catling (2012)** with Huygens HASI residual diagnostics, publication-style explanatory figures, and an interactive **Streamlit + Plotly** web explorer.
2. **Spectrally Resolved Middle-Atmosphere Radiative Transfer & Polar Cloud Attribution** (`polar_profiles.py`, `band_radiation.py`, `solar_heating.py`, `cloud_onset.py`, `validate_band_radiation.py`, `validate_polar_cooling.py`, `calibrate_haze.py`, `convergence.py`, `convergence_repeat.py`, `darkness_preview.py`, `cooling_x15.py`, `hindcast.py`, `levers.py`): Computes HITRAN line-by-line layer-to-layer thermal exchange matrices in 20 cm⁻¹ bins benchmarked against **Bézard et al. (2018)** and calibrated against **Teanby et al. (2017)**, couples them with Cassini/CIRS south-polar limb retrievals (**Mathé et al. 2020**; **Vinatier et al. 2015, 2020**), spherical-geometry insolation, and laboratory ice vapor-pressure curves (**Hudson & Gerakines 2023**; **Yu et al. 2023**; **Hudson et al. 2022**) to test what cooled Titan's south pole before the April–May 2012 HCN ice cloud and build an observational checklist for the northern autumn cloud predicted for 2027 (**de Batz de Trenquelléon et al. 2025**).

All vertical profiles, fluxes, heating rates, and spectral outputs are packaged as labeled `xarray.Dataset` objects.

> **Interactive Explorer (`app.py`):** Want to explore Titan's thermal structure, heating rates, energy fluxes, and schematic spectrum interactively? Launch the included **Streamlit + Plotly web app** (`streamlit run app.py` or `py -m streamlit run app.py` on Windows) to adjust model parameters within literature bounds, switch between presets, inspect live diagnostics, and export profiles as CSV. See [Interactive Web App](#interactive-web-app) below.

![Titan 1D RCE Diagnostics](titan_rt_diagnostics.png)

---

## Scientific Overview

### 1. Radiative-Convective Equilibrium Solver (Panel A)
The vertical temperature-pressure structure *T*(*p*) is computed using the semi-analytical two-channel shortwave + grey thermal-IR formalism of Robinson & Catling (2012):

- **Grey thermal IR optical depth**: parameterized as a power law in pressure with two-stream diffusivity factor *D* = 1.66:

```math
\tau(p) = \tau_0 \left(\frac{p}{p_0}\right)^n, \qquad n = \frac{4}{3}
```

- **Two-channel shortwave attenuation**: absorbed global-mean solar flux *F*<sub>abs</sub> = ¼ *S*<sub>Titan</sub>(1 − *A*) is split between an upper-atmosphere haze channel (*F*<sub>1</sub> = *f*<sub>1</sub> *F*<sub>abs</sub>, opacity ratio *k*<sub>1</sub>) and a deeper tropospheric channel (*F*<sub>2</sub> = (1 − *f*<sub>1</sub>) *F*<sub>abs</sub>, opacity ratio *k*<sub>2</sub>):

```math
F_{\text{SW}}(\tau) = F_1 e^{-k_1 \tau} + F_2 e^{-k_2 \tau}
```

- **Radiative-convective matching**: the radiative-convective boundary (τ<sub>rc</sub>, *p*<sub>rc</sub>) is solved numerically (`scipy.optimize.brentq`) by matching the analytic upwelling thermal flux in the radiative zone to the analytic convective-adiabat flux (Robinson & Catling 2012, Eq. 13) with moist convective scaling β = α(*R*<sub>spec</sub> / *c*<sub>p</sub>), α = 0.77.
- **Altitude integration**: hydrostatic equilibrium is integrated upward from *z* = 0 at *p*<sub>0</sub> accounting for Titan's spherical gravity decline *g*(*z*) = *g*<sub>0</sub> [*R*<sub>Titan</sub> / (*R*<sub>Titan</sub> + *z*)]².

### 2. Two-Stream Fluxes & Heating Rates (Panel B)
An exact linear-in-τ two-stream thermal IR solver computes *F*<sub>LW</sub><sup>+</sup>(τ) and *F*<sub>LW</sub><sup>−</sup>(τ) on any temperature profile, yielding shortwave heating (*Q*<sub>SW</sub>), longwave cooling (*Q*<sub>LW</sub>), and net radiative heating rates (*Q*<sub>net</sub>) in K / Earth day for both the RCE profile and the observed Huygens HASI profile (Fulchignoni et al. 2005).

### 3. Schematic Hand-Tuned Thermal Spectrum (Panel C)
Panel C computes a brightness temperature spectrum *T*<sub>B</sub>(ν̃) across 50–1500 cm⁻¹ (θ<sub>e</sub> = 20°) using hand-tuned Gaussian opacity envelopes and schematic vertical weighting curves to show approximate positions of major Titan spectral features (N₂–N₂ and H₂–N₂ CIA, the 19 μm window, HCN/C₂H₂, C₂H₆, and CH₄ ν₄). **This panel is illustrative only and is not a physical radiative transfer prediction** (see [Model Limitations](#model-limitations--caveats) below).

---

## Explanatory Science Figures (`figures/`)

To illustrate the underlying radiative-transfer physics for visitors, [generate_figures.py](generate_figures.py) generates four publication-style diagnostic figures in `figures/`:

### 1. Greenhouse vs. Anti-Greenhouse Climate Map
![Greenhouse vs Anti-Greenhouse Regime](figures/01_greenhouse_antigreenhouse_regime.png)

**How to read this plot:** This is a 2D map of equilibrium surface temperature (*T*<sub>surf</sub>) as you vary two competing atmospheric properties at once, holding Titan's overall reflectivity (Bond albedo *A* = 0.304) fixed:
- **Horizontal axis (τ₀, greenhouse strength):** How opaque the atmosphere is to outgoing infrared heat—moving right traps more heat near the ground.
- **Vertical axis (*f*₁, anti-greenhouse strength):** What fraction of absorbed sunlight is intercepted high up in the stratospheric haze instead of passing down toward the surface—moving up blocks more sunlight from the ground.
- **Colors & white contours:** Color shows surface temperature from cold dark purple (~72 K) to warm peach-yellow (~126 K), and the white lines are constant-temperature contours (isotherms). The **dashed blue curve** marks *T*<sub>eff</sub> = 82.3 K, where warming and cooling exactly cancel out; everything above-left of it is colder than a bare rock, and everything below-right is warmer.
- **Yellow star & green arrow:** The star marks present-day Titan (τ₀ = 5.3, *f*₁ = 0.58, *T*<sub>surf</sub> = 94.0 K). The green vertical arrow shows what happens if you move all that upper-haze sunlight down into the lower atmosphere (*f*₁ → 0) while keeping everything else fixed.

**What this means for Titan:** If Titan were a bare rock with the same reflectivity, its surface would sit at 82.3 K (*T*<sub>eff</sub>). Titan's dense lower atmosphere traps outgoing infrared heat like a blanket (**greenhouse warming**), while its high-altitude orange smog blocks incoming sunlight before it reaches the ground (**anti-greenhouse cooling**). Present-day Titan (94 K, yellow star) sits in the tug-of-war between these two effects—if the upper haze stopped absorbing sunlight while the rest of the atmosphere stayed the same, the surface would jump by +17 K to 111 K.

---

### 2. Solar Deposition & Vertical Energy Budget
![Solar Deposition and Energy Budget](figures/02_solar_deposition_and_energy_budget.png)

**How to read this plot:** These two panels track how energy moves vertically through Titan's atmosphere from the top (280 km / 10⁻⁴ bar) down to the ground (0 km / 1.5 bar):
- **Panel A (Downward Solar Flux vs. Altitude):** The **solid red curve** shows total downward sunlight (*F*<sub>SW</sub>, in W m⁻²) remaining at each altitude—wherever the curve bends sharply to the left, sunlight is being absorbed by the air. The **orange shaded region** (*F*₁, opacity ratio *k*₁ = 120) is sunlight absorbed by the high-altitude haze; the **teal shaded region** (*F*₂, *k*₂ = 0.20) is the deeper window channel that carries sunlight toward the ground. The **dotted gray line** marks the tropopause (~44 km), and the **red dot** at 0 km marks the sunlight reaching the surface.
- **Panel B (Thermal IR & Convective Flux vs. Pressure):** The vertical axis is atmospheric pressure on a log scale (surface at the bottom, space at the top). The **dashed orange curve** (*F*<sub>LW</sub><sup>+</sup>) is upward infrared heat emitted by the surface and warm air; the **dotted blue curve** (*F*<sub>LW</sub><sup>−</sup>) is downward infrared heat radiated back toward the ground (the greenhouse blanket). Their difference—the **solid dark-blue curve** (*F*<sub>LW,net</sub>)—matches the **dash-dot orange solar curve** (*F*<sub>SW</sub>) everywhere in radiative equilibrium. Only below the **dashed purple line** (the radiative-convective boundary at 1.40 bar) does the **purple shaded wedge** (*F*<sub>conv</sub>) appear, showing where rising warm air must help carry heat upward.

**What this means for Titan:** Most of the sunlight Titan absorbs never makes it to the ground: about 58% is soaked up by the stratospheric haze above ~60 km (left panel), leaving only ~10% of incident sunlight to reach the surface—about as dim as twilight on Earth, matching what the Huygens lander measured. Because so little sunlight warms the ground directly, vigorous rising-air **convection** only happens in a thin layer right next to the surface (below ~1.4 km, right panel); almost the entire atmosphere above that is governed by radiation alone.

---

### 3. Stratospheric Inversion Sweep & Huygens HASI Residuals
![Thermal Structure and HASI Residuals](figures/03_thermal_structure_and_hasi_residuals.png)

**How to read this plot:** This figure shows how temperature changes with height (pressure on the left, altitude in km on the far right) and tests the model against real spacecraft data:
- **Panel A (Temperature vs. Pressure):** Background shading separates Titan's atmospheric layers: the cool **troposphere** (light blue, bottom), the warming **stratosphere** (peach, middle), and the **lower mesosphere** above the stratopause (lavender, top). The **colored curves** sweep the haze solar-absorption fraction *f*₁ from 0.00 (purple, no upper-haze sunlight) up to 0.75 (yellow, strong haze absorption), with the **thick red curve** highlighting the Robinson & Catling (2012) benchmark (*f*₁ = 0.58). The **black line with white circles** is the actual temperature profile measured by the Huygens probe (HASI) during its 2005 descent.
- **Panel B (Model − Huygens Residuals):** Each circle shows the temperature difference Δ*T* = *T*<sub>RCE</sub> − *T*<sub>HASI</sub> at the Huygens measurement levels, anchored to the vertical zero line. **Red stems/dots** (to the right) mean the model is warmer than Huygens; **blue stems/dots** (to the left) mean the model is colder. The inset box summarizes the root-mean-square error (RMSE) and average bias overall, in the troposphere, and in the stratosphere.

**What this means for Titan:** Normally, an atmosphere gets colder as you go higher—which is true in Titan's lower atmosphere up to the cold tropopause (~70 K at 44 km). Above that, Titan's temperature **reverses and heats up to ~186 K** because the haze absorbs sunlight directly in the stratosphere. Sweeping the haze absorption fraction *f*₁ from 0 (purple) to 0.75 (yellow) shows this inversion appearing out of thin air. The right panel compares the benchmark model directly against the Huygens probe's descent measurements (`RMSE = 4.70 K`), highlighting where the simple 2-channel model works well and where it misses the real stratopause peak at 250 km.

---

### 4. Optical Depth Hierarchy & Radiative Weighting Functions
![Optical Depth and Weighting Functions](figures/04_optical_depth_and_weighting_functions.png)

**How to read this plot:** This figure reveals the core radiative-transfer mechanism behind Titan's climate by comparing *where* the atmosphere becomes opaque to sunlight versus infrared heat:
- **Panel A (Effective Optical Depth vs. Pressure):** Both axes are logarithmic. Optical depth (τ<sub>eff</sub>) measures how much light is blocked from space down to a given pressure: τ<sub>eff</sub> ≪ 1 means transparent, τ<sub>eff</sub> ≫ 1 means opaque, and the **vertical dashed line** (τ<sub>eff</sub> = 1) marks the characteristic altitude where most absorption or emission occurs. The three diagonal lines compare the **upper-haze solar channel** (orange, *k*₁τ), the **thermal infrared channel** (dark blue, *D*τ), and the **deep-window solar channel** (teal, *k*₂τ). The three circled dots mark where each channel crosses τ<sub>eff</sub> = 1.
- **Panel B (Normalized Weighting Functions):** Each bell-shaped shaded curve plots −*d*(exp(−τ<sub>eff</sub>))/*d*(ln *p*) (normalized to peak at 1), which shows the exact vertical layer where each channel deposits or emits its energy: **orange** for upper-haze solar heating (peaking at ~94 km), **dark blue** for outgoing thermal IR escaping to space (the IR photosphere at ~31 km), and **teal** for deep solar heating reaching near the ground (~1 km).

**What this means for Titan:** Optical depth (τ) measures how opaque the air is to light—once τ ≈ 1, most of that light has been absorbed or emitted. On Titan, the upper haze becomes opaque to sunlight very high up (~94 km, orange), thermal infrared heat escapes to space much lower down (~31 km, dark blue), and a second solar window lets some sunlight reach almost to the ground (~1 km, teal). That vertical separation—**sunlight absorbed high up, heat trapped lower down**—is the exact physical reason Titan has both a warm stratosphere and a greenhouse-warmed surface.

To regenerate all four figures locally:
```bash
python generate_figures.py
```

---

## Benchmark Reproduction & Sensitivity Results

Default parameters reproduce the **Robinson & Catling (2012)** Titan benchmark (`p0_bar = 1.50`, `tau0 = 5.30`, `k1_haze = 120.0`, `k2_trop = 0.20`, `f1_haze = 1.5 / 2.6`, `bond_albedo = 0.30435` giving *F*<sub>abs</sub> = 2.60 W m⁻², `eps_surf = 1.0`):

| Quantity | This Model | Reference | Notes |
| :--- | :---: | :---: | :--- |
| Absorbed solar flux *F*<sub>abs</sub> | 2.60 W m⁻² | 2.6 W m⁻² (R&C 2012) | *T*<sub>eff</sub> = 82.29 K |
| Surface temperature *T*<sub>surf</sub> | 94.00 K | 94 K (R&C 2012); 93.65 K (HASI) | 94 K is a **fitted input** in R&C 2012, not an independent prediction |
| Radiative-convective boundary | 1.40 bar, τ<sub>rc</sub> = 4.83 | 1.4 bar, τ<sub>rc</sub> = 4.8 (R&C 2012) | Convectively stable everywhere above *p*<sub>rc</sub> |
| Tropopause (*T*, *p*, *z*) | 71.11 K, 60.7 mbar, 56.8 km | 70.43 K, 115 mbar, 44 km (HASI) | Temperature is close; altitude/pressure is offset |
| Sunlight reaching surface | 10.2% (0.38 W m⁻²) | ~10% (observed) | Consistent with Huygens DISR |

### Single-Variable Sensitivity Experiments
Each sensitivity test varies one parameter at a time from the R&C benchmark:

1. **Haze shortwave channel redistributed to lower channel (`f1_haze = 0.0`, fixed albedo and τ₀)**:
   - Moves the 1.5 W m⁻² upper-atmosphere haze channel into the lower-atmosphere channel while keeping total absorbed solar flux (2.60 W m⁻²) and grey thermal opacity unchanged.
   - Surface sunlight increases from 10.2% to 24.1%, and surface temperature increases to **111.05 K (Δ*T* = +17.0 K)**.
2. **Cassini-era Bond albedo (`bond_albedo = 0.265`, Creecy et al. 2021, unrefitted opacities)**:
   - Holding R&C's optical depths fixed raises surface temperature to **95.31 K (Δ*T* = +1.3 K)**. A self-consistent Cassini-albedo model would require refitting the opacity parameters.

---

## Model Limitations & Caveats

This is a simplified 1D grey model designed for physical insight and reproduction of an analytic benchmark. Important limitations include:

1. **Fitted benchmark, not an ab initio prediction**: Robinson & Catling (2012) prescribed *T*<sub>surf</sub> = 94 K and selected optical depth parameters to fit observations. Recovering 94.00 K confirms numerical reproduction of their fit rather than independent validation against Huygens.
2. **Grey thermal IR and two-channel shortwave approximation**: The RCE solver does not resolve wavelength-dependent gas absorption, collision-induced absorption (CIA), or haze microphysics; all thermal opacity is represented by a single grey power law τ(*p*) = τ₀ (*p*/*p*₀)<sup>4/3</sup>.
3. **Tropopause position and missing stratopause**: Although the model tropopause temperature (71.1 K) is near the observed value (70.4 K), it forms too high (60.7 mbar, 56.8 km vs. observed 115 mbar, 44 km). At the top of the grid, the two-channel grey solution approaches an isothermal limit (176.9 K) and **does not produce a stratopause** (observed ~186 K near 250 km).
4. **Interpretation of heating rates (Panel B)**: Near-zero *Q*<sub>net</sub> above the radiative-convective boundary is built into the equilibrium solution and serves only as an internal numerical consistency check. The Huygens *Q*<sub>net</sub> curve evaluates the observed temperature profile through the model's grey opacities and should not be interpreted as a measurement of Titan's actual radiative imbalance.
5. **Plane-parallel geometry**: Two-stream fluxes assume flat, plane-parallel atmospheric layers. Because Titan's atmosphere is vertically extended relative to its radius (*R*<sub>Titan</sub> = 2574.7 km), the choice of reference radius matters when comparing modeled fluxes with observed global energy budgets.
6. **Interpretation of the no-haze sensitivity test**: Setting `f1_haze = 0.0` at fixed albedo redistributes 1.5 W m⁻² of sunlight into the lower channel rather than removing absorption altogether or modifying thermal IR opacity. The resulting +17.0 K warming is conditional on that assumption and is not directly equivalent to McKay et al.'s (1991) 9 K anti-greenhouse metric.
7. **Panel C is schematic and does not conserve energy**:
   - Its opacities are hand-tuned Gaussian envelopes and schematic vertical weighting curves rather than physical cross-sections or gas abundance profiles.
   - Its outgoing bolometric flux exceeds the grey model's absorbed solar flux by ~50% (~3.71 W m⁻² over 50–1500 cm⁻¹ via the diffusivity approximation, vs. *F*<sub>abs</sub> = 2.60 W m⁻²).
   - Labeled features mark where schematic bands were placed and cannot independently identify or confirm spectral features.
   - For publication or quantitative spectral modeling, Panel C should be omitted or replaced with a correlated-*k* / line-by-line radiative transfer code using real opacity tables, gas VMR profiles, bolometric flux checks, and comparison against Cassini CIRS / JWST MIRI observations.
8. **Optional `petitRADTRANS` function**: `compute_highres_spectrum_petitradtrans()` is included only as an **unverified template**; `calculate_flux()` returns disk-integrated flux rather than brightness temperature at θ<sub>e</sub> = 20°, and continuum pair names should be verified against your installed `petitRADTRANS` version.

---

## Spectrally Resolved Polar Radiative Transfer & 2012 HCN Cloud Attribution

Moving beyond the global-mean grey approximation, the repository includes a spectrally resolved thermal infrared model and Cassini/CIRS polar analysis pipeline designed to answer a focused radiative-transfer question:

> **Can thermal infrared cooling by the baseline gases and calibrated photochemical haze observed over Titan's south pole cool 300 km (near the stratopause) from ~170 K to HCN saturation between 19 February and April–May 2012—and if not, how much additional minor-gas cooling or trace-gas enrichment is required, and what does that imply for northern autumn observations in 2027?**

### Scientific Context (2025–2026 Literature)
Recent 3D general circulation models (GCMs) disagree on the radiative and microphysical drivers of Titan's high-altitude polar clouds:
- **de Batz de Trenquelléon et al. (2025; *Nat. Commun.*)** reproduce the 2012 southern cloud and **predict the next northern polar cloud onset in 2027** using the 3D Titan PCM, in which enriched benzene (C₆H₆) nucleates first on haze and serves as cloud condensation nuclei (CCN) for HCN near ~130 K (enabled by enriched polar HCN mixing ratios). Notably, its 23-band correlated-*k* thermal RT includes only four gases (CH₄, C₂H₆, C₂H₂, HCN).
- **Lombardo & Lora (*JGR: Planets*, 2026)** find that an independent 3D GCM fails to cool the winter stratosphere sufficiently for pure HCN condensation at 300 km and report minimal radiative impact from compositional seasonality.
- **Teanby et al. (2017)** showed that short-lived polar-enriched trace gases (C₃H₄, C₄H₂, HC₃N) become major mesospheric IR coolers in the winter polar vortex, while **Hanson et al. (2023)** showed that matching observed cloud particle sizes and number densities with pure HCN requires ~97–110 K rather than ~125 K.

Because descending polar air (**polar subsidence**) drives **adiabatic warming** and 300 km at 81.5°S remained illuminated above Titan's geometric shadow through May 2012, a **1D line-by-line radiative column with zero insolation and zero subsidence provides a conservative lower bound on temperature** for any prescribed gas and haze composition. Rather than claiming a competing 2027 onset date, this project isolates each radiative lever (fading sunlight, four baseline gases, minor polar coolers, calibrated polar haze, and updated laboratory vapor pressures) and translates the resulting thresholds into an observational checklist for 2027–2028.

### Pipeline Overview

| Module | Role |
| :--- | :--- |
| `polar_profiles.py` | Downloads (from VESPA, verified via `polar_profiles_manifest.json` SHA-256 checksums) and regrids 9 Cassini/CIRS south-polar epochs from **Mathé et al. (2020)** (*L*<sub>s</sub> = 1°–76°, 68°S–86°S) into `xarray.Dataset` objects, preserving `flag` semantics (detections, 2σ upper limits, a priori, mixed intervals). |
| `band_radiation.py` | Line-by-line HITRAN Voigt opacity (CH₄, C₂H₆, C₂H₂, HCN + isotopologues with Titan D/H and ¹⁵N scaling) reduced to 20 cm⁻¹ layer-to-layer exchange matrices (Bézard et al. 2018, Sec. 3.2), analytic Jacobian, Gaussian-perturbation radiative relaxation times, linearly implicit Euler time stepping (`integrate` and `integrate_with_rebuild`), and 1/*r*² hydrostatic altitude contraction (`hydrostatic_altitude`). |
| `validate_band_radiation.py` | Benchmarks `band_radiation.py` against **Bézard et al. (2018)** low-latitude (20°S, March 2007, Vinatier et al. 2010) relaxation times (~16 d at 0.1 mbar, ~215 d at 5 mbar) and cooling rates. |
| `validate_polar_cooling.py` & `calibrate_haze.py` | Compares polar thermal-IR cooling rates from Mathé et al. (2020) epochs (`Ls05`, `Ls11`, `Ls25`) against **Teanby et al. (2017, Table 1)** at a 100 mbar bottom boundary (with trace gases condensed out below 30 mbar) to calibrate an allowed smooth polar-haze family before the independent March 2015 out-of-sample test. |
| `convergence.py` & `convergence_repeat.py` | Numerical convergence suite on the 90-day Feb 2012 darkness case (`dt/2`, 8 angles, 10 cm⁻¹ bins, doubled layers, 10⁻⁴ mbar top, 300 mbar bottom, and rebuilt opacity) at the corrected 100 mbar lower boundary. |
| `darkness_preview.py` & `cooling_x15.py` | Evaluates the 90-day zero-insolation, zero-subsidence lower bound at day 49 (8 April 2012, first ISS detection) and day 90 (19 May 2012) across all calibrated polar haze cases, plus ×1.5 and ×2.0 net-cooling stress tests. |
| `solar_heating.py` | Spherical-geometry, slant-path (Chapman) diurnal-mean insolation for Titan's extended atmosphere (accounting for sunlight reaching 300 km above Titan's geometric shadow), anchored to Bézard et al. (2018) heating rates with Saturn orbital eccentricity. |
| `cloud_onset.py` | HCN ice saturation vapor pressure (**Hudson & Gerakines 2023** laboratory Cox fit; **Yu et al. 2023** sensitivity curve), saturation temperatures, and interpolated first-onset detection. |
| `check_feb2012.py` | Static saturation check on the 19 Feb 2012 (*L*<sub>s</sub> = 30.6°, 65°S–81.5°S) **Vinatier et al. (2015)** CIRS profiles, showing *T*(300 km) ≈ 169.5 K (~55 K above saturation for retrieved February HCN). |
| `hindcast.py` & `levers.py` | Exploratory 90-day (19 Feb → 19 May 2012) hindcast scenarios (**A** darkness, **B** fading sunlight, **C** fading sunlight + Feb balance) and sensitivity scaling for haze and trace-gas enrichment. |

### Key Polar Figures & Explanations

#### 5. Cassini/CIRS South Polar Evolution (`figures/05_polar_profiles_cirs.png`)
![Cassini CIRS South Polar Profiles](figures/05_polar_profiles_cirs.png)

**How to read this plot:** Four side-by-side vertical profiles of Titan's south polar atmosphere from 10¹ mbar (lower stratosphere, bottom) up to 10⁻⁵ mbar (upper mesosphere, top; pressure decreases upward on a log scale), generated by `generate_polar_figures.py` from **Mathé et al. (2020)**. Curve colors darken chronologically from **pale blue (Aug 2009, right after southern autumn equinox, *L*<sub>s</sub> = 1°)** through **medium blue (Sep 2011, *L*<sub>s</sub> = 25°)** and **royal blue (Mar 2015, *L*<sub>s</sub> = 66°)** to **dark navy (Jan 2016, deep winter, *L*<sub>s</sub> = 76°)**, with shaded bands showing 1σ retrieval uncertainties. **Panel A** shows temperature; **Panels B–D** show volume mixing ratios (the fraction of air molecules that are HCN, acetylene C₂H₂, and benzene C₆H₆). In Panel D, **left-pointing triangles** mark 2σ upper limits—levels where benzene was too faint to detect directly, meaning the true abundance lies somewhere to the left of the triangle.

**What this means for Titan:** As southern autumn gives way to winter, two dramatic shifts unfold together over the pole. First, the middle stratosphere (0.1–10 mbar) plunges from ~180 K down to ~115 K—cold enough for organic gases to freeze—while higher up (~0.01 mbar, near the stratopause) a warm pocket persists because **polar subsidence** (sinking air) compresses and warms the air adiabatically. Second, that same descending circulation acts like a conveyor belt, pulling freshly synthesized photochemical gases down from high altitudes and boosting HCN, C₂H₂, and benzene by **10× to 1,000×** inside the polar vortex. That surge of trace gases delivers a double punch for cloud formation: it accelerates thermal infrared cooling to space and raises the freezing temperature (saturation threshold) of the cloud-forming vapors.

---

#### 6. Spectrally Resolved Cooling Benchmark Against Bézard et al. (2018) (`figures/06_band_radiation_validation.png`)
![Band Radiation Validation](figures/06_band_radiation_validation.png)

**How to read this plot:** A two-panel validation comparing our spectrally resolved thermal infrared model against the published low-latitude reference study of **Bézard, Vinatier & Achterberg (2018)** (20°S, March 2007, Vinatier et al. 2010 profiles), plotted vertically from ~20 mbar (lower stratosphere, bottom) up to 0.01 mbar (upper stratosphere, top). **Panel A** plots **radiative relaxation time** in Earth days—how long it takes a small temperature perturbation to decay by radiating infrared heat to space. **Panel B** plots the **thermal infrared cooling rate** in K s⁻¹. The three curves step from **pale blue** (four baseline gases only: CH₄, C₂H₂, C₂H₆, HCN), to **medium blue** (gases + linear-in-wavenumber haze), to **dark navy** (gases + flat mid-IR haze). **Open black circles** (Panel A) and **black horizontal bars** (Panel B) mark the published Bézard et al. (2018) reference values.

**What this means for Titan:** Thin air high in the stratosphere (0.1 mbar) adjusts to a temperature change in just **~16 Earth days**, whereas denser air lower down (5 mbar) takes **~215 days**—a massive vertical contrast in response time that simple grey models cannot capture. Adding photochemical haze alongside the four main gases brings both the relaxation times and cooling rates directly onto the published reference values (passing all four pre-set benchmark checks for flat mid-IR haze), confirming that the line-by-line thermal infrared solver reproduces known low-latitude radiative cooling before we apply it to the winter pole.

---

#### Summary of Completed Checks & Current Bounds
- **Polar haze calibration (`calibrate_haze.py` vs. Teanby et al. 2017):** Using the low-latitude `flat ×1` haze profile at the south pole over-cooled Teanby's 0.1 mbar rates at every epoch (1.60–1.93× at the 100 mbar bottom). Calibrating a 6-case smooth haze family `(linear, flat) × ν² far-IR tail × (×1, ×0.3, ×0.1)` across `Ls05`, `Ls11`, and `Ls25` (with trace gases condensed out below 30 mbar) leaves **3 of 6** smooth cases allowed at all three epochs (`linear ×0.3`, `flat ×0.3`, `flat ×0.1`) and **4 of 6** (adding `linear ×1`) at the latitude-matched `Ls11` and `Ls25` epochs. Because `linear` is 0.55× of `flat` at 600 cm⁻¹, both allowed branches span the same far-IR haze opacity (~0.1–0.55× of the low-latitude profile), peaking near ×0.3—consistent with Cassini's 2015 polar haze retrieval (~3.5× thinner than low latitudes, **Vinatier et al. 2020**). March 2015 (`Step 1b`) is reserved as the independent out-of-sample test.
- **Numerical convergence (`convergence.py` & `convergence_repeat.py`):** The first pass identified a −5.40 K bias from cutting off the lower boundary at 10 mbar (an artificial 132 K blackbody floor); extending down to the cold ~70 K tropopause at **100 mbar** (with trace gases condensed below 30 mbar) converged cleanly against 300 mbar (+0.03 K). All seven repeat checks (`dt/2` −0.02 K, 8 angles +0.07 K, 10 cm⁻¹ bins 0.00 K, 10⁻⁴ mbar top +0.03 K, 300 mbar bottom +0.03 K, 100 layers −0.05 K, and rebuilt opacity +0.31 K across 6 builds), plus the `< 30 mbar` condensation check (0.00 K), **pass within < 0.4 K** (well inside their 0.5–2.0 K limits).
- **Ice target check (coupled to each run's HCN abundance):** Equilibrium saturation *T*<sub>sat</sub>(*p*, *q*<sub>HCN</sub>) is evaluated at each run's own hydrostatically contracted pressure and HCN mixing ratio. For February 2012 HCN (~1.8 × 10⁻⁷ at 300 km), *T*<sub>sat</sub> ≈ 112–116 K (Hudson / Yu curves), rising to 124–126 K only once polar HCN enriches to ~10⁻⁵. At unenriched 2011 abundances, HCN saturates first; once vortex gases enrich (e.g., `Ls76a`, Jan 2016), C₆H₆ saturates warmer than HCN (132.8 K, +11.7 K above HCN there), matching **de Batz de Trenquelléon et al. (2025)**.
- **Calibrated-haze darkness lower bound (`darkness_preview.py` & `cooling_x15.py`):** Starting from 169.5 K at 300 km (19 Feb 2012, 81.5°S) with four fixed February gases, zero insolation, and zero subsidence:
  - **Day 49 (8 April 2012, first ISS cloud image):** cools to **146.5–155.3 K** across the 4 allowed haze cases—remaining **31–43 K warmer** than equilibrium HCN saturation (112–116 K).
  - **Day 90 (19 May 2012, generous bound):** cools to **137.0–148.7 K**—remaining **22–37 K warmer** than equilibrium HCN saturation (112–115 K).
  - **Net-cooling stress tests (`cooling_x15.py`):** Even multiplying total thermal IR cooling by **×1.5** leaves every allowed haze case **25–39 K too warm at day 49** and **15–32 K too warm at day 90** (and **×2.0** cooling still leaves **21–36 K** at day 49 and **10–28 K** at day 90).
  - **Fading sunlight alone (`hindcast.py`, Scenario C):** Because 300 km at 81.5°S remained illuminated above Titan's geometric shadow through May 2012, fading sunlight accounts for at most **6.5 K** of cooling over 90 days.

### Research Roadmap (Current Status)

| Step | Description | Status |
| :--- | :--- | :--- |
| **Step 0** | Freeze baseline code & unit test suite (51 tests passing) | **Done** |
| **Target check** | HCN vs. C₆H₆ saturation thresholds at 300 km (coupled to *q*<sub>HCN</sub>) | **Done** |
| **Step 1** | Polar haze calibration vs. Teanby et al. (2017) at 100 mbar (`calibrate_haze.py`) | **Done** *(3 of 6 smooth cases at all 3 epochs; 4 of 6 at Ls 11 + Ls 25)* |
| **Step 2** | Numerical convergence at the 100 mbar bottom (`convergence_repeat.py`) | **Done — PASS** *(all 7 checks + `< 30 mbar` condensation within ≤ 0.31 K, < 0.4 K)* |
| **Step 4 preview** | Calibrated-haze darkness bound + ×1.5 / ×2.0 cooling stress tests (`darkness_preview.py`, `cooling_x15.py`) | **Done** *(22–37 K too warm at day 90; 31–43 K at day 49; still short at ×1.5 and ×2.0)* |
| **Step 3** | Add HITRAN line-by-line polar minor coolers (C₂H₄, C₄H₂, HC₃N, CO₂); note C₃H₄ and C₆H₆ lack HITRAN line-by-line lists | **Planned** |
| **Step 1b** | Independent out-of-sample test: March 2015 (`Ls66`) cooling vs. Teanby et al. (2017) using observed **Vinatier et al. (2020)** polar haze | **Planned** |
| **Steps 4, 4b, 5** | Full 90-day radiative attribution budget (fixed gases with realistic sunlight, time-evolving enrichment trajectory with opacity rebuilds, 86°S case, and enrichment factor separating extra IR cooling from frost-point shift) | **Planned** |
| **Step 6** | 2027 northern autumn observational checklist (accounting for +8.8% orbital-eccentricity insolation difference + (*T*, *q*<sub>HCN</sub>, *q*<sub>C₆H₆</sub>) thresholds; citing de Batz de Trenquelléon et al. 2025 for onset timing) | **Planned** |

- **Key caveats:** `band_radiation.py` currently includes four gases in LTE (valid below ~0.01 mbar) and omits scattering and cloud microphysics; polar haze opacity remains the largest single radiative uncertainty; Feb 2012 CIRS profiles stop at 81.5°S, equatorward of the cloud's ~85.5°S circulation pole (West et al. 2016).

---

## Installation & Usage

### Prerequisites
Python 3.10+ with `tkinter` (bundled with standard Windows/macOS Python installers) and the packages listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

### Run the Model
```bash
python titan_RT.py
```
On Windows with the Python launcher:
```powershell
py titan_RT.py
```

The script prints quantitative diagnostics to the terminal, saves `titan_rt_diagnostics.png` in the script's directory, and opens an interactive figure window (with a horizontal scrollbar at the bottom on Tk backends).

### Interactive Web App
To explore the model interactively in your browser with sliders, literature presets, hoverable Plotly charts, and CSV export:

```bash
streamlit run app.py
```
On Windows (especially if Python's `Scripts` folder is not on `PATH`):
```powershell
py -m streamlit run app.py
```

The app lets you:
- Switch between literature presets (*R&C 2012 Benchmark*, *Cassini Bond Albedo*, *No Haze SW*, *Dry N₂ Adiabat*, and *Huygens Surface Pressure*).
- Adjust key radiative and convective parameters (`bond_albedo`, `f1_haze`, `k1_haze`, `k2_trop`, `tau0`, `n_tau`, `alpha_moist`, `p0_bar`, `F_internal`, and viewing angle θ<sub>e</sub>) within physically reasonable literature bounds.
- Compare your custom profile directly against the Robinson & Catling (2012) benchmark and Huygens HASI observations, inspect radiative/convective energy fluxes, and download the resulting vertical profile as a CSV.

### Spectrally Resolved Polar Pipeline & Tests

1. **Fetch Cassini/CIRS south-polar profiles (once, cached in `data/mathe2020/`):**
   ```bash
   python polar_profiles.py --fetch
   ```
   *(HITRAN line lists and Vinatier et al. 2010/2015 profiles download automatically into `data/` on first run.)*

2. **Generate the CIRS polar figure & run the Bézard (2018) benchmark, haze calibration, darkness bound, and convergence checks:**
   ```bash
   python generate_polar_figures.py
   python validate_band_radiation.py
   python -u calibrate_haze.py
   python -u darkness_preview.py
   python -u cooling_x15.py
   python -u convergence_repeat.py
   ```

3. **Run the HCN saturation checks and 90-day 2012 hindcast:**
   ```bash
   python cloud_onset.py
   python check_feb2012.py
   python -u hindcast.py
   python -u levers.py
   ```

4. **Run the unit test suite (51 tests):**
   ```bash
   python -m unittest discover tests -v
   ```

---

## References

- **Robinson, T. D., & Catling, D. C. (2012).** An Analytic Radiative-Convective Model for Planetary Atmospheres. *The Astrophysical Journal*, 757(1), 104. https://doi.org/10.1088/0004-637X/757/1/104
- **Fulchignoni, M., et al. (2005).** In situ measurements of the physical characteristics of Titan's environment. *Nature*, 438, 785–791. https://doi.org/10.1038/nature04314
- **McKay, C. P., Pollack, J. B., & Courtin, R. (1991).** The Greenhouse and Antigreenhouse Effects on Titan. *Science*, 253(5024), 1118–1121. https://doi.org/10.1126/science.11538492
- **Creecy, E. C., Li, L., Jiang, X., Nixon, C. A., West, R. A., & Kenyon, M. E. (2021).** Seasonal Variations of Titan's Brightness. *Geophysical Research Letters*, 48(23), e2021GL095356. https://doi.org/10.1029/2021GL095356
- **Bézard, B., Vinatier, S., & Achterberg, R. K. (2018).** Seasonal radiative modeling of Titan's stratospheric temperatures at low latitudes. *Icarus*, 302, 437–450. https://doi.org/10.1016/j.icarus.2017.11.034
- **Mathé, C., et al. (2020).** Seasonal changes in the middle atmosphere of Titan from Cassini/CIRS observations: Temperature and trace species abundance profiles from 2004 to 2017. *Icarus*, 344, 113547. https://doi.org/10.1016/j.icarus.2019.113547
- **Vinatier, S., et al. (2010).** Analysis of Cassini/CIRS limb spectra of Titan acquired during the nominal mission I: Hydrocarbons, nitriles and CO₂ vertical mixing ratio profiles. *Icarus*, 205(2), 559–570. https://doi.org/10.1016/j.icarus.2009.08.013
- **Vinatier, S., et al. (2015).** Seasonal variations in Titan's middle atmosphere during the northern spring derived from Cassini/CIRS observations. *Icarus*, 250, 95–115. https://doi.org/10.1016/j.icarus.2014.11.019
- **Vinatier, S., Mathé, C., Bézard, B., Vatant d'Ollone, J., & Lebonnois, S. (2020).** Temperature and chemical species distributions in the middle atmosphere observed during Titan's late northern spring to early summer. *Astronomy & Astrophysics*, 641, A116. https://doi.org/10.1051/0004-6361/202038411
- **de Kok, R. J., Teanby, N. A., Maltagliati, L., Irwin, P. G. J., & Vinatier, S. (2014).** HCN ice in Titan's high-altitude southern polar cloud. *Nature*, 514, 65–67. https://doi.org/10.1038/nature13789
- **West, R. A., et al. (2016).** Cassini Imaging Science Subsystem observations of Titan's south polar cloud. *Icarus*, 270, 399–408. https://doi.org/10.1016/j.icarus.2014.11.038
- **Teanby, N. A., et al. (2017).** The formation and evolution of Titan's winter polar vortex. *Nature Communications*, 8, 1586. https://doi.org/10.1038/s41467-017-01839-z
- **Dubois, D., et al. (2021).** Investigating the Condensation of Benzene (C₆H₆) in Titan's South Polar Cloud System with a Combination of Laboratory, Observational, and Modeling Tools. *The Planetary Science Journal*, 2(4), 121.
- **Hudson, R. L., Yarnall, Y. Y., & Gerakines, P. A. (2022).** Benzene Vapor Pressures at Titan Temperatures: First Microbalance Results. *The Planetary Science Journal*, 3(5), 120. https://doi.org/10.3847/PSJ/ac67a5
- **Hudson, R. L., & Gerakines, P. A. (2023).** Infrared Spectra and Vapor Pressures of Crystalline C₂N₂, with Comparisons to Crystalline HCN. *The Planetary Science Journal*, 4, 205.
- **Hanson, L. E., Waugh, D., Barth, E., & Anderson, C. M. (2023).** Investigation of Titan's South Polar HCN Cloud during Southern Fall Using Microphysical Modeling. *The Planetary Science Journal*, 4, 237. https://doi.org/10.3847/PSJ/ad0837
- **Yu, X., et al. (2023).** Material Properties of Organic Liquids, Ices, and Hazes on Titan. *The Astrophysical Journal Supplement Series*, 266(2), 30. https://doi.org/10.3847/1538-4365/acc6cf
- **de Batz de Trenquelléon, B., Rannou, P., Lebonnois, S., & Vinatier, S. (2025).** Origin, evolution, and fate of Titan's polar clouds. *Nature Communications*. https://doi.org/10.1038/s41467-025-66955-7
- **Lombardo, N. A., & Lora, J. M. (2026).** Interaction of Trace Species and Three-Dimensional Circulation in Titan's Middle Atmosphere. *Journal of Geophysical Research: Planets*, e2026JE009948. https://doi.org/10.1029/2026JE009948
- **Gordon, I. E., et al. (2022).** The HITRAN2020 molecular spectroscopic database. *Journal of Quantitative Spectroscopy and Radiative Transfer*, 277, 107949.

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
