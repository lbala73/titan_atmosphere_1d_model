# Titan 1D Grey Radiative-Convective Equilibrium Model

A 1D semi-analytical, two-channel shortwave and grey thermal-infrared radiative-convective equilibrium (RCE) model of Titan's atmosphere, reproducing the analytic benchmark fit of **Robinson & Catling (2012)** alongside single-variable sensitivity experiments, exact two-stream heating-rate diagnostics, and a clearly labeled schematic thermal emission spectrum.

All vertical profiles, fluxes, heating rates, and spectral outputs are packaged as labeled `xarray.Dataset` objects.

> **Interactive Explorer (`app.py`):** Want to explore Titan's thermal structure, heating rates, energy fluxes, and schematic spectrum interactively? Launch the included **Streamlit + Plotly web app** (`streamlit run app.py` or `py -m streamlit run app.py` on Windows) to adjust model parameters within literature bounds, switch between presets, inspect live diagnostics, and export profiles as CSV. See [Interactive Web App](#interactive-web-app) below.

![Titan 1D RCE Diagnostics](titan_rt_diagnostics.png)

---

## Scientific Overview

### 1. Radiative-Convective Equilibrium Solver (Panel A)
The vertical temperature-pressure structure $T(p)$ is computed using the semi-analytical two-channel shortwave + grey thermal-IR formalism of Robinson & Catling (2012):

- **Grey thermal IR optical depth**: parameterized as a power law in pressure,
  $$\tau(p) = \tau_0 \left(\frac{p}{p_0}\right)^n, \qquad n = \frac{4}{3}$$
  with two-stream diffusivity factor $D = 1.66$.
- **Two-channel shortwave attenuation**: absorbed global-mean solar flux $F_{\text{abs}} = \frac{1}{4} S_{\text{Titan}}(1 - A)$ is split between an upper-atmosphere haze channel ($F_1 = f_1 F_{\text{abs}}$, opacity ratio $k_1$) and a deeper tropospheric channel ($F_2 = (1 - f_1) F_{\text{abs}}$, opacity ratio $k_2$):
  $$F_{\text{SW}}(\tau) = F_1 e^{-k_1 \tau} + F_2 e^{-k_2 \tau}$$
- **Radiative-convective matching**: the radiative-convective boundary ($\tau_{\text{rc}}, p_{\text{rc}}$) is solved numerically (`scipy.optimize.brentq`) by matching the analytic upwelling thermal flux in the radiative zone to the analytic convective-adiabat flux (Robinson & Catling 2012, Eq. 13) with moist convective scaling $\beta = \alpha (R_{\text{spec}} / c_p)$, $\alpha = 0.77$.
- **Altitude integration**: hydrostatic equilibrium is integrated upward from $z = 0$ at $p_0$ accounting for Titan's spherical gravity decline $g(z) = g_0 [R_{\text{Titan}} / (R_{\text{Titan}} + z)]^2$.

### 2. Two-Stream Fluxes & Heating Rates (Panel B)
An exact linear-in-$\tau$ two-stream thermal IR solver computes $F_{\text{LW}}^+(\tau)$ and $F_{\text{LW}}^-(\tau)$ on any temperature profile, yielding shortwave heating ($Q_{\text{SW}}$), longwave cooling ($Q_{\text{LW}}$), and net radiative heating rates ($Q_{\text{net}}$) in $\text{K / Earth day}$ for both the RCE profile and the observed Huygens HASI profile (Fulchignoni et al. 2005).

### 3. Schematic Hand-Tuned Thermal Spectrum (Panel C)
Panel C computes a brightness temperature spectrum $T_B(\tilde{\nu})$ across $50\text{–}1500\text{ cm}^{-1}$ ($\theta_e = 20^\circ$) using hand-tuned Gaussian opacity envelopes and schematic vertical weighting curves to show approximate positions of major Titan spectral features ($\text{N}_2\text{–}\text{N}_2$ and $\text{H}_2\text{–}\text{N}_2$ CIA, the $19\ \mu\text{m}$ window, $\text{HCN}/\text{C}_2\text{H}_2$, $\text{C}_2\text{H}_6$, and $\text{CH}_4\ \nu_4$). **This panel is illustrative only and is not a physical radiative transfer prediction** (see [Model Limitations](#model-limitations--caveats) below).

---

## Explanatory Science Figures (`figures/`)

To illustrate the underlying radiative-transfer physics for visitors, [generate_figures.py](generate_figures.py) generates four publication-style diagnostic figures in `figures/`:

### 1. Greenhouse vs. Anti-Greenhouse Climate Map
![Greenhouse vs Anti-Greenhouse Regime](figures/01_greenhouse_antigreenhouse_regime.png)

**How to read this plot:** This is a 2D map of equilibrium surface temperature ($T_{\text{surf}}$) as you vary two competing atmospheric properties at once, holding Titan's overall reflectivity (Bond albedo $A = 0.304$) fixed:
- **Horizontal axis ($\tau_0$, greenhouse strength):** How opaque the atmosphere is to outgoing infrared heat—moving right traps more heat near the ground.
- **Vertical axis ($f_1$, anti-greenhouse strength):** What fraction of absorbed sunlight is intercepted high up in the stratospheric haze instead of passing down toward the surface—moving up blocks more sunlight from the ground.
- **Colors & white contours:** Color shows surface temperature from cold dark purple ($\sim 72\text{ K}$) to warm peach-yellow ($\sim 126\text{ K}$), and the white lines are constant-temperature contours (isotherms). The **dashed blue curve** marks $T_{\text{eff}} = 82.3\text{ K}$, where warming and cooling exactly cancel out; everything above-left of it is colder than a bare rock, and everything below-right is warmer.
- **Yellow star & green arrow:** The star marks present-day Titan ($\tau_0 = 5.3, f_1 = 0.58, T_{\text{surf}} = 94.0\text{ K}$). The green vertical arrow shows what happens if you move all that upper-haze sunlight down into the lower atmosphere ($f_1 \to 0$) while keeping everything else fixed.

**What this means for Titan:** If Titan were a bare rock with the same reflectivity, its surface would sit at $82.3\text{ K}$ ($T_{\text{eff}}$). Titan's dense lower atmosphere traps outgoing infrared heat like a blanket (**greenhouse warming**), while its high-altitude orange smog blocks incoming sunlight before it reaches the ground (**anti-greenhouse cooling**). Present-day Titan ($94\text{ K}$, yellow star) sits in the tug-of-war between these two effects—if the upper haze stopped absorbing sunlight while the rest of the atmosphere stayed the same, the surface would jump by $+17\text{ K}$ to $111\text{ K}$.

---

### 2. Solar Deposition & Vertical Energy Budget
![Solar Deposition and Energy Budget](figures/02_solar_deposition_and_energy_budget.png)

**How to read this plot:** These two panels track how energy moves vertically through Titan's atmosphere from the top ($280\text{ km}$ / $10^{-4}\text{ bar}$) down to the ground ($0\text{ km}$ / $1.5\text{ bar}$):
- **Panel A (Downward Solar Flux vs. Altitude):** The **solid red curve** shows total downward sunlight ($F_{\text{SW}}$, in $\text{W m}^{-2}$) remaining at each altitude—wherever the curve bends sharply to the left, sunlight is being absorbed by the air. The **orange shaded region** ($F_1$, opacity ratio $k_1 = 120$) is sunlight absorbed by the high-altitude haze; the **teal shaded region** ($F_2$, $k_2 = 0.20$) is the deeper window channel that carries sunlight toward the ground. The **dotted gray line** marks the tropopause ($\sim 44\text{ km}$), and the **red dot** at $0\text{ km}$ marks the sunlight reaching the surface.
- **Panel B (Thermal IR & Convective Flux vs. Pressure):** The vertical axis is atmospheric pressure on a log scale (surface at the bottom, space at the top). The **dashed orange curve** ($F_{\text{LW}}^+$) is upward infrared heat emitted by the surface and warm air; the **dotted blue curve** ($F_{\text{LW}}^-$) is downward infrared heat radiated back toward the ground (the greenhouse blanket). Their difference—the **solid dark-blue curve** ($F_{\text{LW,net}}$)—matches the **dash-dot orange solar curve** ($F_{\text{SW}}$) everywhere in radiative equilibrium. Only below the **dashed purple line** (the radiative-convective boundary at $1.40\text{ bar}$) does the **purple shaded wedge** ($F_{\text{conv}}$) appear, showing where rising warm air must help carry heat upward.

**What this means for Titan:** Most of the sunlight Titan absorbs never makes it to the ground: about $58\%$ is soaked up by the stratospheric haze above $\sim 60\text{ km}$ (left panel), leaving only $\sim 10\%$ of incident sunlight to reach the surface—about as dim as twilight on Earth, matching what the Huygens lander measured. Because so little sunlight warms the ground directly, vigorous rising-air **convection** only happens in a thin layer right next to the surface (below $\sim 1.4\text{ km}$, right panel); almost the entire atmosphere above that is governed by radiation alone.

---

### 3. Stratospheric Inversion Sweep & Huygens HASI Residuals
![Thermal Structure and HASI Residuals](figures/03_thermal_structure_and_hasi_residuals.png)

**How to read this plot:** This figure shows how temperature changes with height (pressure on the left, altitude in km on the far right) and tests the model against real spacecraft data:
- **Panel A (Temperature vs. Pressure):** Background shading separates Titan's atmospheric layers: the cool **troposphere** (light blue, bottom), the warming **stratosphere** (peach, middle), and the **lower mesosphere** above the stratopause (lavender, top). The **colored curves** sweep the haze solar-absorption fraction $f_1$ from $0.00$ (purple, no upper-haze sunlight) up to $0.75$ (yellow, strong haze absorption), with the **thick red curve** highlighting the Robinson & Catling (2012) benchmark ($f_1 = 0.58$). The **black line with white circles** is the actual temperature profile measured by the Huygens probe (HASI) during its 2005 descent.
- **Panel B (Model − Huygens Residuals):** Each circle shows the temperature difference $\Delta T = T_{\text{RCE}} - T_{\text{HASI}}$ at the Huygens measurement levels, anchored to the vertical zero line. **Red stems/dots** (to the right) mean the model is warmer than Huygens; **blue stems/dots** (to the left) mean the model is colder. The inset box summarizes the root-mean-square error (RMSE) and average bias overall, in the troposphere, and in the stratosphere.

**What this means for Titan:** Normally, an atmosphere gets colder as you go higher—which is true in Titan's lower atmosphere up to the cold tropopause ($\sim 70\text{ K}$ at $44\text{ km}$). Above that, Titan's temperature **reverses and heats up to $\sim 186\text{ K}$** because the haze absorbs sunlight directly in the stratosphere. Sweeping the haze absorption fraction $f_1$ from $0$ (purple) to $0.75$ (yellow) shows this inversion appearing out of thin air. The right panel compares the benchmark model directly against the Huygens probe's descent measurements (`RMSE = 4.70 K`), highlighting where the simple 2-channel model works well and where it misses the real stratopause peak at $250\text{ km}$.

---

### 4. Optical Depth Hierarchy & Radiative Weighting Functions
![Optical Depth and Weighting Functions](figures/04_optical_depth_and_weighting_functions.png)

**How to read this plot:** This figure reveals the core radiative-transfer mechanism behind Titan's climate by comparing *where* the atmosphere becomes opaque to sunlight versus infrared heat:
- **Panel A (Effective Optical Depth vs. Pressure):** Both axes are logarithmic. Optical depth ($\tau_{\text{eff}}$) measures how much light is blocked from space down to a given pressure: $\tau_{\text{eff}} \ll 1$ means transparent, $\tau_{\text{eff}} \gg 1$ means opaque, and the **vertical dashed line** ($\tau_{\text{eff}} = 1$) marks the characteristic altitude where most absorption or emission occurs. The three diagonal lines compare the **upper-haze solar channel** (orange, $k_1 \tau$), the **thermal infrared channel** (dark blue, $D\tau$), and the **deep-window solar channel** (teal, $k_2 \tau$). The three circled dots mark where each channel crosses $\tau_{\text{eff}} = 1$.
- **Panel B (Normalized Weighting Functions):** Each bell-shaped shaded curve plots $-d(e^{-\tau_{\text{eff}}})/d\ln p$ (normalized to peak at $1$), which shows the exact vertical layer where each channel deposits or emits its energy: **orange** for upper-haze solar heating (peaking at $\sim 94\text{ km}$), **dark blue** for outgoing thermal IR escaping to space (the IR photosphere at $\sim 31\text{ km}$), and **teal** for deep solar heating reaching near the ground ($\sim 1\text{ km}$).

**What this means for Titan:** Optical depth ($\tau$) measures how opaque the air is to light—once $\tau \approx 1$, most of that light has been absorbed or emitted. On Titan, the upper haze becomes opaque to sunlight very high up ($\sim 94\text{ km}$, orange), thermal infrared heat escapes to space much lower down ($\sim 31\text{ km}$, dark blue), and a second solar window lets some sunlight reach almost to the ground ($\sim 1\text{ km}$, teal). That vertical separation—**sunlight absorbed high up, heat trapped lower down**—is the exact physical reason Titan has both a warm stratosphere and a greenhouse-warmed surface.

To regenerate all four figures locally:
```bash
python generate_figures.py
```

---

## Benchmark Reproduction & Sensitivity Results

Default parameters reproduce the **Robinson & Catling (2012)** Titan benchmark (`p0_bar = 1.50`, `tau0 = 5.30`, `k1_haze = 120.0`, `k2_trop = 0.20`, `f1_haze = 1.5 / 2.6`, `bond_albedo = 0.30435` giving $F_{\text{abs}} = 2.60\text{ W m}^{-2}$, `eps_surf = 1.0`):

| Quantity | This Model | Reference | Notes |
| :--- | :---: | :---: | :--- |
| Absorbed solar flux $F_{\text{abs}}$ | $2.60\text{ W m}^{-2}$ | $2.6\text{ W m}^{-2}$ (R&C 2012) | $T_{\text{eff}} = 82.29\text{ K}$ |
| Surface temperature $T_{\text{surf}}$ | $94.00\text{ K}$ | $94\text{ K}$ (R&C 2012); $93.65\text{ K}$ (HASI) | $94\text{ K}$ is a **fitted input** in R&C 2012, not an independent prediction |
| Radiative-convective boundary | $1.40\text{ bar}$, $\tau_{\text{rc}} = 4.83$ | $1.4\text{ bar}$, $\tau_{\text{rc}} = 4.8$ (R&C 2012) | Convectively stable everywhere above $p_{\text{rc}}$ |
| Tropopause ($T, p, z$) | $71.11\text{ K}$, $60.7\text{ mbar}$, $56.8\text{ km}$ | $70.43\text{ K}$, $115\text{ mbar}$, $44\text{ km}$ (HASI) | Temperature is close; altitude/pressure is offset |
| Sunlight reaching surface | $10.2\%$ ($0.38\text{ W m}^{-2}$) | $\sim 10\%$ (observed) | Consistent with Huygens DISR |

### Single-Variable Sensitivity Experiments
Each sensitivity test varies one parameter at a time from the R&C benchmark:

1. **Haze shortwave channel redistributed to lower channel (`f1_haze = 0.0`, fixed albedo and $\tau_0$)**:
   - Moves the $1.5\text{ W m}^{-2}$ upper-atmosphere haze channel into the lower-atmosphere channel while keeping total absorbed solar flux ($2.60\text{ W m}^{-2}$) and grey thermal opacity unchanged.
   - Surface sunlight increases from $10.2\%$ to $24.1\%$, and surface temperature increases to **$111.05\text{ K}$ ($\Delta T = +17.0\text{ K}$)**.
2. **Cassini-era Bond albedo (`bond_albedo = 0.265`, Creecy et al. 2021, unrefitted opacities)**:
   - Holding R&C's optical depths fixed raises surface temperature to **$95.31\text{ K}$ ($\Delta T = +1.3\text{ K}$)**. A self-consistent Cassini-albedo model would require refitting the opacity parameters.

---

## Model Limitations & Caveats

This is a simplified 1D grey model designed for physical insight and reproduction of an analytic benchmark. Important limitations include:

1. **Fitted benchmark, not an ab initio prediction**: Robinson & Catling (2012) prescribed $T_{\text{surf}} = 94\text{ K}$ and selected optical depth parameters to fit observations. Recovering $94.00\text{ K}$ confirms numerical reproduction of their fit rather than independent validation against Huygens.
2. **Grey thermal IR and two-channel shortwave approximation**: The RCE solver does not resolve wavelength-dependent gas absorption, collision-induced absorption (CIA), or haze microphysics; all thermal opacity is represented by a single grey power law $\tau(p) = \tau_0 (p/p_0)^{4/3}$.
3. **Tropopause position and missing stratopause**: Although the model tropopause temperature ($71.1\text{ K}$) is near the observed value ($70.4\text{ K}$), it forms too high ($60.7\text{ mbar}, 56.8\text{ km}$ vs. observed $115\text{ mbar}, 44\text{ km}$). At the top of the grid, the two-channel grey solution approaches an isothermal limit ($176.9\text{ K}$) and **does not produce a stratopause** (observed $\sim 186\text{ K}$ near $250\text{ km}$).
4. **Interpretation of heating rates (Panel B)**: Near-zero $Q_{\text{net}}$ above the radiative-convective boundary is built into the equilibrium solution and serves only as an internal numerical consistency check. The Huygens $Q_{\text{net}}$ curve evaluates the observed temperature profile through the model's grey opacities and should not be interpreted as a measurement of Titan's actual radiative imbalance.
5. **Plane-parallel geometry**: Two-stream fluxes assume flat, plane-parallel atmospheric layers. Because Titan's atmosphere is vertically extended relative to its radius ($R_{\text{Titan}} = 2574.7\text{ km}$), the choice of reference radius matters when comparing modeled fluxes with observed global energy budgets.
6. **Interpretation of the no-haze sensitivity test**: Setting `f1_haze = 0.0` at fixed albedo redistributes $1.5\text{ W m}^{-2}$ of sunlight into the lower channel rather than removing absorption altogether or modifying thermal IR opacity. The resulting $+17.0\text{ K}$ warming is conditional on that assumption and is not directly equivalent to McKay et al.'s (1991) $9\text{ K}$ anti-greenhouse metric.
7. **Panel C is schematic and does not conserve energy**:
   - Its opacities are hand-tuned Gaussian envelopes and schematic vertical weighting curves rather than physical cross-sections or gas abundance profiles.
   - Its outgoing bolometric flux exceeds the grey model's absorbed solar flux by ~50% ($\sim 3.71\text{ W m}^{-2}$ over $50\text{–}1500\text{ cm}^{-1}$ via the diffusivity approximation, vs. $F_{\text{abs}} = 2.60\text{ W m}^{-2}$).
   - Labeled features mark where schematic bands were placed and cannot independently identify or confirm spectral features.
   - For publication or quantitative spectral modeling, Panel C should be omitted or replaced with a correlated-$k$ / line-by-line radiative transfer code using real opacity tables, gas VMR profiles, bolometric flux checks, and comparison against Cassini CIRS / JWST MIRI observations.
8. **Optional `petitRADTRANS` function**: `compute_highres_spectrum_petitradtrans()` is included only as an **unverified template**; `calculate_flux()` returns disk-integrated flux rather than brightness temperature at $\theta_e = 20^\circ$, and continuum pair names should be verified against your installed `petitRADTRANS` version.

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
- Adjust key radiative and convective parameters (`bond_albedo`, `f1_haze`, `k1_haze`, `k2_trop`, `tau0`, `n_tau`, `alpha_moist`, `p0_bar`, `F_internal`, and viewing angle $\theta_e$) within physically reasonable literature bounds.
- Compare your custom profile directly against the Robinson & Catling (2012) benchmark and Huygens HASI observations, inspect radiative/convective energy fluxes, and download the resulting vertical profile as a CSV.

---

## References

- **Robinson, T. D., & Catling, D. C. (2012).** An Analytic Radiative-Convective Model for Planetary Atmospheres. *The Astrophysical Journal*, 757(1), 104. https://doi.org/10.1088/0004-637X/757/1/104
- **Fulchignoni, M., et al. (2005).** In situ measurements of the physical characteristics of Titan's environment. *Nature*, 438, 785–791. https://doi.org/10.1038/nature04314
- **McKay, C. P., Pollack, J. B., & Courtin, R. (1991).** The Greenhouse and Antigreenhouse Effects on Titan. *Science*, 253(5024), 1118–1121. https://doi.org/10.1126/science.11538492
- **Creecy, E. C., Li, L., Jiang, X., Nixon, C. A., West, R. A., & Kenyon, M. E. (2021).** Seasonal Variations of Titan's Brightness. *Geophysical Research Letters*, 48(23), e2021GL095356. https://doi.org/10.1029/2021GL095356

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
