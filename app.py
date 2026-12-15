"""
Interactive Streamlit Web App for the Titan 1D Grey RCE Model
=============================================================
Run locally:
    streamlit run app.py

Deploy free on Streamlit Community Cloud by connecting your GitHub repository
and selecting `app.py` as the main file.
"""

from __future__ import annotations

import io
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy.interpolate import PchipInterpolator

from titan_RT import (
    SEC_DAY,
    TitanParams,
    compute_hasi_residuals,
    compute_illustrative_toa_spectrum,
    get_huygens_hasi_profile,
    run_rce_model,
    solve_two_stream_thermal,
)


# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Titan 1D RCE Model Explorer",
    page_icon="🪐",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Literature Presets
# ---------------------------------------------------------------------------
PRESETS: dict[str, dict[str, float | str]] = {
    "R&C (2012) Benchmark": {
        "description": (
            "Robinson & Catling (2012) Titan benchmark fit "
            "(A = 0.304, F_abs = 2.60 W/m², τ₀ = 5.30, k₁ = 120, k₂ = 0.20, f₁ = 1.5/2.6)."
        ),
        "bond_albedo": 0.30435,
        "f1_haze": 1.5 / 2.6,
        "k1_haze": 120.0,
        "k2_trop": 0.20,
        "tau0": 5.30,
        "n_tau": 4.0 / 3.0,
        "alpha_moist": 0.77,
        "p0_bar": 1.50,
        "F_internal": 0.0,
        "emission_angle_deg": 20.0,
    },
    "Cassini Bond Albedo (A = 0.265)": {
        "description": (
            "Single-variable test using Cassini-era Bond albedo (Creecy et al., 2021) "
            "with R&C (2012) opacities held fixed (unrefitted)."
        ),
        "bond_albedo": 0.265,
        "f1_haze": 1.5 / 2.6,
        "k1_haze": 120.0,
        "k2_trop": 0.20,
        "tau0": 5.30,
        "n_tau": 4.0 / 3.0,
        "alpha_moist": 0.77,
        "p0_bar": 1.50,
        "F_internal": 0.0,
        "emission_angle_deg": 20.0,
    },
    "No Haze SW (f₁ = 0)": {
        "description": (
            "Redistributes the 1.5 W/m² upper-haze shortwave channel into the lower "
            "channel at fixed Bond albedo and thermal IR opacity (demonstrates anti-greenhouse warming)."
        ),
        "bond_albedo": 0.30435,
        "f1_haze": 0.0,
        "k1_haze": 120.0,
        "k2_trop": 0.20,
        "tau0": 5.30,
        "n_tau": 4.0 / 3.0,
        "alpha_moist": 0.77,
        "p0_bar": 1.50,
        "F_internal": 0.0,
        "emission_angle_deg": 20.0,
    },
    "Dry N₂ Adiabat (α = 1.0)": {
        "description": (
            "Removes CH₄ moist convective scaling (α = 1.0 instead of 0.77) "
            "while holding radiative opacities at R&C (2012) values."
        ),
        "bond_albedo": 0.30435,
        "f1_haze": 1.5 / 2.6,
        "k1_haze": 120.0,
        "k2_trop": 0.20,
        "tau0": 5.30,
        "n_tau": 4.0 / 3.0,
        "alpha_moist": 1.00,
        "p0_bar": 1.50,
        "F_internal": 0.0,
        "emission_angle_deg": 20.0,
    },
    "Huygens Surface Pressure (1.467 bar)": {
        "description": (
            "Uses the measured Huygens HASI surface pressure (1.467 bar; Fulchignoni et al., 2005) "
            "with R&C (2012) radiative parameters."
        ),
        "bond_albedo": 0.30435,
        "f1_haze": 1.5 / 2.6,
        "k1_haze": 120.0,
        "k2_trop": 0.20,
        "tau0": 5.30,
        "n_tau": 4.0 / 3.0,
        "alpha_moist": 0.77,
        "p0_bar": 1.467,
        "F_internal": 0.0,
        "emission_angle_deg": 20.0,
    },
}

PARAM_KEYS = [
    "bond_albedo",
    "f1_haze",
    "k1_haze",
    "k2_trop",
    "tau0",
    "n_tau",
    "alpha_moist",
    "p0_bar",
    "F_internal",
    "emission_angle_deg",
]


def _apply_preset(preset_name: str) -> None:
    preset = PRESETS[preset_name]
    for key in PARAM_KEYS:
        st.session_state[key] = float(preset[key])


def _reset_to_benchmark() -> None:
    st.session_state["preset_name"] = "R&C (2012) Benchmark"
    _apply_preset("R&C (2012) Benchmark")


def _init_session_state() -> None:
    if "preset_name" not in st.session_state:
        st.session_state["preset_name"] = "R&C (2012) Benchmark"
    for key in PARAM_KEYS:
        if key not in st.session_state:
            st.session_state[key] = float(PRESETS["R&C (2012) Benchmark"][key])


@st.cache_data
def get_benchmark_and_hasi():
    params_bench = TitanParams()
    ds_bench = run_rce_model(params_bench)
    ds_hasi = get_huygens_hasi_profile()
    ds_spec_bench = compute_illustrative_toa_spectrum(
        ds_bench, params_bench, emission_angle_deg=20.0
    )
    hasi_res_bench = compute_hasi_residuals(ds_bench, ds_hasi)
    return params_bench, ds_bench, ds_hasi, ds_spec_bench, hasi_res_bench


# ---------------------------------------------------------------------------
# Initialize State & Sidebar Controls
# ---------------------------------------------------------------------------
_init_session_state()
params_bench, ds_bench, ds_hasi, ds_spec_bench, hasi_res_bench = get_benchmark_and_hasi()

with st.sidebar:
    st.header("Model Parameters")

    selected_preset = st.selectbox(
        "Literature Preset",
        options=list(PRESETS.keys()),
        key="preset_name",
        on_change=lambda: _apply_preset(st.session_state["preset_name"]),
        help="Load a literature benchmark or sensitivity experiment.",
    )
    st.caption(str(PRESETS[selected_preset]["description"]))

    st.button(
        "Reset to R&C (2012) Benchmark",
        width="stretch",
        on_click=_reset_to_benchmark,
    )

    st.divider()
    st.subheader("Solar & Haze Shortwave")

    bond_albedo = st.slider(
        "Bond Albedo (A)",
        min_value=0.20,
        max_value=0.35,
        step=0.001,
        format="%.3f",
        key="bond_albedo",
        help="Global Bond albedo. R&C (2012) benchmark: 0.304 (F_abs = 2.60 W/m²); Cassini era: ~0.25–0.27 (Creecy et al., 2021).",
    )
    f1_haze = st.slider(
        "Upper Haze SW Fraction (f₁)",
        min_value=0.00,
        max_value=0.80,
        step=0.01,
        format="%.3f",
        key="f1_haze",
        help="Fraction of absorbed sunlight deposited in the stratospheric haze channel (R&C 2012: 1.5/2.6 ≈ 0.577).",
    )
    k1_haze = st.slider(
        "Haze Opacity Ratio (k₁)",
        min_value=20.0,
        max_value=250.0,
        step=5.0,
        format="%.0f",
        key="k1_haze",
        help="Shortwave-to-thermal-IR opacity ratio in the upper haze channel (controls stratospheric inversion strength; R&C 2012: 120).",
    )
    k2_trop = st.slider(
        "Tropospheric SW Opacity Ratio (k₂)",
        min_value=0.05,
        max_value=0.60,
        step=0.01,
        format="%.2f",
        key="k2_trop",
        help="Shortwave-to-thermal-IR opacity ratio in the deeper tropospheric channel (controls sunlight reaching the surface; R&C 2012: 0.20).",
    )

    st.divider()
    st.subheader("Thermal IR & Convection")

    tau0 = st.slider(
        "Surface Gray IR Optical Depth (τ₀)",
        min_value=2.0,
        max_value=10.0,
        step=0.1,
        format="%.2f",
        key="tau0",
        help="Total column gray thermal IR optical depth at p₀ (controls greenhouse warming and RCB depth; R&C 2012: 5.30).",
    )
    n_tau = st.slider(
        "IR Optical Depth Exponent (n)",
        min_value=1.00,
        max_value=2.00,
        step=0.01,
        format="%.2f",
        key="n_tau",
        help="Power-law exponent in τ(p) = τ₀ (p/p₀)ⁿ. n = 1 for well-mixed absorbers, n = 2 for pure CIA; R&C (2012) uses 4/3 ≈ 1.33.",
    )
    alpha_moist = st.slider(
        "Moist Convective Scaling (α)",
        min_value=0.50,
        max_value=1.00,
        step=0.01,
        format="%.2f",
        key="alpha_moist",
        help="Scales the dry adiabatic gradient (β = α R/cₚ). R&C (2012): 0.77 for CH₄ condensation; 1.00 for a dry N₂ adiabat.",
    )

    with st.expander("Advanced & Viewing Parameters"):
        p0_bar = st.slider(
            "Surface Pressure p₀ [bar]",
            min_value=0.50,
            max_value=2.50,
            step=0.01,
            format="%.3f",
            key="p0_bar",
            help="Surface atmospheric pressure (R&C 2012: 1.50 bar; Huygens HASI: 1.467 bar).",
        )
        F_internal = st.slider(
            "Internal Heat Flux [W m⁻²]",
            min_value=0.00,
            max_value=0.50,
            step=0.01,
            format="%.2f",
            key="F_internal",
            help="Deep interior heat flux (negligible for present-day Titan; R&C 2012: 0.0 W/m²).",
        )
        emission_angle_deg = st.slider(
            "Emission Angle θₑ [deg] (Panel C)",
            min_value=0.0,
            max_value=75.0,
            step=1.0,
            format="%.0f°",
            key="emission_angle_deg",
            help="Viewing zenith angle for the schematic TOA brightness temperature spectrum.",
        )

    st.divider()
    st.subheader("Display Options")
    show_bench = st.checkbox("Show R&C (2012) benchmark", value=True)
    show_hasi = st.checkbox("Show Huygens HASI (10°S)", value=True)
    show_rcb = st.checkbox("Show radiative-convective boundary", value=True)


# ---------------------------------------------------------------------------
# Run Model for Current Parameters
# ---------------------------------------------------------------------------
params = TitanParams(
    p0_bar=p0_bar,
    alpha_moist=alpha_moist,
    bond_albedo=bond_albedo,
    F_internal=F_internal,
    tau0=tau0,
    n_tau=n_tau,
    f1_haze=f1_haze,
    k1_haze=k1_haze,
    k2_trop=k2_trop,
)

try:
    ds_rce = run_rce_model(params)
except Exception as exc:
    st.error(f"Model solver failed for this parameter combination: {exc}")
    st.stop()

hasi_res = compute_hasi_residuals(ds_rce, ds_hasi)

# Interpolate Huygens HASI onto current model grid for Panel B & Panel C
p_grid = ds_rce["pressure"].values
p_pa = p_grid * 1e5
hasi_interp = PchipInterpolator(
    np.log(ds_hasi["pressure"].values), ds_hasi["T_hasi"].values
)
T_hasi_on_grid = hasi_interp(
    np.log(np.clip(p_grid, ds_hasi["pressure"].values[0], ds_hasi["pressure"].values[-1]))
)
F_up_hasi, F_dn_hasi = solve_two_stream_thermal(
    ds_rce["tau_ir"].values, T_hasi_on_grid, T_surf_K=93.65, D=params.D_diff
)
Q_lw_hasi = (ds_rce["g"].values / params.cp) * np.gradient(F_up_hasi - F_dn_hasi, p_pa) * SEC_DAY
Q_net_hasi = ds_rce["Q_sw"].values + Q_lw_hasi

# Schematic TOA spectrum
ds_spec_rce = compute_illustrative_toa_spectrum(
    ds_rce, params, emission_angle_deg=emission_angle_deg
)
ds_hasi_for_spec = ds_rce.copy()
ds_hasi_for_spec["T"] = ("pressure", T_hasi_on_grid)
ds_hasi_for_spec.attrs["T_surface_K"] = 93.65
ds_spec_hasi = compute_illustrative_toa_spectrum(
    ds_hasi_for_spec, params, emission_angle_deg=emission_angle_deg
)


# ---------------------------------------------------------------------------
# Header & Live Metrics Strip
# ---------------------------------------------------------------------------
st.title("Titan 1D Grey Radiative-Convective Equilibrium Model")
st.markdown(
    "Interactive explorer for the semi-analytical two-channel shortwave + grey thermal IR "
    "model of **Robinson & Catling (2012)** compared against **Huygens HASI** observations "
    "(Fulchignoni et al., 2005). Adjust parameters in the sidebar to see how Titan's thermal "
    "structure, heating rates, and schematic emission respond in real time."
)

idx_trop = int(np.argmin(ds_rce["T"].values))
T_surf = float(ds_rce.attrs["T_surface_K"])
T_surf_bench = float(ds_bench.attrs["T_surface_K"])
T_eff = float(ds_rce.attrs["T_eff_K"])
p_rc = float(ds_rce.attrs["p_rc_bar"])
tau_rc = float(ds_rce.attrs["tau_rc"])
T_trop = float(ds_rce["T"].values[idx_trop])
p_trop_mbar = float(ds_rce["pressure"].values[idx_trop] * 1e3)
z_trop = float(ds_rce["z"].values[idx_trop])
F_sw_surf = float(ds_rce["F_sw"].values[-1])
sw_surf_pct = 100.0 * F_sw_surf / (0.25 * params.S_titan)

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric(
    "Surface Temp (T_surf)",
    f"{T_surf:.2f} K",
    delta=f"{T_surf - T_surf_bench:+.2f} K vs. R&C",
)
c2.metric(
    "Effective Temp (T_eff)",
    f"{T_eff:.2f} K",
    delta=f"Net greenhouse: {T_surf - T_eff:+.2f} K",
    delta_color="off",
)
c3.metric(
    "Tropopause T_min",
    f"{T_trop:.2f} K",
    delta=f"{p_trop_mbar:.1f} mbar · {z_trop:.1f} km",
    delta_color="off",
)
c4.metric(
    "RCB Pressure (p_rc)",
    f"{p_rc:.2f} bar",
    delta=f"τ_rc = {tau_rc:.2f}",
    delta_color="off",
)
c5.metric(
    "Sunlight at Surface",
    f"{sw_surf_pct:.1f}%",
    delta=f"{F_sw_surf:.2f} W/m² (obs ~10%)",
    delta_color="off",
)
c6.metric(
    "HASI Anchor RMSE",
    f"{hasi_res['rmse_total_K']:.2f} K",
    delta=f"{hasi_res['rmse_total_K'] - hasi_res_bench['rmse_total_K']:+.2f} K vs. R&C",
    delta_color="inverse",
)


# ---------------------------------------------------------------------------
# Plotly Figures
# ---------------------------------------------------------------------------
p_plot_max = max(params.p0_bar, params_bench.p0_bar) * 1.15
y_log_range = [float(np.log10(p_plot_max)), float(np.log10(1e-4))]

# --- Panel A: T(p, z) ---
fig_tp = go.Figure()
fig_tp.add_trace(
    go.Scatter(
        x=ds_rce["T"].values,
        y=ds_rce["pressure"].values,
        mode="lines",
        name="Current RCE Model",
        line=dict(color="#C84B31", width=3),
        customdata=np.column_stack([ds_rce["z"].values, ds_rce["tau_ir"].values]),
        hovertemplate=(
            "<b>Current RCE</b><br>"
            "T = %{x:.2f} K<br>"
            "p = %{y:.4g} bar<br>"
            "z = %{customdata[0]:.1f} km<br>"
            "τ_IR = %{customdata[1]:.3g}<extra></extra>"
        ),
    )
)

if show_bench:
    fig_tp.add_trace(
        go.Scatter(
            x=ds_bench["T"].values,
            y=ds_bench["pressure"].values,
            mode="lines",
            name="R&C (2012) Benchmark",
            line=dict(color="#2D6A4F", width=2, dash="dash"),
            customdata=ds_bench["z"].values,
            hovertemplate=(
                "<b>R&C (2012) Benchmark</b><br>"
                "T = %{x:.2f} K<br>"
                "p = %{y:.4g} bar<br>"
                "z = %{customdata:.1f} km<extra></extra>"
            ),
        )
    )

if show_hasi:
    fig_tp.add_trace(
        go.Scatter(
            x=ds_hasi["T_hasi"].values,
            y=ds_hasi["pressure"].values,
            mode="lines+markers",
            name="Huygens HASI (10°S)",
            line=dict(color="#111111", width=1.6),
            marker=dict(size=6, color="#111111"),
            customdata=ds_hasi["z_hasi"].values,
            hovertemplate=(
                "<b>Huygens HASI</b><br>"
                "T = %{x:.2f} K<br>"
                "p = %{y:.4g} bar<br>"
                "z = %{customdata:.1f} km<extra></extra>"
            ),
        )
    )

if show_rcb:
    fig_tp.add_hline(
        y=p_rc,
        line_dash="dot",
        line_color="#C84B31",
        line_width=1.5,
        annotation_text=f"RCB ({p_rc:.2f} bar)",
        annotation_position="top right",
    )

fig_tp.update_layout(
    title="A. Vertical Thermal Structure T(p, z) vs. Huygens HASI",
    xaxis_title="Temperature [K]",
    yaxis_title="Pressure [bar]",
    yaxis_type="log",
    yaxis_range=y_log_range,
    xaxis_range=[55, max(210.0, float(np.max(ds_rce["T"].values)) + 12.0)],
    height=540,
    template="plotly_white",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    margin=dict(l=60, r=30, t=75, b=50),
)

# --- Panel B: Heating & Cooling Rates ---
fig_q = go.Figure()
q_traces = [
    ("Q_SW (Haze channel)", ds_rce["Q_sw_haze"].values, "#E76F51", "solid", 2.2),
    ("Q_SW (Trop. channel)", ds_rce["Q_sw_trop"].values, "#F4A261", "dashdot", 1.8),
    ("Q_LW (Gray IR, RCE)", ds_rce["Q_lw"].values, "#264653", "solid", 2.2),
    ("Q_net (RCE consistency check)", ds_rce["Q_net"].values, "#1D3557", "dash", 2.2),
]
for name, arr, color, dash, width in q_traces:
    fig_q.add_trace(
        go.Scatter(
            x=arr,
            y=p_grid,
            mode="lines",
            name=name,
            line=dict(color=color, width=width, dash=dash),
            customdata=ds_rce["z"].values,
            hovertemplate=(
                f"<b>{name}</b><br>"
                "Q = %{x:+.4f} K/day<br>"
                "p = %{y:.4g} bar<br>"
                "z = %{customdata:.1f} km<extra></extra>"
            ),
        )
    )

if show_hasi:
    fig_q.add_trace(
        go.Scatter(
            x=Q_net_hasi,
            y=p_grid,
            mode="lines",
            name="Q_net (HASI T, current gray τ)",
            line=dict(color="#7B2CBF", width=1.8),
            customdata=ds_rce["z"].values,
            hovertemplate=(
                "<b>Q_net (HASI T, gray τ)</b><br>"
                "Q = %{x:+.4f} K/day<br>"
                "p = %{y:.4g} bar<br>"
                "z = %{customdata:.1f} km<extra></extra>"
            ),
        )
    )

fig_q.add_vline(x=0.0, line_color="black", line_width=1.0, opacity=0.5)
if show_rcb:
    fig_q.add_hline(
        y=p_rc,
        line_dash="dot",
        line_color="#C84B31",
        line_width=1.4,
        annotation_text=f"RCB ({p_rc:.2f} bar)",
        annotation_position="top right",
    )

fig_q.update_layout(
    title="B. Gray Solar Heating & Thermal IR Cooling Rates",
    xaxis_title="Radiative Heating Rate [K / Earth day]",
    yaxis_title="Pressure [bar]",
    yaxis_type="log",
    yaxis_range=y_log_range,
    xaxis_range=[-0.20, 0.20],
    height=540,
    template="plotly_white",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    margin=dict(l=60, r=30, t=75, b=50),
)

# --- Panel C: Schematic Thermal Emission Spectrum ---
nu_vals = ds_spec_rce["wavenumber"].values
lam_vals = ds_spec_rce["wavelength_um"].values
tb_rce = ds_spec_rce["T_brightness"].values

fig_spec = go.Figure()
fig_spec.add_trace(
    go.Scatter(
        x=nu_vals,
        y=tb_rce,
        mode="lines",
        name="Current RCE T(p) (illustrative)",
        line=dict(color="#C84B31", width=2.4),
        customdata=lam_vals,
        hovertemplate=(
            "<b>Current RCE (schematic)</b><br>"
            "ν̃ = %{x:.1f} cm⁻¹ (λ = %{customdata:.2f} μm)<br>"
            "T_B = %{y:.2f} K<extra></extra>"
        ),
    )
)

if show_bench:
    fig_spec.add_trace(
        go.Scatter(
            x=ds_spec_bench["wavenumber"].values,
            y=ds_spec_bench["T_brightness"].values,
            mode="lines",
            name="R&C Benchmark (θₑ = 20°)",
            line=dict(color="#2D6A4F", width=1.6, dash="dot"),
            customdata=ds_spec_bench["wavelength_um"].values,
            hovertemplate=(
                "<b>R&C Benchmark (schematic)</b><br>"
                "ν̃ = %{x:.1f} cm⁻¹ (λ = %{customdata:.2f} μm)<br>"
                "T_B = %{y:.2f} K<extra></extra>"
            ),
        )
    )

if show_hasi:
    fig_spec.add_trace(
        go.Scatter(
            x=ds_spec_hasi["wavenumber"].values,
            y=ds_spec_hasi["T_brightness"].values,
            mode="lines",
            name="HASI T(p) (illustrative)",
            line=dict(color="#1D3557", width=1.6, dash="dash"),
            customdata=ds_spec_hasi["wavelength_um"].values,
            hovertemplate=(
                "<b>HASI T(p) (schematic)</b><br>"
                "ν̃ = %{x:.1f} cm⁻¹ (λ = %{customdata:.2f} μm)<br>"
                "T_B = %{y:.2f} K<extra></extra>"
            ),
        )
    )

fig_spec.add_hline(
    y=T_surf,
    line_dash="dot",
    line_color="gray",
    line_width=1.2,
    annotation_text=f"T_surf = {T_surf:.1f} K",
    annotation_position="bottom right",
)

feature_markers = [
    (110.0, "N₂-N₂ CIA", 0, -35),
    (354.0, "H₂-N₂ S₀(0)", 15, -35),
    (510.0, "19 μm Window", -45, 30),
    (729.0, "HCN / C₂H₂", -55, 25),
    (822.0, "C₂H₆", 40, 20),
    (1304.0, "CH₄ ν₄", -55, 25),
]
for x_pt, label, ax_off, ay_off in feature_markers:
    y_pt = float(np.interp(x_pt, nu_vals, tb_rce))
    fig_spec.add_annotation(
        x=x_pt,
        y=y_pt,
        text=label,
        showarrow=True,
        arrowhead=2,
        arrowsize=0.8,
        arrowwidth=1.0,
        arrowcolor="#555555",
        ax=ax_off,
        ay=ay_off,
        font=dict(size=11),
    )

fig_spec.update_layout(
    title=f"C. Schematic Thermal IR Spectrum (θₑ = {emission_angle_deg:.0f}°, Hand-Tuned & Illustrative)",
    xaxis_title="Wavenumber ν̃ [cm⁻¹]",
    yaxis_title="Brightness Temperature T_B [K]",
    xaxis_range=[50, 1500],
    yaxis_range=[55, max(185.0, float(np.max(tb_rce)) + 12.0)],
    height=540,
    template="plotly_white",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    margin=dict(l=60, r=30, t=75, b=50),
)

# --- Bonus Panel D: Radiative & Convective Fluxes ---
fig_flux = go.Figure()
flux_traces = [
    ("F_SW (Total shortwave)", ds_rce["F_sw"].values, "#E76F51", "solid", 2.4),
    ("F_SW (Haze channel)", ds_rce["F_sw_haze"].values, "#F4A261", "dot", 1.8),
    ("F_SW (Trop. channel)", ds_rce["F_sw_trop"].values, "#E9C46A", "dashdot", 1.8),
    ("F_LW,net (Up − Down)", ds_rce["F_lw_net"].values, "#264653", "solid", 2.4),
    ("F_LW⁺ (Upwelling IR)", ds_rce["F_lw_up"].values, "#2A9D8F", "dash", 1.8),
    ("F_LW⁻ (Downwelling IR)", ds_rce["F_lw_dn"].values, "#457B9D", "dash", 1.8),
    ("F_conv (Convective flux)", ds_rce["F_conv"].values, "#8E44AD", "solid", 2.2),
]
for name, arr, color, dash, width in flux_traces:
    fig_flux.add_trace(
        go.Scatter(
            x=arr,
            y=p_grid,
            mode="lines",
            name=name,
            line=dict(color=color, width=width, dash=dash),
            customdata=ds_rce["z"].values,
            hovertemplate=(
                f"<b>{name}</b><br>"
                "F = %{x:.3f} W/m²<br>"
                "p = %{y:.4g} bar<br>"
                "z = %{customdata:.1f} km<extra></extra>"
            ),
        )
    )

if show_rcb:
    fig_flux.add_hline(
        y=p_rc,
        line_dash="dot",
        line_color="#C84B31",
        line_width=1.4,
        annotation_text=f"RCB ({p_rc:.2f} bar)",
        annotation_position="top right",
    )

fig_flux.update_layout(
    title="D. Two-Stream Radiative & Convective Energy Fluxes",
    xaxis_title="Energy Flux [W m⁻²]",
    yaxis_title="Pressure [bar]",
    yaxis_type="log",
    yaxis_range=y_log_range,
    height=540,
    template="plotly_white",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    margin=dict(l=60, r=30, t=75, b=50),
)


# ---------------------------------------------------------------------------
# Tabbed Dashboard
# ---------------------------------------------------------------------------
tab_tp, tab_q, tab_spec, tab_flux, tab_data = st.tabs(
    [
        "A. Thermal Structure T(p, z)",
        "B. Heating & Cooling Rates",
        "C. Schematic Spectrum",
        "D. Energy Fluxes",
        "Data & Export",
    ]
)

with tab_tp:
    st.plotly_chart(fig_tp, width="stretch")
    st.caption(
        "Note: Robinson & Catling (2012) prescribed T_surf = 94 K when fitting Titan's opacities. "
        "At the top of the grid, the two-channel grey model approaches an isothermal limit and does "
        "not produce a stratopause (observed ~186 K near 250 km)."
    )

    with st.expander(
        f"Huygens HASI Residual Breakdown (n = {hasi_res['n_points']} anchor points · "
        f"RMSE = {hasi_res['rmse_total_K']:.2f} K)"
    ):
        rc1, rc2, rc3 = st.columns(3)
        rc1.metric(
            "Troposphere (p ≥ 0.1 bar)",
            f"RMSE {hasi_res['rmse_trop_K']:.2f} K",
            delta=f"Bias {hasi_res['bias_trop_K']:+.2f} K",
            delta_color="off",
        )
        rc2.metric(
            "Stratosphere (p < 0.1 bar)",
            f"RMSE {hasi_res['rmse_strat_K']:.2f} K",
            delta=f"Bias {hasi_res['bias_strat_K']:+.2f} K",
            delta_color="off",
        )
        rc3.metric(
            "Max |Model − HASI|",
            f"{hasi_res['max_abs_err_K']:.2f} K",
            delta=f"{hasi_res['signed_max_err_K']:+.2f} K at {hasi_res['z_max_err_km']:.0f} km",
            delta_color="off",
        )

        fig_res = go.Figure()
        fig_res.add_trace(
            go.Scatter(
                x=hasi_res["delta_T_K"],
                y=hasi_res["p_bar"],
                mode="lines+markers",
                name="Current Model − HASI",
                line=dict(color="#C84B31", width=2.4),
                marker=dict(size=7),
                customdata=np.column_stack(
                    [hasi_res["z_hasi_km"], hasi_res["T_model_K"], hasi_res["T_hasi_K"]]
                ),
                hovertemplate=(
                    "<b>Current Model − HASI</b><br>"
                    "ΔT = %{x:+.2f} K<br>"
                    "p = %{y:.4g} bar (z = %{customdata[0]:.1f} km)<br>"
                    "T_model = %{customdata[1]:.2f} K · T_HASI = %{customdata[2]:.2f} K<extra></extra>"
                ),
            )
        )
        if show_bench:
            fig_res.add_trace(
                go.Scatter(
                    x=hasi_res_bench["delta_T_K"],
                    y=hasi_res_bench["p_bar"],
                    mode="lines+markers",
                    name="R&C (2012) − HASI",
                    line=dict(color="#2D6A4F", width=1.6, dash="dash"),
                    marker=dict(size=5),
                    customdata=hasi_res_bench["z_hasi_km"],
                    hovertemplate=(
                        "<b>R&C (2012) − HASI</b><br>"
                        "ΔT = %{x:+.2f} K<br>"
                        "p = %{y:.4g} bar (z = %{customdata:.1f} km)<extra></extra>"
                    ),
                )
            )
        fig_res.add_vline(x=0.0, line_color="black", line_width=1.0, opacity=0.55)
        fig_res.update_layout(
            xaxis_title="Temperature Residual ΔT = T_model − T_HASI [K]",
            yaxis_title="Pressure [bar]",
            yaxis_type="log",
            yaxis_range=y_log_range,
            height=360,
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
            margin=dict(l=60, r=30, t=35, b=45),
        )
        st.plotly_chart(fig_res, width="stretch")
        st.caption(
            "Residuals are evaluated against 19 representative digitized HASI anchor points "
            "(Fulchignoni et al., 2005) over the overlapping model pressure range. Because R&C (2012) "
            "fitted its gray opacities to Titan observations, this measures benchmark agreement "
            "rather than independent ab initio validation."
        )

with tab_q:
    st.plotly_chart(fig_q, width="stretch")
    st.caption(
        "Near-zero Q_net above the RCB is built into the equilibrium solution and serves as an "
        "internal consistency check. The Huygens Q_net curve evaluates observed HASI temperatures "
        "through the current grey opacities and is not a measurement of Titan's actual radiative imbalance."
    )

with tab_spec:
    f_bol = float(ds_spec_rce.attrs["F_bol_approx_W_m2"])
    st.info(
        f"**Illustrative / Hand-Tuned Spectrum:** Panel C uses hand-set Gaussian opacity envelopes "
        f"to show approximate spectral feature positions and is **not** a physical or energy-conserving "
        f"radiative transfer prediction (diffusivity-approx. outgoing flux: **{f_bol:.2f} W/m²** over "
        f"50–1500 cm⁻¹ vs. grey absorbed solar flux **{params.F_abs_solar:.2f} W/m²**)."
    )
    st.plotly_chart(fig_spec, width="stretch")

with tab_flux:
    st.plotly_chart(fig_flux, width="stretch")
    st.caption(
        "Below the radiative-convective boundary (RCB), convection carries the energy deficit "
        "F_conv = max(0, F_SW + F_internal − F_LW,net)."
    )

with tab_data:
    st.subheader("Current RCE Atmospheric Profile")
    df_export = ds_rce.to_dataframe().reset_index()
    st.dataframe(df_export, width="stretch", height=380)

    csv_buf = io.StringIO()
    df_export.to_csv(csv_buf, index=False)
    st.download_button(
        label="Download Current Profile as CSV",
        data=csv_buf.getvalue(),
        file_name="titan_rce_profile.csv",
        mime="text/csv",
    )

with st.expander("Model Equations, Caveats & References"):
    st.markdown(
        r"""
- **Grey thermal IR optical depth:** $\tau(p) = \tau_0 (p / p_0)^n$, with diffusivity factor $D = 1.66$.
- **Two-channel shortwave attenuation:** $F_{\text{SW}}(\tau) = f_1 F_{\text{abs}} e^{-k_1 \tau} + (1 - f_1) F_{\text{abs}} e^{-k_2 \tau}$, where $F_{\text{abs}} = \frac{1}{4} S_{\text{Titan}}(1 - A)$.
- **Radiative-convective matching:** $\tau_{\text{rc}}$ is solved via `scipy.optimize.brentq` by matching analytic radiative and convective-adiabat upwelling fluxes (Robinson & Catling 2012, Eq. 13).
- **Hydrostatic altitude:** Integrated upward from $z = 0$ at $p_0$ with spherical gravity $g(z) = g_0 [R_{\text{Titan}} / (R_{\text{Titan}} + z)]^2$.

**References:**
- Robinson, T. D., & Catling, D. C. (2012), *ApJ*, 757(1), 104.
- Fulchignoni, M., et al. (2005), *Nature*, 438, 785–791.
- McKay, C. P., Pollack, J. B., & Courtin, R. (1991), *Science*, 253(5024), 1118–1121.
- Creecy, E. C., et al. (2021), *GRL*, 48(23), e2021GL095356.
        """
    )
