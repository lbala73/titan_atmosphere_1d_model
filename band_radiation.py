"""
Band-resolved thermal radiation and time stepping for Titan's middle atmosphere
==============================================================================
Line-by-line opacities from HITRAN are reduced to a layer-to-layer exchange
matrix in 20 cm^-1 bins, following the approach of Bezard et al. (2018, Icarus
302, 437, Section 3.2). Once the matrix is built, cooling rates, their Jacobian,
radiative relaxation times and time integration are cheap linear algebra.

    atm = Atmosphere(p_edges_mbar, z_edges_km, vmr={...})
    col = build_column(atm, T_reference)
    Q   = col.heating_rate(T)                   # K/s, negative = cooling
    tau = col.relaxation_time(T)                # s
    t, T_t = col.integrate(T, t_end=..., dt=...)

What is included
    CH4 (+13CH4, CH3D), C2H6, C2H2, HCN, CO2, C2H4, C4H2, HC3N (+ isotopologues);
    Voigt line shapes (C4H2 and HC3N use default line widths); an optional
    user-supplied grey or spectral haze absorption.
What is not included
    CIA, gases without HITRAN line lists or not listed above (C3H4 propyne, C3H8,
    C6H6, ...), scattering, solar heating, and non-LTE effects (so results above
    roughly the 0.01-mbar level should not be trusted).
Approximations
    Plane-parallel; isothermal layers; 4-point angular quadrature; air-broadened
    widths for N2; within a Column, opacity is evaluated at T_reference and held
    fixed while the Planck function evolves. For large temperature changes use
    integrate_with_rebuild(). The temperature of the lower boundary is fixed, so
    for long runs put it well below the levels of interest.

At the winter pole the omitted gases (C3H4, C3H8, C6H6, ...) are strongly enriched,
so cooling rates from this module do not include their contribution.

Units: pressure in mbar (as in polar_profiles.py; note titan_RT.py uses bar),
temperature in K, altitude in km, time in s.

Line lists are downloaded on first use into data/hitran/ (gitignored).
Cite Gordon et al. for HITRAN in any publication.
"""

from __future__ import annotations

import http.client
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
from scipy.special import voigt_profile


HITRAN_DIR = Path(__file__).resolve().parent / "data" / "hitran"

C2_CM_K = 1.438776877           # second radiation constant [cm K]
C1_FLUX = 3.741771852e-8        # 2 pi h c^2, for nu in cm^-1 [W m^-2 (cm^-1)^-4]
K_BOLTZ = 1.380649e-23
N_AVOGADRO = 6.02214076e23
T_HITRAN = 296.0

G0 = 1.352                      # Titan surface gravity [m s^-2]
R_TITAN_KM = 2574.7
CP = 1040.0                     # [J kg^-1 K^-1]
MU_AIR = 27.8e-3                # mean molar mass [kg mol^-1]


@dataclass(frozen=True)
class Isotopologue:
    gas: str
    hitran_id: int              # HITRAN global isotopologue ID
    molar_mass: float           # [g mol^-1]
    abundance_scale: float = 1.0  # Titan / terrestrial isotopic abundance


ISOTOPOLOGUES = (
    Isotopologue("CH4", 32, 16.0313),
    Isotopologue("CH4", 33, 17.0347),
    Isotopologue("CH4", 34, 17.0376, 0.857),   # D/H = 1.32e-4 (Bezard et al. 2007)
    Isotopologue("C2H2", 76, 26.0157),
    Isotopologue("C2H2", 77, 27.0190),
    Isotopologue("C2H6", 78, 30.0470),
    Isotopologue("C2H6", 106, 31.0503),
    Isotopologue("HCN", 70, 27.0109),
    Isotopologue("HCN", 71, 28.0143),
    Isotopologue("HCN", 72, 28.0079, 272.0 / 65.0),   # Titan 14N/15N in HCN ~ 60-68
    # Step 3 additions (used only when the gas is present in Atmosphere.vmr, so earlier results are unchanged).
    # C4H2 and HC3N list default line widths (0.100 cm-1/atm, n = 0.75) for nearly all lines.
    Isotopologue("CO2", 7, 43.98983),
    Isotopologue("CO2", 8, 44.99319),
    Isotopologue("C2H4", 90, 28.0313),
    Isotopologue("C2H4", 91, 29.03466),
    Isotopologue("C4H2", 116, 50.01565),
    Isotopologue("HC3N", 109, 51.0109),
)

NU_MIN, NU_MAX, BIN_WIDTH = 10.0, 1510.0, 20.0


# ---------------------------------------------------------------------------
# HITRAN line lists and partition functions
# ---------------------------------------------------------------------------
def _download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=180) as resp:
        try:
            return resp.read()
        except http.client.IncompleteRead as exc:
            # hitran.org sends a Content-Length computed with CRLF line endings but
            # a body with LF, so a complete reply is short by one byte per line.
            body = exc.partial
            if body.endswith(b"\n") and exc.expected == body.count(b"\n"):
                return body
            raise


def _cached(name: str, url: str) -> Path:
    path = HITRAN_DIR / name
    if not path.exists():
        HITRAN_DIR.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {name} from hitran.org ...", flush=True)
        data = _download(url)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(path)
    return path


@lru_cache(maxsize=None)
def load_lines(hitran_id: int) -> dict[str, np.ndarray]:
    path = _cached(
        f"lines_{hitran_id}.par",
        f"https://hitran.org/lbl/api?iso_ids_list={hitran_id}&numin={NU_MIN}&numax={NU_MAX}",
    )
    cols: dict[str, list[float]] = {k: [] for k in ("nu", "S", "gamma", "E", "n")}
    with open(path, encoding="ascii") as fh:
        for ln in fh:
            if len(ln.rstrip("\r\n")) != 160:
                raise ValueError(f"{path}: malformed line record; delete the file and retry")
            E = float(ln[45:55])
            if E < 0:           # unknown lower-state energy
                continue
            cols["nu"].append(float(ln[3:15]))
            cols["S"].append(float(ln[15:25]))
            cols["gamma"].append(float(ln[35:40]))
            cols["E"].append(E)
            cols["n"].append(float(ln[55:59]))
    return {k: np.array(v) for k, v in cols.items()}


@lru_cache(maxsize=None)
def _partition_table(hitran_id: int) -> np.ndarray:
    path = _cached(f"q{hitran_id}.txt", f"https://hitran.org/data/Q/q{hitran_id}.txt")
    return np.loadtxt(path)


def line_intensity(lines: Mapping[str, np.ndarray], hitran_id: int, T: float) -> np.ndarray:
    """Line intensities [cm molecule^-1] at temperature T."""
    tab = _partition_table(hitran_id)
    q_ratio = np.interp(T_HITRAN, tab[:, 0], tab[:, 1]) / np.interp(T, tab[:, 0], tab[:, 1])
    nu = lines["nu"]
    boltz = np.exp(-C2_CM_K * lines["E"] * (1.0 / T - 1.0 / T_HITRAN))
    stim = np.expm1(-C2_CM_K * nu / T) / np.expm1(-C2_CM_K * nu / T_HITRAN)
    return lines["S"] * q_ratio * boltz * stim


# ---------------------------------------------------------------------------
# Atmosphere definition
# ---------------------------------------------------------------------------
@dataclass
class Atmosphere:
    """
    p_edges_mbar : layer edges, increasing downward (N + 1 values)
    z_edges_km   : altitude of each edge
    vmr          : gas name -> volume mixing ratio in each layer (N values)
    haze_k_cm    : optional haze absorption coefficient [cm^-1], either per layer
                   (N,) for grey-in-wavenumber or (N, n_bins) for spectral
    """
    p_edges_mbar: np.ndarray
    z_edges_km: np.ndarray
    vmr: Mapping[str, np.ndarray]
    haze_k_cm: np.ndarray | None = None

    @property
    def p_mid(self) -> np.ndarray:
        return np.sqrt(self.p_edges_mbar[:-1] * self.p_edges_mbar[1:])

    @property
    def z_mid(self) -> np.ndarray:
        return 0.5 * (self.z_edges_km[:-1] + self.z_edges_km[1:])

    @property
    def gravity(self) -> np.ndarray:
        return G0 * (R_TITAN_KM / (R_TITAN_KM + self.z_mid)) ** 2

    @property
    def mass_per_area(self) -> np.ndarray:
        """Layer mass per unit area [kg m^-2]."""
        return np.diff(self.p_edges_mbar) * 100.0 / self.gravity


def profile_on_layers(p_mid: np.ndarray, p_data: np.ndarray, q_data: np.ndarray) -> np.ndarray:
    """
    Interpolate a positive profile in (ln p, ln q) onto layer midpoints, holding
    the end values constant outside the data range. That constant extension is
    an assumption; callers should know where their data stop.
    """
    order = np.argsort(p_data)
    return np.exp(np.interp(np.log(p_mid), np.log(p_data[order]), np.log(q_data[order])))


# ---------------------------------------------------------------------------
# Line-by-line opacity and exchange matrix
# ---------------------------------------------------------------------------
def _bin_optical_depth(
    atm: Atmosphere, T: np.ndarray, nu_lo: float, nu_hi: float,
    wing_cm: float, tau_min: float, width_scale: dict | None = None,
) -> np.ndarray | None:
    """Vertical gas optical depth per layer on a fine grid, or None if no lines matter.
    width_scale (optional) multiplies the Lorentz width of the named gases, e.g. {"C4H2": 0.5}; default leaves it unchanged."""
    n_layers = len(T)
    molecules_cm2 = atm.mass_per_area / MU_AIR * N_AVOGADRO * 1e-4
    p_atm = atm.p_mid / 1013.25

    selected = []
    step = np.inf
    for iso in ISOTOPOLOGUES:
        if iso.gas not in atm.vmr:
            continue
        lines = load_lines(iso.hitran_id)
        near = (lines["nu"] > nu_lo - wing_cm) & (lines["nu"] < nu_hi + wing_cm)
        if not near.any():
            continue
        sub = {k: v[near] for k, v in lines.items()}
        column = molecules_cm2 * atm.vmr[iso.gas] * iso.abundance_scale
        S = np.stack([line_intensity(sub, iso.hitran_id, t) for t in T])     # (layers, lines)
        doppler = (sub["nu"][None, :] / 2.99792458e8
                   * np.sqrt(K_BOLTZ * T[:, None] / (iso.molar_mass * 1e-3 / N_AVOGADRO)))
        lorentz = sub["gamma"] * p_atm[:, None] * (T_HITRAN / T[:, None]) ** sub["n"]
        if width_scale and iso.gas in width_scale:
            lorentz = lorentz * width_scale[iso.gas]
        SN = S * column[:, None]
        # Approximate peak optical depth of each line, summed over the column. This
        # can underestimate the true Voigt peak by up to ~2x, so keep tau_min small.
        peak = (SN / (np.sqrt(2 * np.pi) * doppler + np.pi * lorentz)).sum(axis=0)
        keep = peak > tau_min
        if not keep.any():
            continue
        selected.append((sub["nu"][keep], SN[:, keep], doppler[:, keep], lorentz[:, keep]))
        step = min(step, 0.5 * doppler[:, keep].min())

    if not selected:
        return None

    n_pts = int(np.ceil((nu_hi - nu_lo) / step))
    step = (nu_hi - nu_lo) / n_pts
    grid = nu_lo + (np.arange(n_pts) + 0.5) * step
    tau = np.zeros((n_layers, n_pts))
    for nu0, SN, doppler, lorentz in selected:
        for m, centre in enumerate(nu0):
            i0, i1 = np.searchsorted(grid, (centre - wing_cm, centre + wing_cm))
            if i0 == i1:
                continue
            x = grid[i0:i1] - centre
            for layer in np.flatnonzero(SN[:, m] > 0):
                tau[layer, i0:i1] += SN[layer, m] * voigt_profile(
                    x, doppler[layer, m], lorentz[layer, m])
    return tau


def _transmission_matrix(dtau: np.ndarray, width_cm: float, n_angles: int) -> np.ndarray:
    """
    Flux transmission integrated over the bin [cm^-1] between every pair of
    layer edges: Tm[i, j] = integral d(nu) 2 E3(|tau_i - tau_j|).
    """
    n_layers = dtau.shape[0]
    x, w = np.polynomial.legendre.leggauss(n_angles)
    mu, w = 0.5 * (x + 1.0), 0.5 * w
    weights = 2.0 * mu * w
    weights /= weights.sum()

    Tm = np.zeros((n_layers + 1, n_layers + 1))
    for m, wt in zip(mu, weights):
        t_layer = np.exp(-dtau / m)
        for i in range(n_layers):
            running = t_layer[i].copy()
            Tm[i, i + 1] += wt * running.mean()
            for j in range(i + 1, n_layers):
                running *= t_layer[j]
                Tm[i, j + 1] += wt * running.mean()
    Tm = (Tm + Tm.T) * width_cm
    np.fill_diagonal(Tm, width_cm)
    return Tm


def net_flux_matrix(Tm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Given a transmission matrix for one bin, return (M, m_bottom) such that the
    net upward flux at the edges is  M @ B_layers + m_bottom * B_bottom,
    with no downward flux at the top and a black boundary at the bottom.
    """
    # Tm[i, l] - Tm[i, l+1] is the upwelling weight for layers below edge i and
    # minus the downwelling weight for layers above it, so net = up - down
    # takes the same expression on both sides.
    M = Tm[:, :-1] - Tm[:, 1:]                  # (edges, layers)
    return M, Tm[:, -1].copy()


def planck_flux(nu_cm: np.ndarray, T: np.ndarray) -> np.ndarray:
    """pi * B_nu [W m^-2 (cm^-1)^-1], shape (len(T), len(nu))."""
    T = np.atleast_1d(T)[:, None]
    return C1_FLUX * nu_cm ** 3 / np.expm1(C2_CM_K * nu_cm / T)


def planck_flux_dT(nu_cm: np.ndarray, T: np.ndarray) -> np.ndarray:
    T = np.atleast_1d(T)[:, None]
    x = C2_CM_K * nu_cm / T
    return C1_FLUX * nu_cm ** 3 * x / T * np.exp(x) / np.expm1(x) ** 2


@dataclass
class Column:
    """A built exchange matrix. All heating rates are in K s^-1."""
    atm: Atmosphere
    T_reference: np.ndarray
    T_bottom: float
    nu: np.ndarray                  # bin centres [cm^-1]
    M: np.ndarray                   # (bins, edges, layers)
    m_bottom: np.ndarray            # (bins, edges)
    _C: np.ndarray = field(init=False, repr=False)
    _c_bottom: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        inv_heat_capacity = 1.0 / (CP * self.atm.mass_per_area)
        # A layer gains (net upward flux at its bottom) - (net upward flux at its top)
        self._C = (self.M[:, 1:, :] - self.M[:, :-1, :]) * inv_heat_capacity[None, :, None]
        self._c_bottom = (self.m_bottom[:, 1:] - self.m_bottom[:, :-1]) * inv_heat_capacity

    def net_flux(self, T: np.ndarray) -> np.ndarray:
        """Net upward thermal flux at layer edges [W m^-2]."""
        B = planck_flux(self.nu, T)
        Bb = planck_flux(self.nu, self.T_bottom)[0]
        return np.einsum("bel,lb->e", self.M, B) + Bb @ self.m_bottom

    def heating_rate(self, T: np.ndarray) -> np.ndarray:
        B = planck_flux(self.nu, T)
        Bb = planck_flux(self.nu, self.T_bottom)[0]
        return np.einsum("bij,jb->i", self._C, B) + Bb @ self._c_bottom

    def jacobian(self, T: np.ndarray) -> np.ndarray:
        """d(heating rate_i) / d(T_j) [s^-1], at fixed opacity."""
        return np.einsum("bij,jb->ij", self._C, planck_flux_dT(self.nu, T))

    def relaxation_time(self, T: np.ndarray, fwhm_scale_heights: float = 1.0) -> np.ndarray:
        """
        e-folding time [s] for damping a Gaussian temperature perturbation centred
        on each layer (Bezard et al. 2018, Eq. 7 and Section 4.2).
        """
        J = self.jacobian(T)
        lnp = np.log(self.atm.p_mid)
        sigma = fwhm_scale_heights / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        shapes = np.exp(-0.5 * ((lnp[:, None] - lnp[None, :]) / sigma) ** 2)
        return -1.0 / np.einsum("ij,ji->i", J, shapes)

    def integrate(
        self,
        T0: np.ndarray,
        t_end: float,
        dt: float,
        extra_heating: Callable[[float], np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Integrate dT/dt = heating_rate(T) + extra_heating(t) with a linearly
        implicit Euler step, which stays stable when the upper layers relax much
        faster than dt. Returns (times [s], temperatures (n_times, n_layers)).

        extra_heating(t) returns K/s per layer: solar heating, adiabatic heating, etc.
        """
        n = int(np.ceil(t_end / dt))
        h = t_end / n
        times = np.linspace(0.0, t_end, n + 1)
        out = np.empty((n + 1, len(T0)))
        out[0] = T0
        eye = np.eye(len(T0))
        for k in range(n):
            T = out[k]
            rhs = self.heating_rate(T)
            if extra_heating is not None:
                rhs = rhs + extra_heating(times[k + 1])
            out[k + 1] = T + np.linalg.solve(eye - h * self.jacobian(T), h * rhs)
        return times, out


def _bin_transmission(args) -> list[np.ndarray | None]:
    """Transmission matrices for one spectral bin, one per haze case (None if transparent)."""
    atm, T, lo, hi, tau_hazes, wing_cm, tau_min, n_angles = args[:8]
    width_scale = args[8] if len(args) > 8 else None
    n_edges = len(T) + 1

    # Far-IR Doppler widths need millions of points per bin. Transmission
    # integrals are additive, so work in sub-intervals to bound memory.
    n_sub = int(np.clip(np.ceil(400.0 / hi), 1, 40))
    sub_edges = np.linspace(lo, hi, n_sub + 1)
    Tms = [np.zeros((n_edges, n_edges)) for _ in tau_hazes]
    opaque = [bool(np.any(th > 0)) for th in tau_hazes]
    for a, z in zip(sub_edges[:-1], sub_edges[1:]):
        gas = _bin_optical_depth(atm, T, a, z, wing_cm, tau_min, width_scale)
        for c, th in enumerate(tau_hazes):
            if gas is None:
                dtau = th[:, None]
            else:
                dtau = gas + th[:, None]
                opaque[c] = True
            Tms[c] += _transmission_matrix(dtau, z - a, n_angles)
            del dtau
        del gas
    return [Tm if ok else None for Tm, ok in zip(Tms, opaque)]


def build_columns(
    atm: Atmosphere,
    T: np.ndarray,
    hazes: Sequence[np.ndarray | None],
    T_bottom: float | None = None,
    wing_cm: float = 0.5,
    tau_min: float = 1e-6,
    n_angles: int = 4,
    verbose: bool = False,
    workers: int = 1,
    width_scale: dict | None = None,
) -> list[Column]:
    """
    Build one exchange matrix per haze case (each as in Atmosphere.haze_k_cm),
    running the line-by-line gas calculation only once. With workers > 1 the
    spectral bins run in parallel processes; the calling script then needs an
    `if __name__ == "__main__":` guard.
    """
    T = np.asarray(T, float)
    n_layers = len(T)
    if len(atm.p_edges_mbar) != n_layers + 1:
        raise ValueError("T must have one value per layer (len(p_edges_mbar) - 1)")
    if np.any(np.diff(atm.p_edges_mbar) <= 0):
        raise ValueError("p_edges_mbar must increase downward")

    edges = np.arange(NU_MIN, NU_MAX + BIN_WIDTH, BIN_WIDTH)
    bins = list(zip(edges[:-1], edges[1:]))

    def tau_haze(haze, b):
        if haze is None:
            return np.zeros(n_layers)
        k = haze if haze.ndim == 1 else haze[:, b]
        return k * np.abs(np.diff(atm.z_edges_km)) * 1e5

    jobs = [(atm, T, lo, hi, [tau_haze(h, b) for h in hazes], wing_cm, tau_min, n_angles, width_scale)
            for b, (lo, hi) in enumerate(bins)]

    results: list = [None] * len(jobs)
    started = time.perf_counter()

    def report(done: int) -> None:
        if verbose:
            minutes = (time.perf_counter() - started) / 60
            print(f"  {done:2d}/{len(jobs)} spectral bins done  ({minutes:5.1f} min)", flush=True)

    if workers <= 1:
        for b, job in enumerate(jobs):
            results[b] = _bin_transmission(job)
            report(b + 1)
    else:
        # Fetch any missing HITRAN files here, so workers do not race to download them.
        for iso in ISOTOPOLOGUES:
            if iso.gas in atm.vmr:
                load_lines(iso.hitran_id)
                _partition_table(iso.hitran_id)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_bin_transmission, job): b for b, job in enumerate(jobs)}
            for done, fut in enumerate(as_completed(futures), 1):
                results[futures[fut]] = fut.result()
                report(done)

    columns = []
    for c in range(len(hazes)):
        nu, Ms, mbs = [], [], []
        for (lo, hi), res in zip(bins, results):
            if res[c] is None:
                continue
            M, mb = net_flux_matrix(res[c])
            nu.append(0.5 * (lo + hi))
            Ms.append(M)
            mbs.append(mb)
        if not nu:
            raise ValueError("No opacity in any spectral bin")
        columns.append(Column(atm, T.copy(), float(T[-1] if T_bottom is None else T_bottom),
                              np.array(nu), np.array(Ms), np.array(mbs)))
    return columns


def build_column(atm: Atmosphere, T: np.ndarray, **kwargs) -> Column:
    """Run the line-by-line calculation and return the exchange matrix."""
    return build_columns(atm, T, [atm.haze_k_cm], **kwargs)[0]


def integrate_with_rebuild(
    atm: Atmosphere,
    T0: np.ndarray,
    t_end: float,
    dt: float,
    max_drift_K: float = 10.0,
    T_bottom: float | None = None,
    extra_heating: Callable[[float], np.ndarray] | None = None,
    builder: Callable[..., Column] = build_column,
    **build_kwargs,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """
    As Column.integrate, but the line-by-line opacity is recomputed whenever any
    layer has moved more than max_drift_K from the temperature it was last built
    at. T_bottom stays at its initial value across rebuilds. Layer altitudes, gas
    abundances and haze are not updated.

    Returns (times [s], temperatures (n_times, n_layers), rebuild times [s]).
    """
    T0 = np.asarray(T0, float)
    T_bottom = float(T0[-1] if T_bottom is None else T_bottom)
    n = int(np.ceil(t_end / dt))
    times = np.linspace(0.0, t_end, n + 1)
    out = np.empty((n + 1, len(T0)))
    out[0] = T0
    rebuilds: list[float] = []
    col = builder(atm, T0, T_bottom=T_bottom, **build_kwargs)
    for k in range(n):
        if np.abs(out[k] - col.T_reference).max() > max_drift_K:
            col = builder(atm, out[k].copy(), T_bottom=T_bottom, **build_kwargs)
            rebuilds.append(float(times[k]))
        heat = None
        if extra_heating is not None:
            heat = lambda t, t0=times[k]: extra_heating(t0 + t)
        out[k + 1] = col.integrate(out[k], times[k + 1] - times[k], dt, heat)[1][-1]
    return times, out, rebuilds


def hydrostatic_altitude(
    p_edges_mbar: np.ndarray, T_layers: np.ndarray, anchor_p_mbar: float, anchor_z_km: float,
) -> np.ndarray:
    """
    Altitude [km] of each pressure edge for isothermal layers in hydrostatic balance,
    with gravity varying as 1/r^2 and one level pinned at (anchor_p_mbar, anchor_z_km).
    The anchor should be deep enough that its altitude does not change over the run.

    Use this to read model output at a fixed altitude as the column cools and
    contracts. Layer optical depths are tied to pressure and need no such update.
    """
    p = np.asarray(p_edges_mbar, float)
    lnp = np.log(p)
    # With 1/r^2 gravity, geopotential height h = R z / (R + z) is linear in ln p per layer
    dh = 8.314462618 * np.asarray(T_layers, float) / (MU_AIR * G0) / 1e3 * np.diff(lnp)
    h = np.concatenate([[0.0], -np.cumsum(dh)])
    h_anchor = R_TITAN_KM * anchor_z_km / (R_TITAN_KM + anchor_z_km)
    h += h_anchor - np.interp(np.log(anchor_p_mbar), lnp, h)
    return R_TITAN_KM * h / (R_TITAN_KM - h)
