"""
Created on Sun Nov 29 2026

@author: Pranab JD, Claude AI

Decaying kinetic turbulence -- species heating, pressure-strain channels and pressure anisotropy.

Usage:

    input="/scratch/project_465002528/pjd/turbulence/fields/"
    output="/scratch/project_465002528/pjd/turbulence/plots/"

    srun python3 ../postprocessing/Plot_heating_anisotropy.py "$input" "$output" --Lx 500.0 --Ly 500.0 --larmor0 1.414 --mass-ratio 100 --stats ../stats.csv

    Required:  --Lx, --Ly (--Lz for 3D), --larmor0, --mass-ratio        (see analysis_module.add_common_arguments)
    Optional:  --skindepth0, --b-guide, --params, --u-rms, --t-eddy, --per-frame, --list-vars
               --J-from   "data" (default) / "curl": J for the electron velocity and the current-sheet masks
               --stats    Entity stats CSV: adds Q_2/Q_1 from the TOTAL kinetic energy (T00_s - Rho_s) to the summary

Required output (TOML [output.fields] quantities):  "N" or "N_1" + "N_2",  "B",  "Tij_1", "Tij_2",  "V_2" (and/or "V_1"),
plus "J" or nothing (J = AMP curl B, filtered like the dump, is used when J is absent).
Optional: "Nppc" (or "Nppc_1", "Nppc_2"): particles per cell, for the noise floor of the flow energy (K_flow_noise).

Physics (non-relativistic moments; species s, c = 1, code units)
----------------------------------------------------------------
    Mass density           rho_s = m_s n_s                         (n_s from fN_s, else n_s = fN / 2: quasi-neutral, equal densities)
    Species velocity       V_s from fVi_s; a missing one from  J = sum_s q_s n_s V_s  ->  V_1 = (J - q_2 n_2 V_2) / (q_1 n_1)
    Relativistic fluid decomposition (each species, V_s = fluid 3-velocity, Gamma = 1/sqrt(1 - V^2), n = lab density, n' = n/Gamma):
      with T00_s in the dump (exact for an isotropic-pressure fluid, no assumption on the distribution):
        p = (tr T - T00 V^2) / (3 + V^2),   P_ij = T_ij - (T00 + p) V_i V_j          [(e + p) Gamma^2 = T00 + p]
        E_th = (T00 + p)(1 - V^2) - p - n' m      (rest-frame internal energy),   K_total = T00 - n m,   K_bulk = K_total - E_th
      without T00_s (Maxwell-Juttner closure, iterated):
        theta = p Gamma / (n m),  h = <gamma>(theta) + theta,   P_ij = T_ij - n m h Gamma V_i V_j
        E_th = n' m (<gamma> - 1),   K_bulk = n' m (Gamma - 1)(h (Gamma + 1) - 1),   K_total = E_th + K_bulk
      Both reduce to P = T - rho V V, E_th = tr(P)/2, K_bulk = rho V^2/2 for theta, V << 1. Hot electrons (theta ~ 0.5) need them:
      the bulk inertia is the enthalpy h m (h = 2.55 at theta = 0.5), not m, and the heat capacity is d<gamma>/dtheta = 2.48, not 3/2.
    Pressure-strain        -(P_s . grad) . V_s = -p_s theta_s - Pi_s : D_s
                           p = tr P / 3,  theta = div V,  Pi = P - p I,  D = (grad V + grad V^T)/2 - theta I / 3   (Pi:D = Pi_ij d_i V_j)
    Closure (periodic box) d<E_th,s>/dt = <-(P_s . grad) . V_s>       (exact non-relativistically; to O(V^2) for relativistic temperatures)
    Anisotropy             p_par = b.P.b,  p_perp = (tr P - p_par) / 2,  b = B/|B|  (local field)
                           beta_par,s = 2 p_par,s / (sigma0 |B|^2)   (partial pressure of species s, as in the instability thresholds)
    Single-fluid flow      I_s = relativistic inertia of species s ((e + p) Gamma^2; -> m_s n_s non-relativistically),  momentum M = sum_s I_s V_s
                           K_flow = <|M|^2 / (2 sum_s I_s)>  (-> <rho |V_cm|^2 / 2>): the flow energy WITHOUT the counter-drift of the current carriers,
                           sum_s I_s |V_s - V_cm|^2 / 2, which sum_s K_bulk_s contains
    Noise floor            a cell mean of N particles has variance (v_th^2)/N, so K_flow carries  K_flow_noise = <sum_s (I_s / I) E_th,s / N_s>,
                           N_s = Nppc_s x MOMENT_SMOOTHING_CELLS^D (particles entering one moment; equal stencil weights assumed)
    Cross-helicity         energy-weighted ingredients for Energetics.py:  cross_flow_dB = <M . dB / sqrt(sum_s I_s)> = <sqrt(I) V_cm . dB>,
                           dB_squared = <|dB|^2>,  dB = B - <B>;   sigma_c = 2 sqrt(sigma0) cross_flow_dB / (2 (K_flow - K_flow_noise) + sigma0 dB_squared)

    Cells where a reconstructed |V_s| >= VELOCITY_CAP (noise in J / n_e) are clipped to VELOCITY_CAP; their fraction is reported.
    Recommended for hot-electron runs: dump "V_1" (V_e then does not depend on J) and "T00_1", "T00_2" (exact internal energies).

Instability thresholds and the regulation test
----------------------------------------------
    Curves: isocontours of constant maximum growth rate gamma_m from linear theory (bi-Maxwellian), p_perp/p_par = 1 + a / (beta_par - beta_0)^b
      ions:       Verscharen et al. (2016, ApJ 831, 128), Table 1: gamma_m = 1e-3 and 1e-2 Omega_p (black and red);
                  protons + electrons, T_par,e = T_par,p, isotropic electrons (closer to T_e = T_i runs than Hellinger et al. 2006, beta_e = 1)
      electrons:  whistler (Gary & Wang 1996; gamma_m = 1e-2 Omega_ce as quoted, verify), electron firehose (Gary & Nishimura 2003; gamma_m not checked)
    The fits assume a real mass ratio, omega_pe >> Omega_ce and non-relativistic species: they are guides, not exact limits, for other parameters.
    Time: an instability acts only if gamma_m t >~ a few. Compare gamma_m with Omega_ci t_run (ions) before reading a crossing as "unstable".
    2D with B0 out of the plane: k is nearly perpendicular to B, so parallel-propagating modes (proton cyclotron, parallel firehose, whistler)
    are suppressed; their curves are drawn faded and their legend entries say so (PARALLEL_MODES_SUPPRESSED).
    Regulation test (brazil_fluctuations.png): the mean (dB_par/|B|)^2 and (dB_perp/|B|)^2 of the magnetic fluctuations at wavelengths shorter
    than FLUCTUATION_WAVELENGTH_DE, in each Brazil bin (Bale et al. 2009-style). dB = B - B_low on the block grid (periodic Gaussian low-pass),
    dB_par along the low-passed field. Active instabilities show up as enhanced power at and beyond their curves (mirror: dB_par; firehose: dB_perp).

Outputs
-------
    heating_anisotropy_2D_NNNNNNNNN.png   per species (rows): T_s / (m_s c^2) (electrons in m_e c^2, ions in m_i c^2), log10(p_perp/p_par),
                                          -p theta (compressive), -Pi:D (incompressible), Brazil plot.  p_par, p_perp: along / across the LOCAL b = B/|B|
    heating_anisotropy.txt                one row per dump (columns listed in its header); threshold fractions: beyond_<instability>[_g<gamma_m>]_<s>;
                                          single fluid: K_flow, K_flow_noise, inertia_mean (<sum_s I_s>), cross_flow_dB, dB_squared
    heating_anisotropy_summary.png        closure, Q_2/Q_1 (internal vs total), channels, current-sheet share, anisotropy, threshold fractions
    brazil_time_integrated.png            Brazil plots summed over all snapshots
    brazil_fluctuations.png               mean ion-scale fluctuation power per Brazil bin (all snapshots), with the threshold curves

    Box means are full-resolution plane means (2D: the box). Maps and Brazil plots use BLOCK_DE x BLOCK_DE [d_e] block averages
    of the moments (P, n, B), so particle noise does not widen the anisotropy distribution; the pressure-strain maps are block
    averages of the full-resolution products. Derivatives are periodic centred differences, which do not multiply a cell's noise by itself.

Parallelisation
---------------
    Snapshots round-robin over MPI ranks; each dump is read once. The ranks keep block-averaged maps and histograms only, then
    exchange time series (allgather), colour limits (allgather) and Brazil histograms (reduce) before plotting their own snapshots.
    Memory: about 35 full-resolution float32 planes per rank (~8 GB at 7500^2, more with J from curl B): choose ranks per node accordingly.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
from mpi4py import MPI
from adios2 import Stream
import argparse, os
from time import perf_counter
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from analysis_module import (add_common_arguments, check_common_arguments, RunSetup, list_variables, step_from_fname, read_time, grid_sizes, read_plane, read_current, species_state, mean_lorentz_factor, read_stats_csv, block_size, block_average, centred_derivative, parse_colour_limits, accumulate_extrema, merge_extrema, limits_from_extrema, print_limits, draw_map)

#! ============================================================
#! Settings
#! ============================================================
BLOCK_DE        = 1.0                     #! maps and Brazil plots: block averages over BLOCK_DE x BLOCK_DE [d_e]
AUTO_PERCENTILE = 99.5                    #! automatic colour limits: this percentile over ALL snapshots
SHEET_THRESHOLDS = (2.0, 3.0, 4.0)        #! current sheets: |J| > n J_rms (plane), for each n
DENSITY_FLOOR   = 1.0e-3                  #! n_s floored at DENSITY_FLOOR x <n_s> where it divides (velocity reconstruction)
VELOCITY_CAP    = 0.99                    #! [c] reconstructed |V_s| above this (unphysical, from noise) is clipped; the fraction is reported
MOMENT_SMOOTHING_CELLS = 1                #! moment smoothing width [cells] in the TOML (1: none); particles per moment = Nppc x this^D
JUTTNER_TOLERANCE  = 1.0e-8               #! without T00_s: iterate the enthalpy subtraction until max relative change < this
JUTTNER_MAX_ITERATIONS = 40               #!   (converges ~x3 per iteration at |V| = 0.5 c, faster for slower flows)

#! Brazil plot bins: log10(beta_par) and log10(p_perp / p_par)
BRAZIL_LOG_BETA  = (-3.0, 2.0, 120)
BRAZIL_LOG_RATIO = (-1.0, 1.0, 120)

#! Instability thresholds, p_perp/p_par = 1 + a / (beta_par - beta_0)^b  ->  (label, gamma_m, a, b, beta_0, line style, propagation)
#!   gamma_m:      maximum growth rate of the isocontour [cyclotron frequency of the species]; None: not stated by the source
#!   a > 0:        unstable above the curve (cyclotron, mirror, whistler); a < 0: below (firehose)
#!   propagation:  "parallel" (k || B: suppressed in 2D with B0 out of the plane), "oblique", "unknown"
ANISOTROPY_THRESHOLDS = {
    "ion": [                                                                                     #! Verscharen et al. (2016, ApJ 831, 128), Table 1
        ("proton cyclotron",  1e-3,  0.437, 0.428, -0.003, "-",  "parallel"),
        ("mirror",            1e-3,  0.801, 0.763, -0.063, "--", "oblique"),
        ("parallel firehose", 1e-3, -0.497, 0.566,  0.543, "-.", "parallel"),
        ("oblique firehose",  1e-3, -1.390, 1.005, -0.111, ":",  "oblique"),
        ("proton cyclotron",  1e-2,  0.649, 0.400,  0.0,   "-",  "parallel"),
        ("mirror",            1e-2,  1.040, 0.633, -0.012, "--", "oblique"),
        ("parallel firehose", 1e-2, -0.647, 0.583,  0.713, "-.", "parallel"),
        ("oblique firehose",  1e-2, -1.447, 1.000, -0.148, ":",  "oblique"),
    ],
    "electron": [
        ("whistler",          1e-2,  0.36,  0.55,   0.0,   "-",  "parallel"),                    #! Gary & Wang (1996); gamma_m as quoted (verify)
        ("electron firehose", None, -1.29,  0.97,   0.0,   "--", "unknown"),                     #! Gary & Nishimura (2003); gamma_m not checked
    ],
    "pair": [],                                                                                  #! none by default: the fits above assume an electron-proton plasma
}
GROWTH_RATE_COLOURS = {1e-3: "k", 1e-2: "tab:red"}   #! curve colour per gamma_m (others, and None: black)
PARALLEL_MODES_SUPPRESSED = None          #! True: B0 out of the simulation plane, parallel-propagating modes drawn faded; None -> True in 2D, False in 3D

#! Regulation test: mean magnetic fluctuation power per Brazil bin
FLUCTUATION_WAVELENGTH_DE = 30.0          #! [d_e] keep wavelengths shorter than this (half-power point of the Gaussian high-pass); ~ a few rho_i
FLUCTUATION_MIN_COUNT     = 20            #! brazil_fluctuations.png: bins with fewer block cells (all snapshots) are left blank

#! Colour limits, as they appear on the colourbar; None -> automatic (the log prints the limits used)
COLOUR_LIMITS = {
    "temperature_1": None,    #! electron temperature T_e / (m_e c^2):               (LOW, HIGH)
    "temperature_2": None,    #! ion T_i / (m_i c^2), or positron T / (m_e c^2):     (LOW, HIGH)
    "anisotropy":  None,      #! log10(p_perp / p_par):                V -> [-V, V]
    "p_theta":     None,      #! -p theta:                             V -> [-V, V]      [n0 m_e c^2 per code time]
    "PiD":         None,      #! -Pi:D:                                V -> [-V, V]      [n0 m_e c^2 per code time]
}

#! curl-B J filter: None -> read from Simulation_params.txt ("Current filter passes", "Resolution")
CURRENT_FILTER_PASSES = None
SIMULATION_RESOLUTION = None

TENSOR_COMPONENTS = ((1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3))      #! Entity's Tij_s: i <= j

#! ============================================================
#! Arguments and run setup
#! ============================================================
comm = MPI.COMM_WORLD

parser = argparse.ArgumentParser(description="Species heating, pressure-strain and anisotropy")
add_common_arguments(parser)
parser.add_argument("--J-from", type=str, default="data", choices=["data", "curl"], dest="J_from", help="J from the dump (AMP curl(B) if absent) or always AMP curl(B)")
parser.add_argument("--stats",  type=str, default=None, help="Entity stats CSV for Q_2/Q_1 from the total kinetic energy")
args = parser.parse_args()
check_common_arguments(parser, args)
if args.stats is not None and not os.path.isfile(args.stats):
    parser.error(f"--stats: {args.stats} not found")

setup = RunSetup(args, comm, filter_passes=CURRENT_FILTER_PASSES, simulation_resolution=SIMULATION_RESOLUTION)

if args.list_vars:
    if setup.rank == 0:
        print("\n".join(list_variables(setup.files[0])), flush=True)
    raise SystemExit(0)

SPECIES        = (1, 2)
SPECIES_SYMBOL = {1: "e", 2: "i"} if setup.is_electron_ion else {1: "e^-", 2: "e^+"}
SPECIES_KIND   = {1: "electron", 2: "ion"} if setup.is_electron_ion else {1: "pair", 2: "pair"}
SPECIES_COLOUR = {1: "tab:blue", 2: "tab:red"}

#! parallel-propagating modes need k || B; in 2D with B0 out of the plane, k is nearly perpendicular to B
PARALLEL_SUPPRESSED = (not setup.is_3d) if PARALLEL_MODES_SUPPRESSED is None else bool(PARALLEL_MODES_SUPPRESSED)

#! ============================================================
#! Panels: (label, kind, cmap, group); one row per species
#! ============================================================
SPECIES_MASS_SYMBOL = {1: "m_e", 2: ("m_i" if setup.is_electron_ion else "m_e")}     #! each species' temperature in its own rest-mass energy

def species_panels(s):
    symbol = SPECIES_SYMBOL[s]
    return [(rf"$T_{{{symbol}}}$ [${SPECIES_MASS_SYMBOL[s]} c^2$]",                "log", "inferno", f"temperature_{s}"),
            (rf"$\log_{{10}}(p_{{\perp,{symbol}}}/p_{{\parallel,{symbol}}})$",   "div", "seismic", "anisotropy"),
            (rf"$-p_{{{symbol}}}\theta_{{{symbol}}}$",                            "div", "seismic", "p_theta"),
            (rf"$-\Pi_{{{symbol}}}:\mathsf{{D}}_{{{symbol}}}$",                   "div", "seismic", "PiD")]

PANELS     = {s: species_panels(s) for s in SPECIES}
ALL_PANELS = [panel for s in SPECIES for panel in PANELS[s]]
PANEL_UNITS = {"temperature_1": "", "temperature_2": "", "anisotropy": "", "p_theta": r"[$n_0 m_e c^2 / t$]", "PiD": r"[$n_0 m_e c^2 / t$]"}
USER_LIMITS = parse_colour_limits(COLOUR_LIMITS, ALL_PANELS)

#! ============================================================
#! Thresholds: names, legend entries, suppression
#! ============================================================
def threshold_key(label, growth_rate):
    #* column-name fragment, e.g. "mirror_g1e-02"; a threshold without a stated growth rate keeps the bare label
    return label.replace(" ", "_") + (f"_g{growth_rate:.0e}" if growth_rate is not None else "")

def is_suppressed(propagation):
    #* parallel-propagating modes are suppressed when k cannot be along B (2D, B0 out of the plane)
    return PARALLEL_SUPPRESSED and propagation == "parallel"

def threshold_legend(label, growth_rate, propagation):
    #* legend entry: label, gamma_m as a power of ten, and the 2D suppression
    text = label
    if growth_rate is not None:
        text += rf", $\gamma_m = 10^{{{int(round(np.log10(growth_rate)))}}}$"
    if is_suppressed(propagation):
        text += " (suppressed in 2D)"
    return text

#! ============================================================
#! Time-series columns (one row per dump)
#! ============================================================
COLUMNS = ["time"]
for s in SPECIES:
    COLUMNS += [f"E_th_{s}", f"K_bulk_{s}", f"K_total_{s}", f"p_par_{s}", f"p_perp_{s}", f"neg_p_theta_{s}", f"neg_PiD_{s}", f"pressure_strain_{s}", f"temperature_{s}", f"clipped_velocity_{s}"]
COLUMNS += ["K_flow", "K_flow_noise", "inertia_mean", "cross_flow_dB", "dB_squared"]          #! single fluid (both species needed)
for n in SHEET_THRESHOLDS:
    COLUMNS += [f"sheet_area_{n:g}"] + [f"sheet_{quantity}_{s}_{n:g}" for s in SPECIES for quantity in ("neg_p_theta", "neg_PiD")]
for s in SPECIES:
    COLUMNS += [f"beyond_{threshold_key(label, growth_rate)}_{s}" for label, growth_rate, *_ in ANISOTROPY_THRESHOLDS[SPECIES_KIND[s]]]

def thresholds_summary(s):
    entries = [f"{label}" + (f" ({growth_rate:.0e})" if growth_rate is not None else "") + (" [suppressed]" if is_suppressed(propagation) else "") for label, growth_rate, _a, _b, _beta_0, _style, propagation in ANISOTROPY_THRESHOLDS[SPECIES_KIND[s]]]
    return ", ".join(entries) or "none"

setup.print_summary([f"J requested from    = {'the dump (AMP curl(B) if absent)' if args.J_from == 'data' else 'AMP curl(B)'}",
                     f"Species             = 1: {setup.species_name[1]}, 2: {setup.species_name[2]}   (q = {setup.species_charge[1]:+g}, {setup.species_charge[2]:+g};  m = {setup.species_mass[1]:g}, {setup.species_mass[2]:g})",
                     f"Current sheets      = |J| > {', '.join(f'{n:g}' for n in SHEET_THRESHOLDS)} x J_rms",
                     f"Thresholds drawn    = species 1: {thresholds_summary(1)};  species 2: {thresholds_summary(2)}",
                     f"Parallel modes      = {'suppressed (2D, B0 out of the plane): drawn faded' if PARALLEL_SUPPRESSED else 'allowed'}",
                     f"Fluctuation test    = wavelengths < {FLUCTUATION_WAVELENGTH_DE:g} d_e, bins with >= {FLUCTUATION_MIN_COUNT} block cells",
                     f"Stats file          = {args.stats if args.stats else 'none (no total-energy Q_2/Q_1 from the stats)'}"])

BETA_EDGES  = np.linspace(*BRAZIL_LOG_BETA[:2],  BRAZIL_LOG_BETA[2] + 1)
RATIO_EDGES = np.linspace(*BRAZIL_LOG_RATIO[:2], BRAZIL_LOG_RATIO[2] + 1)
BRAZIL_SHAPE = (len(BETA_EDGES) - 1, len(RATIO_EDGES) - 1)

#! ============================================================
#! Pass 1: read each local dump once
#! ============================================================
def threshold_ratio(beta_par, a, b, beta_0):
    #* p_perp/p_par on the threshold curve; NaN where beta_par <= beta_0
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(beta_par > beta_0, 1.0 + a / np.power(np.maximum(beta_par - beta_0, 1e-30), b), np.nan)

def gaussian_lowpass_periodic(field, sigma_cells):
    #* periodic Gaussian low-pass of a 2D array via FFT: transfer exp(-k^2 sigma^2 / 2), k in rad per array cell, sigma in array cells
    ky = 2.0 * np.pi * np.fft.fftfreq(field.shape[0])
    kx = 2.0 * np.pi * np.fft.rfftfreq(field.shape[1])
    transfer = np.exp(-0.5 * sigma_cells**2 * (ky[:, None]**2 + kx[None, :]**2))
    return np.fft.irfft2(np.fft.rfft2(field.astype(np.float64)) * transfer, s=field.shape)

#! Gaussian half-power point: exp(-k^2 sigma^2 / 2) = 1/2 at k sigma = sqrt(2 ln 2)  ->  sigma = lambda_c sqrt(2 ln 2) / (2 pi)
FLUCTUATION_SIGMA_BLOCKS = (FLUCTUATION_WAVELENGTH_DE / BLOCK_DE) * np.sqrt(2.0 * np.log(2.0)) / (2.0 * np.pi)

def analyse_snapshot(fname):
    missing, notes = set(), set()
    scalars = {column: float("nan") for column in COLUMNS}
    panels  = {}
    histograms = {s: np.zeros(BRAZIL_SHAPE, dtype=np.int64) for s in SPECIES}
    fluctuation_sums = {s: {"par": np.zeros(BRAZIL_SHAPE), "perp": np.zeros(BRAZIL_SHAPE)} for s in SPECIES}       #! sum of (dB/|B|)^2 per Brazil bin

    with Stream(fname, "r") as stream:
        next(stream.steps())
        t_code     = read_time(stream)
        Nx, Ny, Nz = grid_sizes(stream)
        k_mid      = (Nz // 2) if Nz is not None else 0
        scalars["time"] = t_code

        Bx, By, Bz = (read_plane(stream, name, Nx, Ny, Nz, k_mid, missing) for name in ("fB1", "fB2", "fB3"))
        current = read_current(stream, setup, Nx, Ny, Nz, k_mid, missing, J_from=args.J_from)                       #! (Jx, Jy, Jz, source): masks and V_e
        densities, velocities, current = species_state(stream, setup, Nx, Ny, Nz, k_mid, missing, notes, J_from=args.J_from, current=current, density_floor=DENSITY_FLOOR)
        J_source = current[3]

        #! 3D: velocities on the neighbouring planes for d/dz
        velocities_above, velocities_below = None, None
        if Nz is not None:
            _, velocities_above, _ = species_state(stream, setup, Nx, Ny, Nz, k_mid + 1, missing, notes, J_from=args.J_from, density_floor=DENSITY_FLOOR)
            _, velocities_below, _ = species_state(stream, setup, Nx, Ny, Nz, k_mid - 1, missing, notes, J_from=args.J_from, density_floor=DENSITY_FLOOR)

        tensors = {}
        for s in SPECIES:
            probe = set()
            components = {pair: read_plane(stream, f"fT{pair[0]}{pair[1]}_{s}", Nx, Ny, Nz, k_mid, probe) for pair in TENSOR_COMPONENTS}
            missing |= probe
            tensors[s] = None if probe else components
        energy_densities = {s: read_plane(stream, f"fT00_{s}", Nx, Ny, Nz, k_mid, set()) for s in SPECIES}      #! optional: exact internal energy

        #! optional: particles per cell for the noise floor of the flow energy; per species, else all species split equally
        particles_per_cell = {s: read_plane(stream, f"fNppc_{s}", Nx, Ny, Nz, k_mid, set()) for s in SPECIES}
        if any(count is None for count in particles_per_cell.values()):
            all_species_count  = read_plane(stream, "fNppc", Nx, Ny, Nz, k_mid, set())
            particles_per_cell = {s: (None if all_species_count is None else all_species_count / float(len(SPECIES))) for s in SPECIES}
            if all_species_count is not None:
                notes.add("Nppc of all species split equally between the species (dump Nppc_1, Nppc_2 to avoid this)")

    block    = block_size(setup, Nx, Ny, BLOCK_DE)
    have_B   = Bx is not None and By is not None and Bz is not None
    spacing  = {1: setup.Lx / Nx, 2: setup.Ly / Ny, 3: (setup.Lz / Nz if Nz is not None else None)}
    n_cells  = float(Nx * Ny)

    #! local field direction (full resolution and block-averaged)
    fluctuation_par, fluctuation_perp = None, None
    if have_B:
        B_squared = Bx.astype(np.float64)**2 + By**2 + Bz**2
        B_unit    = [component / np.sqrt(B_squared) for component in (Bx, By, Bz)]
        B_block   = [block_average(component, block) for component in (Bx, By, Bz)]
        B_block_squared = B_block[0].astype(np.float64)**2 + B_block[1]**2 + B_block[2]**2
        B_block_unit    = [component / np.sqrt(B_block_squared) for component in B_block]

        #! regulation test, block grid:  dB = B - B_low (periodic Gaussian low-pass),  dB_par = dB . B_low / |B_low|,  dB_perp^2 = |dB|^2 - dB_par^2
        B_low = [gaussian_lowpass_periodic(component, FLUCTUATION_SIGMA_BLOCKS) for component in B_block]
        B_low_squared = B_low[0]**2 + B_low[1]**2 + B_low[2]**2
        dB = [B_block[i].astype(np.float64) - B_low[i] for i in range(3)]
        with np.errstate(invalid="ignore", divide="ignore"):
            dB_par = (dB[0] * B_low[0] + dB[1] * B_low[1] + dB[2] * B_low[2]) / np.sqrt(B_low_squared)
            fluctuation_par  = dB_par**2 / B_low_squared                                                          #! (dB_par / |B_low|)^2
            fluctuation_perp = np.maximum(dB[0]**2 + dB[1]**2 + dB[2]**2 - dB_par**2, 0.0) / B_low_squared       #! (dB_perp / |B_low|)^2
        del B_low, B_low_squared, dB, dB_par
        if Nz is not None:
            notes.add("fluctuation test: in-plane Gaussian high-pass of the mid-plane (3D)")

    #! current-sheet masks on the plane:  |J| > n J_rms
    sheet_masks = {}
    if J_source is not None:
        J_magnitude = np.sqrt(current[0].astype(np.float64)**2 + current[1]**2 + current[2]**2)
        J_rms = float(np.sqrt(np.mean(J_magnitude**2)))
        for n in SHEET_THRESHOLDS:
            sheet_masks[n] = J_magnitude > n * J_rms
            scalars[f"sheet_area_{n:g}"] = float(np.mean(sheet_masks[n]))
        del J_magnitude

    #! single-fluid accumulators (float32 planes):  M = sum_s I_s V_s,  I = sum_s I_s,  noise numerator sum_s I_s E_th,s / N_s
    flow_momentum, flow_inertia, flow_noise_numerator, flow_species = None, None, None, 0
    noise_available = all(particles_per_cell[s] is not None for s in SPECIES)
    stencil_factor  = float(MOMENT_SMOOTHING_CELLS) ** (3 if Nz is not None else 2)

    for s in SPECIES:
        density, velocity, tensor = densities[s], velocities[s], tensors[s]
        if density is None or velocity is None or tensor is None:
            continue
        mass = setup.species_mass[s]

        #! relativistic fluid decomposition: P_ij = T_ij - (inertia) V_i V_j,  inertia = (e + p) Gamma^2 (T00) or n m h Gamma (Juttner)
        speed_squared = velocity[0].astype(np.float64)**2 + velocity[1]**2 + velocity[2]**2
        clipped       = speed_squared >= VELOCITY_CAP**2                                         #! unphysical reconstructed |V_s| >= c (noise)
        speed_squared = np.minimum(speed_squared, VELOCITY_CAP**2)
        lorentz       = 1.0 / np.sqrt(1.0 - speed_squared)
        trace_T       = tensor[(1, 1)].astype(np.float64) + tensor[(2, 2)] + tensor[(3, 3)]
        rest_mass     = mass * density / lorentz                                                 #! n' m, rest-frame mass density
        T00           = energy_densities[s]
        if T00 is not None:
            pressure_iso = (trace_T - T00 * speed_squared) / (3.0 + speed_squared)               #! p = (tr T - T00 V^2) / (3 + V^2)
            inertia      = T00 + pressure_iso                                                    #! (e + p) Gamma^2
            internal     = inertia * (1.0 - speed_squared) - pressure_iso - rest_mass            #! e - n' m
            kinetic      = T00 - mass * density                                                  #! T00 - n m  (= stats T00_s - Rho_s locally)
            notes.add(f"species {s}: relativistic decomposition from T00_{s}")
        else:
            #! the closure divides by n_s: empty or near-empty cells (n_s <= DENSITY_FLOOR <n_s>, or non-finite moments) keep the rest-mass inertia
            density64    = np.nan_to_num(density.astype(np.float64), nan=0.0)
            mean_density = float(np.mean(density64))
            occupied     = np.isfinite(density) & np.isfinite(trace_T) & (density64 > DENSITY_FLOOR * mean_density)
            if not np.all(occupied):
                notes.add(f"species {s}: up to {int(np.sum(~occupied))} cells with n_s <= {DENSITY_FLOOR:g} <n_s> or non-finite moments (min n_s = {float(np.min(density64)):.3g}); Juttner closure skipped there")
            mass_density = mass * density64
            inertia      = mass_density.copy()                                                    #! first guess: rest-mass inertia (h = 1)

            #! fixed point on the occupied cells only; converged cells drop out, so later iterations are cheap
            inertia_flat, trace_flat, speed_flat, lorentz_flat, mass_flat = (array.reshape(-1) for array in (inertia, trace_T, speed_squared, lorentz, mass_density))
            active = np.flatnonzero(occupied)
            change = 0.0
            for iteration in range(JUTTNER_MAX_ITERATIONS):
                if active.size == 0:
                    break
                pressure_active = (trace_flat[active] - inertia_flat[active] * speed_flat[active]) / 3.0
                theta_active    = np.maximum(pressure_active, 0.0) * lorentz_flat[active] / mass_flat[active]       #! rest-frame kT / (m c^2)
                new_inertia     = mass_flat[active] * (mean_lorentz_factor(theta_active) + theta_active) * lorentz_flat[active]   #! n m h Gamma
                relative_change = np.abs(new_inertia - inertia_flat[active]) / new_inertia
                inertia_flat[active] = new_inertia
                change = float(relative_change.max())
                active = active[relative_change >= JUTTNER_TOLERANCE]
            if active.size:
                notes.add(f"species {s}: {active.size} cells not converged after {JUTTNER_MAX_ITERATIONS} Juttner iterations (max relative change {change:.1e})")

            #! p, theta, <gamma>, h consistent with the final inertia (theta = 0 in skipped cells)
            pressure_iso = (trace_T - inertia * speed_squared) / 3.0
            theta = np.zeros_like(trace_T)
            theta[occupied] = np.maximum(pressure_iso[occupied], 0.0) * lorentz[occupied] / mass_density[occupied]
            mean_gamma = mean_lorentz_factor(theta)
            enthalpy   = mean_gamma + theta
            rest_mass  = mass_density / lorentz
            internal   = np.where(occupied, rest_mass * (mean_gamma - 1.0), 1.5 * np.maximum(np.nan_to_num(pressure_iso), 0.0))   #! n' m (<gamma> - 1); skipped cells: 3p/2
            kinetic    = np.where(occupied, internal + rest_mass * (lorentz - 1.0) * (enthalpy * (lorentz + 1.0) - 1.0), internal)
            notes.add(f"species {s}: relativistic decomposition with a Maxwell-Juttner closure (no T00_{s})")
            del theta, mean_gamma, enthalpy, density64, mass_density, occupied
        pressure_tensor = {(i, j): (tensor[(i, j)] - inertia * velocity[i - 1] * velocity[j - 1]).astype(np.float32) for (i, j) in TENSOR_COMPONENTS}
        P = lambda i, j: pressure_tensor[(min(i, j), max(i, j))]
        trace    = P(1, 1) + P(2, 2) + P(3, 3)
        pressure = trace / 3.0

        #! single fluid: accumulate I_s V_s, I_s and I_s E_th,s / N_s  (N_s = particles entering one moment)
        species_momentum = [(inertia * velocity[i]).astype(np.float32) for i in range(3)]
        if flow_momentum is None:
            flow_momentum, flow_inertia = species_momentum, np.asarray(inertia, dtype=np.float32).copy()
            flow_noise_numerator = np.zeros_like(flow_inertia) if noise_available else None
        else:
            for i in range(3):
                flow_momentum[i] += species_momentum[i]
            flow_inertia += np.asarray(inertia, dtype=np.float32)
        if noise_available:
            effective_count = particles_per_cell[s].astype(np.float64) * stencil_factor
            with np.errstate(invalid="ignore", divide="ignore"):
                flow_noise_numerator += np.where(effective_count > 0.0, inertia * internal / effective_count, 0.0).astype(np.float32)
            del effective_count
        flow_species += 1
        del species_momentum

        scalars[f"E_th_{s}"]            = float(np.mean(internal, dtype=np.float64))                                      #! <rest-frame internal energy>
        scalars[f"K_total_{s}"]         = float(np.mean(kinetic, dtype=np.float64))                                       #! <T00 - n m> (compare with the stats)
        scalars[f"K_bulk_{s}"]          = scalars[f"K_total_{s}"] - scalars[f"E_th_{s}"]
        scalars[f"temperature_{s}"]     = float(np.mean(pressure, dtype=np.float64)) / float(np.mean(density, dtype=np.float64))   #! <p> / <n>
        scalars[f"clipped_velocity_{s}"] = float(np.mean(clipped))
        del speed_squared, clipped, lorentz, trace_T, rest_mass, inertia, internal, kinetic

        #! pressure-strain:  -(P . grad) . V = -p theta - Pi_ij d_i V_j,   one velocity gradient in memory at a time
        theta = np.zeros_like(pressure)
        pi_d  = np.zeros_like(pressure)
        gradient_axes = (1, 2, 3) if Nz is not None else (1, 2)
        for i in gradient_axes:
            for j in (1, 2, 3):
                if i == 1:
                    gradient = centred_derivative(velocity[j - 1], axis=1, spacing=spacing[1])
                elif i == 2:
                    gradient = centred_derivative(velocity[j - 1], axis=0, spacing=spacing[2])
                else:
                    if velocities_above is None or velocities_above[s] is None or velocities_below[s] is None:
                        continue
                    gradient = (velocities_above[s][j - 1] - velocities_below[s][j - 1]) / (2.0 * spacing[3])
                if i == j:
                    theta += gradient
                pi_d += (P(i, j) - (pressure if i == j else 0.0)) * gradient
        neg_p_theta = -pressure * theta
        neg_PiD     = -pi_d
        del theta, pi_d, gradient

        scalars[f"neg_p_theta_{s}"]     = float(np.mean(neg_p_theta, dtype=np.float64))
        scalars[f"neg_PiD_{s}"]         = float(np.mean(neg_PiD, dtype=np.float64))
        scalars[f"pressure_strain_{s}"] = scalars[f"neg_p_theta_{s}"] + scalars[f"neg_PiD_{s}"]
        for n, mask in sheet_masks.items():
            scalars[f"sheet_neg_p_theta_{s}_{n:g}"] = float(np.sum(neg_p_theta[mask], dtype=np.float64)) / n_cells       #! sheet contribution to the box mean
            scalars[f"sheet_neg_PiD_{s}_{n:g}"]     = float(np.sum(neg_PiD[mask], dtype=np.float64)) / n_cells

        symbol_panels = PANELS[s]
        panels[symbol_panels[2][0]] = block_average(neg_p_theta, block)
        panels[symbol_panels[3][0]] = block_average(neg_PiD, block)
        del neg_p_theta, neg_PiD

        if not have_B:
            continue

        #! anisotropy at full resolution (box means):  p_par = b.P.b,  p_perp = (tr P - p_par) / 2
        p_par = sum(B_unit[i - 1] * B_unit[j - 1] * P(i, j) * (1.0 if i == j else 2.0) for (i, j) in TENSOR_COMPONENTS)
        scalars[f"p_par_{s}"]  = float(np.mean(p_par, dtype=np.float64))
        scalars[f"p_perp_{s}"] = 0.5 * (float(np.mean(trace, dtype=np.float64)) - scalars[f"p_par_{s}"])
        del p_par

        #! block-averaged moments for the maps and the Brazil plot
        P_block       = {pair: block_average(pressure_tensor[pair], block) for pair in TENSOR_COMPONENTS}
        density_block = block_average(density, block)
        trace_block   = P_block[(1, 1)] + P_block[(2, 2)] + P_block[(3, 3)]
        p_par_block   = sum(B_block_unit[i - 1] * B_block_unit[j - 1] * P_block[(i, j)] * (1.0 if i == j else 2.0) for (i, j) in TENSOR_COMPONENTS)
        p_perp_block  = 0.5 * (trace_block - p_par_block)
        with np.errstate(invalid="ignore", divide="ignore"):
            temperature_map = (trace_block / 3.0) / (density_block * mass)           #! T_s / (m_s c^2) = p_s / (n_s m_s)
            ratio_block     = p_perp_block / p_par_block
            beta_par_block  = 2.0 * p_par_block / (setup.sigma0 * B_block_squared)          #! beta_par,s = 2 p_par,s / (sigma0 B^2)
            log_ratio_map   = np.log10(ratio_block)
        panels[symbol_panels[0][0]] = temperature_map.astype(np.float32)
        panels[symbol_panels[1][0]] = log_ratio_map.astype(np.float32)

        valid = np.isfinite(ratio_block) & np.isfinite(beta_par_block) & (ratio_block > 0.0) & (beta_par_block > 0.0)
        brazil_coordinates = (np.log10(beta_par_block[valid]), np.log10(ratio_block[valid]))
        histograms[s] += np.histogram2d(*brazil_coordinates, bins=[BETA_EDGES, RATIO_EDGES])[0].astype(np.int64)

        #! regulation test: sum of the fluctuation power per Brazil bin (divided by the counts on rank 0); non-finite power counts as 0
        for kind, power in (("par", fluctuation_par), ("perp", fluctuation_perp)):
            fluctuation_sums[s][kind] += np.histogram2d(*brazil_coordinates, bins=[BETA_EDGES, RATIO_EDGES], weights=np.nan_to_num(power[valid], nan=0.0, posinf=0.0))[0]

        #! fraction of block cells beyond each threshold (above for a > 0, below for a < 0)
        for label, growth_rate, a, b, beta_0, _style, _propagation in ANISOTROPY_THRESHOLDS[SPECIES_KIND[s]]:
            curve = threshold_ratio(beta_par_block[valid], a, b, beta_0)
            with np.errstate(invalid="ignore"):
                beyond = (ratio_block[valid] > curve) if a > 0 else (ratio_block[valid] < curve)
            scalars[f"beyond_{threshold_key(label, growth_rate)}_{s}"] = float(np.sum(beyond & np.isfinite(curve))) / max(int(np.sum(valid)), 1)

    #! single-fluid flow energy, its noise floor and the cross-helicity ingredients (both species needed)
    if flow_species == len(SPECIES):
        with np.errstate(invalid="ignore", divide="ignore"):
            inverse_inertia = np.where(flow_inertia > 0.0, 1.0 / flow_inertia, 0.0).astype(np.float32)
        momentum_squared = flow_momentum[0]**2 + flow_momentum[1]**2 + flow_momentum[2]**2
        scalars["K_flow"]       = float(np.mean(0.5 * momentum_squared * inverse_inertia, dtype=np.float64))         #! <|M|^2 / (2 I)>
        scalars["inertia_mean"] = float(np.mean(flow_inertia, dtype=np.float64))                                    #! <I>
        if flow_noise_numerator is not None:
            scalars["K_flow_noise"] = float(np.mean(flow_noise_numerator * inverse_inertia, dtype=np.float64))      #! <sum_s (I_s / I) E_th,s / N_s>
        if have_B:
            dB = [(component - np.float32(np.mean(component, dtype=np.float64))).astype(np.float32) for component in (Bx, By, Bz)]   #! dB = B - <B>
            scalars["dB_squared"]    = float(np.mean(dB[0]**2 + dB[1]**2 + dB[2]**2, dtype=np.float64))
            scalars["cross_flow_dB"] = float(np.mean((flow_momentum[0] * dB[0] + flow_momentum[1] * dB[1] + flow_momentum[2] * dB[2]) * np.sqrt(inverse_inertia), dtype=np.float64))   #! <sqrt(I) V_cm . dB>
            del dB
        del inverse_inertia, momentum_squared
    if not noise_available:
        notes.add("no Nppc in the dumps: K_flow_noise not computed (add \"Nppc\" to [output.fields])")
    del flow_momentum, flow_inertia, flow_noise_numerator

    panels = {label: (None if data is None else np.asarray(data, dtype=np.float32)) for label, data in panels.items()}
    return {"step": step_from_fname(fname), "t_code": t_code, "scalars": scalars, "panels": panels, "histograms": histograms, "fluctuation_sums": fluctuation_sums, "missing": missing, "notes": notes, "J_source": J_source}

records = []
for index, fname in enumerate(setup.files_local):
    start_time = perf_counter()
    records.append(analyse_snapshot(fname))
    print(f"Analysed step {records[-1]['step']:09d}  ({index + 1}/{len(setup.files_local)})  in {perf_counter() - start_time:.1f} s", flush=True)

#! ============================================================
#! Exchange between ranks
#! ============================================================
rows = sorted([row for rank_rows in comm.allgather([record["scalars"] for record in records]) for row in rank_rows], key=lambda row: row["time"])
table = {column: np.array([row[column] for row in rows], dtype=float) for column in COLUMNS}

missing_all = set().union(*comm.allgather(set().union(*[record["missing"] for record in records]) if records else set()))
notes_all   = set().union(*comm.allgather(set().union(*[record["notes"] for record in records]) if records else set()))
sources_all = set().union(*comm.allgather({record["J_source"] for record in records}))

#! Brazil histograms and fluctuation sums: summed over all snapshots on rank 0; per-snapshot colour scale from the global maximum count
histograms_local_sum = {s: sum((record["histograms"][s] for record in records), np.zeros(BRAZIL_SHAPE, dtype=np.int64)) for s in SPECIES}
histograms_total     = {s: comm.reduce(histograms_local_sum[s], op=MPI.SUM, root=0) for s in SPECIES}
histogram_max        = comm.allreduce(max([int(record["histograms"][s].max()) for record in records for s in SPECIES] + [1]), op=MPI.MAX)
fluctuation_total    = {s: {kind: comm.reduce(sum((record["fluctuation_sums"][s][kind] for record in records), np.zeros(BRAZIL_SHAPE)), op=MPI.SUM, root=0) for kind in ("par", "perp")} for s in SPECIES}

if setup.per_frame:
    fixed_limits = None
else:
    local_extrema = {}
    for record in records:
        accumulate_extrema(local_extrema, record["panels"], ALL_PANELS, AUTO_PERCENTILE)
    fixed_limits = limits_from_extrema(merge_extrema(comm.allgather(local_extrema), ALL_PANELS), ALL_PANELS, USER_LIMITS)

if setup.rank == 0:
    if missing_all:
        print(f"  [warn] not in the dumps: {', '.join(sorted(missing_all))}", flush=True)
    if notes_all:
        print(f"    Reconstructed       = {'; '.join(sorted(notes_all))}", flush=True)
    print(f"    J from              = {', '.join(sorted(str(source) for source in sources_all))}", flush=True)
    for s in SPECIES:
        clipped_max = np.nanmax(table[f"clipped_velocity_{s}"]) if np.any(np.isfinite(table[f"clipped_velocity_{s}"])) else 0.0
        if clipped_max > 0.0:
            print(f"  [warn] species {s}: up to {clipped_max:.2e} of the cells have a reconstructed |V| >= {VELOCITY_CAP:g} c (noise in J/n), clipped; dump V_{s} to avoid this", flush=True)
    if fixed_limits is not None:
        print_limits(fixed_limits, USER_LIMITS, f"Colour limits (automatic from all {len(rows)} snapshots unless set by hand):")

#! ============================================================
#! Pass 2: per-snapshot figures
#! ============================================================
extent = setup.map_extent()

def draw_threshold_curves(ax, s):
    #* threshold curves for species s: line style per instability, colour per gamma_m, faded when suppressed in 2D
    beta_line = np.linspace(BETA_EDGES[0], BETA_EDGES[-1], 400)
    for label, growth_rate, a, b, beta_0, style, propagation in ANISOTROPY_THRESHOLDS[SPECIES_KIND[s]]:
        with np.errstate(invalid="ignore"):
            curve = threshold_ratio(10.0**beta_line, a, b, beta_0)
            log_curve = np.where(curve > 0.0, np.log10(np.where(curve > 0.0, curve, 1.0)), np.nan)
        ax.plot(beta_line, log_curve, color=GROWTH_RATE_COLOURS.get(growth_rate, "k"), ls=style, lw=1.1, alpha=(0.35 if is_suppressed(propagation) else 1.0), label=threshold_legend(label, growth_rate, propagation))

def decorate_brazil_axes(ax, s, title):
    #* axes, isotropy line, limits, labels and legend shared by every Brazil-type panel
    ax.axhline(0.0, color="0.5", lw=0.8)
    ax.set_xlim(BETA_EDGES[0], BETA_EDGES[-1])
    ax.set_ylim(RATIO_EDGES[0], RATIO_EDGES[-1])
    ax.set_xlabel(rf"$\log_{{10}}\beta_{{\parallel,{SPECIES_SYMBOL[s]}}}$")
    ax.set_ylabel(rf"$\log_{{10}}(p_\perp/p_\parallel)_{{{SPECIES_SYMBOL[s]}}}$")
    ax.set_title(title)
    if ANISOTROPY_THRESHOLDS[SPECIES_KIND[s]]:
        ax.legend(fontsize=6, loc="upper right")

def draw_brazil(ax, counts, s, vmax, title):
    #* Brazil plot: counts of block cells in (log10 beta_par, log10 p_perp/p_par), with the threshold curves
    counts = np.ma.masked_equal(counts.T, 0)
    image  = ax.pcolormesh(BETA_EDGES, RATIO_EDGES, counts, cmap="viridis", norm=LogNorm(vmin=1, vmax=max(vmax, 2)), shading="flat")
    draw_threshold_curves(ax, s)
    decorate_brazil_axes(ax, s, title)
    return image

for record in records:
    panels = record["panels"]
    limits = fixed_limits if fixed_limits is not None else limits_from_extrema(accumulate_extrema({}, panels, ALL_PANELS, AUTO_PERCENTILE), ALL_PANELS, USER_LIMITS)

    fig, axs = plt.subplots(2, 5, figsize=(26, 9.5))
    for row, s in enumerate(SPECIES):
        for column, (label, kind, cmap, group) in enumerate(PANELS[s]):
            title = label + {"p_theta": "   (compressive)", "PiD": "   (incompressible)"}.get(group, "")
            draw_map(fig, axs[row, column], panels.get(label), kind, cmap, limits[group], extent, setup.length_symbol, title, PANEL_UNITS[group])
        image = draw_brazil(axs[row, 4], record["histograms"][s], s, histogram_max, f"{setup.species_name[s]}: Brazil plot ({BLOCK_DE:g} $d_e$ blocks)")
        fig.colorbar(image, ax=axs[row, 4], fraction=0.046, pad=0.04).set_label("cells")
    fig.suptitle(setup.time_label(record["t_code"], record["step"]), fontsize=14, y=1.00)
    fig.tight_layout()
    fig.savefig(os.path.join(setup.outdir, f"heating_anisotropy_2D_{record['step']:09d}.png"), dpi=150)
    plt.close(fig)
    print(f"Saved heating_anisotropy_2D_{record['step']:09d}.png", flush=True)

#! ============================================================
#! Rank 0: table, summary figure, time-integrated Brazil plots
#! ============================================================
def cumulative_integral(time, values):
    #* trapezoidal running integral from the first dump
    increments = 0.5 * (values[1:] + values[:-1]) * np.diff(time)
    return np.concatenate([[0.0], np.cumsum(increments)])

def safe_ratio(numerator, denominator):
    #* numerator / denominator, NaN where |denominator| < 1e-3 of its maximum (early times, before any heating)
    scale = np.nanmax(np.abs(denominator)) if np.any(np.isfinite(denominator)) else 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.abs(denominator) > 1e-3 * scale, numerator / denominator, np.nan)

if setup.rank == 0 and len(rows) > 0:
    time = table["time"]
    time_values, time_label = setup.time_axis(time)
    eddy_column = time / setup.t_eddy if setup.t_eddy is not None else np.full_like(time, np.nan)

    #* table
    output_columns = ["time", "t/tau_eddy"] + COLUMNS[1:]
    output_table   = np.column_stack([time, eddy_column] + [table[column] for column in COLUMNS[1:]])
    header = ("Species heating, pressure-strain and anisotropy, one row per field dump (plane means at full resolution; code units: energy n0 m_e c^2, rates per code time)\n"
              "E_th = <rest-frame internal energy>, K_total = <T00 - n m> (from T00_s if dumped, else Maxwell-Juttner model), K_bulk = K_total - E_th (all relativistic, see docstring);\n"
              "neg_p_theta = <-p theta>, neg_PiD = <-Pi:D>, pressure_strain = their sum, temperature = <p>/<n> [m_e c^2], clipped_velocity_s = fraction of cells with reconstructed |V_s| >= cap;\n"
              "K_flow = <|sum_s I_s V_s|^2 / (2 sum_s I_s)> (single-fluid flow, no counter-drift), K_flow_noise = its particle-noise floor, inertia_mean = <sum_s I_s>,\n"
              "cross_flow_dB = <sqrt(I) V_cm . dB>, dB_squared = <|B - <B>|^2>  (sigma_c = 2 sqrt(sigma0) cross_flow_dB / (2 (K_flow - K_flow_noise) + sigma0 dB_squared));\n"
              "sheet_area_n = area fraction with |J| > n J_rms, sheet_<channel>_s_n = that area's contribution to the box mean;\n"
              "beyond_<threshold>_g<gamma_m>_s = fraction of block cells beyond the threshold isocontour of maximum growth rate gamma_m [cyclotron frequency] (no _g: rate not stated)\n"
              + "  ".join(output_columns))
    np.savetxt(os.path.join(setup.outdir, "heating_anisotropy.txt"), output_table, fmt="%.8e", header=header, comments="# ")
    print(f"Wrote {os.path.join(setup.outdir, 'heating_anisotropy.txt')}", flush=True)

    #* summary figure
    fig, axs = plt.subplots(2, 3, figsize=(18, 10))

    #! (a) closure:  E_th,s(t) - E_th,s(t0)  vs  int <-(P.grad).V> dt
    ax = axs[0, 0]
    for s in SPECIES:
        ax.plot(time_values, table[f"E_th_{s}"] - table[f"E_th_{s}"][0], color=SPECIES_COLOUR[s], lw=1.8, label=rf"$\Delta\langle E_{{\rm th}}\rangle_{{{SPECIES_SYMBOL[s]}}}$")
        ax.plot(time_values, cumulative_integral(time, table[f"pressure_strain_{s}"]), color=SPECIES_COLOUR[s], lw=1.4, ls="--", label=rf"$\int\langle-(\mathsf{{P}}\cdot\nabla)\cdot\mathbf{{V}}\rangle_{{{SPECIES_SYMBOL[s]}}}\,dt$")
    ax.set_title("(a) Internal-energy closure")
    ax.set_ylabel(r"[$n_0 m_e c^2$]")

    #! (b) cumulative heating ratio: internal vs total (dumps), and total from the stats
    ax = axs[0, 1]
    delta_internal = {s: table[f"E_th_{s}"] - table[f"E_th_{s}"][0] for s in SPECIES}
    delta_total    = {s: (table[f"E_th_{s}"] + table[f"K_bulk_{s}"]) - (table[f"E_th_{s}"][0] + table[f"K_bulk_{s}"][0]) for s in SPECIES}
    ax.plot(time_values, safe_ratio(delta_internal[2], delta_internal[1]), color="k", lw=1.8, label="internal (dumps)")
    ax.plot(time_values, safe_ratio(delta_total[2], delta_total[1]), color="0.5", lw=1.4, ls="--", label="internal + bulk (dumps)")
    if args.stats:
        try:
            stats = read_stats_csv(args.stats)
            kinetic = {s: stats[f"T00_{s}"] - stats[f"Rho_{s}"] for s in SPECIES}                                  #! total kinetic energy T00_s - Rho_s
            stats_time, _ = setup.time_axis(stats["time"])
            ax.plot(stats_time, safe_ratio(kinetic[2] - kinetic[2][0], kinetic[1] - kinetic[1][0]), color="tab:orange", lw=1.2, label="total kinetic (stats)")
            #! check: the dumps' K_total_s must follow the stats' T00_s - Rho_s (same quantity, independent reductions)
            for s in SPECIES:
                gain_stats = np.interp(time[-1], stats["time"], kinetic[s]) - np.interp(time[0], stats["time"], kinetic[s])
                gain_dumps = table[f"K_total_{s}"][-1] - table[f"K_total_{s}"][0]
                print(f"    Check species {s}    = Delta K_total: dumps {gain_dumps:+.4g}, stats {gain_stats:+.4g}  (ratio {gain_dumps / gain_stats if gain_stats else float('nan'):.3f})", flush=True)
        except (OSError, KeyError, ValueError) as error:
            print(f"  [warn] stats file not used: {error}", flush=True)
    ax.set_title(rf"(b) Cumulative heating ratio $Q_{{{SPECIES_SYMBOL[2]}}}/Q_{{{SPECIES_SYMBOL[1]}}}$")

    #! (c) channels
    ax = axs[0, 2]
    for s in SPECIES:
        ax.plot(time_values, table[f"neg_p_theta_{s}"], color=SPECIES_COLOUR[s], lw=1.6, label=rf"$\langle-p\theta\rangle_{{{SPECIES_SYMBOL[s]}}}$")
        ax.plot(time_values, table[f"neg_PiD_{s}"],     color=SPECIES_COLOUR[s], lw=1.6, ls="--", label=rf"$\langle-\Pi:\mathsf{{D}}\rangle_{{{SPECIES_SYMBOL[s]}}}$")
    ax.axhline(0.0, color="0.5", lw=0.8)
    ax.set_title("(c) Pressure-strain channels")
    ax.set_ylabel(r"[$n_0 m_e c^2 / t$]")

    #! (d) cumulative share of each channel inside current sheets (middle threshold), and the sheet area
    ax = axs[1, 0]
    n_sheet = SHEET_THRESHOLDS[len(SHEET_THRESHOLDS) // 2]
    for s in SPECIES:
        for quantity, style in (("neg_p_theta", "-"), ("neg_PiD", "--")):
            share = safe_ratio(cumulative_integral(time, table[f"sheet_{quantity}_{s}_{n_sheet:g}"]), cumulative_integral(time, table[f"{quantity}_{s}"]))
            ax.plot(time_values, share, color=SPECIES_COLOUR[s], ls=style, lw=1.6, label=f"{'-p theta' if quantity == 'neg_p_theta' else '-Pi:D'}, {SPECIES_SYMBOL[s]}")
    ax.plot(time_values, table[f"sheet_area_{n_sheet:g}"], color="k", lw=1.0, ls=":", label="sheet area fraction")
    ax.set_title(rf"(d) Cumulative share inside $|J| > {n_sheet:g}\,J_{{\rm rms}}$")

    #! (e) box-mean anisotropy
    ax = axs[1, 1]
    for s in SPECIES:
        ax.plot(time_values, safe_ratio(table[f"p_perp_{s}"], table[f"p_par_{s}"]), color=SPECIES_COLOUR[s], lw=1.6, label=rf"$\langle p_\perp\rangle/\langle p_\parallel\rangle$, {SPECIES_SYMBOL[s]}")
    ax.axhline(1.0, color="0.5", lw=0.8)
    ax.set_title("(e) Box-mean pressure anisotropy")

    #! (f) fraction of block cells beyond each threshold: colour per species, style per instability, thick for gamma_m = 1e-2, faded if suppressed in 2D
    ax = axs[1, 2]
    drawn = False
    for s in SPECIES:
        for label, growth_rate, a, b, beta_0, style, propagation in ANISOTROPY_THRESHOLDS[SPECIES_KIND[s]]:
            ax.plot(time_values, table[f"beyond_{threshold_key(label, growth_rate)}_{s}"], color=SPECIES_COLOUR[s], ls=style, lw=(2.2 if growth_rate == 1e-2 else 1.2), alpha=(0.35 if is_suppressed(propagation) else 1.0), label=f"{threshold_legend(label, growth_rate, propagation)} ({SPECIES_SYMBOL[s]})")
            drawn = True
    if not drawn:
        ax.text(0.5, 0.5, "no thresholds set\n(ANISOTROPY_THRESHOLDS)", transform=ax.transAxes, ha="center", va="center", fontsize=11, color="0.5")
    ax.set_title("(f) Fraction of cells beyond the thresholds")

    for ax in axs.flat:
        ax.set_xlabel(time_label)
        ax.tick_params(axis="both", which="major", labelsize=10, length=6)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=(6 if ax is axs[1, 2] else 8))
    fig.suptitle(f"{'Electron-ion' if setup.is_electron_ion else 'Pair'} plasma: heating and anisotropy", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(setup.outdir, "heating_anisotropy.png"), dpi=150)
    plt.close(fig)
    print(f"Wrote {os.path.join(setup.outdir, 'heating_anisotropy.png')}", flush=True)

    #* Brazil plots summed over all snapshots
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, s in zip(axs, SPECIES):
        total_max = int(histograms_total[s].max()) if histograms_total[s].max() > 0 else 2
        image = draw_brazil(ax, histograms_total[s], s, total_max, f"{setup.species_name[s]}: all {len(rows)} snapshots")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04).set_label("cells")
    fig.tight_layout()
    fig.savefig(os.path.join(setup.outdir, "brazil_time_integrated.png"), dpi=150)
    plt.close(fig)
    print(f"Wrote {os.path.join(setup.outdir, 'brazil_time_integrated.png')}", flush=True)

    #* regulation test: mean fluctuation power per Brazil bin, <(dB/|B|)^2> = sum / counts (bins with < FLUCTUATION_MIN_COUNT cells blank)
    fig, axs = plt.subplots(2, 2, figsize=(14, 11))
    for row, s in enumerate(SPECIES):
        counts = histograms_total[s].astype(np.float64)
        for column, (kind, symbol) in enumerate((("par", r"\parallel"), ("perp", r"\perp"))):
            ax = axs[row, column]
            with np.errstate(invalid="ignore", divide="ignore"):
                mean_power = np.where(counts >= FLUCTUATION_MIN_COUNT, fluctuation_total[s][kind] / counts, np.nan)
            positive = mean_power[np.isfinite(mean_power) & (mean_power > 0.0)]
            if positive.size == 0:
                ax.text(0.5, 0.5, "no bins with enough cells", transform=ax.transAxes, ha="center", va="center", fontsize=11, color="0.5")
                decorate_brazil_axes(ax, s, f"{setup.species_name[s]}")
                continue
            power_norm = LogNorm(vmin=float(np.percentile(positive, 1.0)), vmax=float(np.percentile(positive, 99.0)))
            image = ax.pcolormesh(BETA_EDGES, RATIO_EDGES, np.ma.masked_invalid(mean_power.T), cmap="magma", norm=power_norm, shading="flat")
            draw_threshold_curves(ax, s)
            decorate_brazil_axes(ax, s, rf"{setup.species_name[s]}: $\langle(\delta B_{{{symbol}}}/|B|)^2\rangle$ per bin")
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04).set_label(rf"$\langle(\delta B_{{{symbol}}}/|B|)^2\rangle$,  $\lambda < {FLUCTUATION_WAVELENGTH_DE:g}\,d_e$")
    fig.suptitle(f"Regulation test: fluctuation power per Brazil bin (all {len(rows)} snapshots; enhanced power at/beyond a curve = active instability)", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(setup.outdir, "brazil_fluctuations.png"), dpi=150)
    plt.close(fig)
    print(f"Wrote {os.path.join(setup.outdir, 'brazil_fluctuations.png')}", flush=True)

comm.Barrier()
if setup.rank == 0:
    print("\nDone.\n\n--------------------------\n\n", flush=True)