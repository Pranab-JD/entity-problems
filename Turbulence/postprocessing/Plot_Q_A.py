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

    Cells where a reconstructed |V_s| >= VELOCITY_CAP (noise in J / n_e) are clipped to VELOCITY_CAP; their fraction is reported.
    Recommended for hot-electron runs: dump "V_1" (V_e then does not depend on J) and "T00_1", "T00_2" (exact internal energies).

Outputs
-------
    heating_anisotropy_2D_NNNNNNNNN.png   per species (rows): T_s / (m_s c^2) (electrons in m_e c^2, ions in m_i c^2), log10(p_perp/p_par),
                                          -p theta (compressive), -Pi:D (incompressible), Brazil plot.  p_par, p_perp: along / across the LOCAL b = B/|B|
    heating_anisotropy.txt                one row per dump (columns listed in its header)
    heating_anisotropy_summary.png        closure, Q_2/Q_1 (internal vs total), channels, current-sheet share, anisotropy, threshold fractions
    brazil_time_integrated.png            Brazil plots summed over all snapshots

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
JUTTNER_TOLERANCE  = 1.0e-8               #! without T00_s: iterate the enthalpy subtraction until max relative change < this
JUTTNER_MAX_ITERATIONS = 40               #!   (converges ~x3 per iteration at |V| = 0.5 c, faster for slower flows)

#! Brazil plot bins: log10(beta_par) and log10(p_perp / p_par)
BRAZIL_LOG_BETA  = (-3.0, 2.0, 120)
BRAZIL_LOG_RATIO = (-1.0, 1.0, 120)

#! Instability thresholds, p_perp/p_par = 1 + a / (beta_par - beta_0)^b  ->  (label, a, b, beta_0, line style)
#! a > 0: instability above the curve (cyclotron, mirror, whistler); a < 0: below (firehose). Fits for growth rate 1e-3 Omega_c.
ANISOTROPY_THRESHOLDS = {
    "ion": [("proton cyclotron", 0.43, 0.42, -0.0004, "-"), ("mirror", 0.77, 0.76, -0.016, "--"), ("parallel firehose", -0.47, 0.53, 0.59, "-."), ("oblique firehose", -1.4, 1.0, -0.11, ":")],   #! Hellinger et al. (2006)
    "electron": [("whistler", 0.36, 0.55, 0.0, "-"), ("electron firehose", -1.29, 0.97, 0.0, "--")],                                                                                         #! Gary & Wang (1996); Gary & Nishimura (2003)
    "pair": [],                                                                                                                                                                                  #! none by default: the fits above assume an electron-proton plasma
}

#! Colour limits, as they appear on the colourbar; None -> automatic (the log prints the limits used)
COLOUR_LIMITS = {
    "temperature_1": (2e-2, 2e-1),    #! electron temperature T_e / (m_e c^2):               (LOW, HIGH)
    "temperature_2": (9e-4, 9e-3),    #! ion T_i / (m_i c^2), or positron T / (m_e c^2):     (LOW, HIGH)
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
#! Time-series columns (one row per dump)
#! ============================================================
def threshold_key(label):
    return label.replace(" ", "_")

COLUMNS = ["time"]
for s in SPECIES:
    COLUMNS += [f"E_th_{s}", f"K_bulk_{s}", f"K_total_{s}", f"p_par_{s}", f"p_perp_{s}", f"neg_p_theta_{s}", f"neg_PiD_{s}", f"pressure_strain_{s}", f"temperature_{s}", f"clipped_velocity_{s}"]
for n in SHEET_THRESHOLDS:
    COLUMNS += [f"sheet_area_{n:g}"] + [f"sheet_{quantity}_{s}_{n:g}" for s in SPECIES for quantity in ("neg_p_theta", "neg_PiD")]
for s in SPECIES:
    COLUMNS += [f"beyond_{threshold_key(label)}_{s}" for label, *_ in ANISOTROPY_THRESHOLDS[SPECIES_KIND[s]]]

setup.print_summary([f"J requested from    = {'the dump (AMP curl(B) if absent)' if args.J_from == 'data' else 'AMP curl(B)'}",
                     f"Species             = 1: {setup.species_name[1]}, 2: {setup.species_name[2]}   (q = {setup.species_charge[1]:+g}, {setup.species_charge[2]:+g};  m = {setup.species_mass[1]:g}, {setup.species_mass[2]:g})",
                     f"Current sheets      = |J| > {', '.join(f'{n:g}' for n in SHEET_THRESHOLDS)} x J_rms",
                     f"Thresholds drawn    = {', '.join(label for label, *_ in ANISOTROPY_THRESHOLDS[SPECIES_KIND[1]]) or 'none'} (species 1);  {', '.join(label for label, *_ in ANISOTROPY_THRESHOLDS[SPECIES_KIND[2]]) or 'none'} (species 2)",
                     f"Stats file          = {args.stats if args.stats else 'none (no total-energy Q_2/Q_1 from the stats)'}"])

BETA_EDGES  = np.linspace(*BRAZIL_LOG_BETA[:2],  BRAZIL_LOG_BETA[2] + 1)
RATIO_EDGES = np.linspace(*BRAZIL_LOG_RATIO[:2], BRAZIL_LOG_RATIO[2] + 1)

#! ============================================================
#! Pass 1: read each local dump once
#! ============================================================
def threshold_ratio(beta_par, a, b, beta_0):
    #* p_perp/p_par on the threshold curve; NaN where beta_par <= beta_0
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(beta_par > beta_0, 1.0 + a / np.power(np.maximum(beta_par - beta_0, 1e-30), b), np.nan)

def analyse_snapshot(fname):
    missing, notes = set(), set()
    scalars = {column: float("nan") for column in COLUMNS}
    panels  = {}
    histograms = {s: np.zeros((len(BETA_EDGES) - 1, len(RATIO_EDGES) - 1), dtype=np.int64) for s in SPECIES}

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

    block    = block_size(setup, Nx, Ny, BLOCK_DE)
    have_B   = Bx is not None and By is not None and Bz is not None
    spacing  = {1: setup.Lx / Nx, 2: setup.Ly / Ny, 3: (setup.Lz / Nz if Nz is not None else None)}
    n_cells  = float(Nx * Ny)

    #! local field direction (full resolution and block-averaged)
    if have_B:
        B_squared = Bx.astype(np.float64)**2 + By**2 + Bz**2
        B_unit    = [component / np.sqrt(B_squared) for component in (Bx, By, Bz)]
        B_block   = [block_average(component, block) for component in (Bx, By, Bz)]
        B_block_squared = B_block[0].astype(np.float64)**2 + B_block[1]**2 + B_block[2]**2
        B_block_unit    = [component / np.sqrt(B_block_squared) for component in B_block]

    #! current-sheet masks on the plane:  |J| > n J_rms
    sheet_masks = {}
    if J_source is not None:
        J_magnitude = np.sqrt(current[0].astype(np.float64)**2 + current[1]**2 + current[2]**2)
        J_rms = float(np.sqrt(np.mean(J_magnitude**2)))
        for n in SHEET_THRESHOLDS:
            sheet_masks[n] = J_magnitude > n * J_rms
            scalars[f"sheet_area_{n:g}"] = float(np.mean(sheet_masks[n]))
        del J_magnitude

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
        histograms[s] += np.histogram2d(np.log10(beta_par_block[valid]), np.log10(ratio_block[valid]), bins=[BETA_EDGES, RATIO_EDGES])[0].astype(np.int64)

        #! fraction of block cells beyond each threshold (above for a > 0, below for a < 0)
        for label, a, b, beta_0, _style in ANISOTROPY_THRESHOLDS[SPECIES_KIND[s]]:
            curve = threshold_ratio(beta_par_block[valid], a, b, beta_0)
            with np.errstate(invalid="ignore"):
                beyond = (ratio_block[valid] > curve) if a > 0 else (ratio_block[valid] < curve)
            scalars[f"beyond_{threshold_key(label)}_{s}"] = float(np.sum(beyond & np.isfinite(curve))) / max(int(np.sum(valid)), 1)

    panels = {label: (None if data is None else np.asarray(data, dtype=np.float32)) for label, data in panels.items()}
    return {"step": step_from_fname(fname), "t_code": t_code, "scalars": scalars, "panels": panels, "histograms": histograms, "missing": missing, "notes": notes, "J_source": J_source}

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

#! Brazil histograms: summed over all snapshots on rank 0; per-snapshot colour scale from the global maximum count
histograms_local_sum = {s: sum((record["histograms"][s] for record in records), np.zeros((len(BETA_EDGES) - 1, len(RATIO_EDGES) - 1), dtype=np.int64)) for s in SPECIES}
histograms_total     = {s: comm.reduce(histograms_local_sum[s], op=MPI.SUM, root=0) for s in SPECIES}
histogram_max        = comm.allreduce(max([int(record["histograms"][s].max()) for record in records for s in SPECIES] + [1]), op=MPI.MAX)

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

def draw_brazil(ax, counts, s, vmax, title):
    #* Brazil plot: counts of block cells in (log10 beta_par, log10 p_perp/p_par), with the threshold curves
    counts = np.ma.masked_equal(counts.T, 0)
    image  = ax.pcolormesh(BETA_EDGES, RATIO_EDGES, counts, cmap="viridis", norm=LogNorm(vmin=1, vmax=max(vmax, 2)), shading="flat")
    beta_line = np.linspace(BETA_EDGES[0], BETA_EDGES[-1], 400)
    for label, a, b, beta_0, style in ANISOTROPY_THRESHOLDS[SPECIES_KIND[s]]:
        with np.errstate(invalid="ignore"):
            curve = threshold_ratio(10.0**beta_line, a, b, beta_0)
            ax.plot(beta_line, np.where(curve > 0.0, np.log10(np.where(curve > 0.0, curve, 1.0)), np.nan), color="k", ls=style, lw=1.1, label=label)
    ax.axhline(0.0, color="0.5", lw=0.8)
    ax.set_xlim(BETA_EDGES[0], BETA_EDGES[-1])
    ax.set_ylim(RATIO_EDGES[0], RATIO_EDGES[-1])
    ax.set_xlabel(rf"$\log_{{10}}\beta_{{\parallel,{SPECIES_SYMBOL[s]}}}$")
    ax.set_ylabel(rf"$\log_{{10}}(p_\perp/p_\parallel)_{{{SPECIES_SYMBOL[s]}}}$")
    ax.set_title(title)
    if ANISOTROPY_THRESHOLDS[SPECIES_KIND[s]]:
        ax.legend(fontsize=7, loc="upper right")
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
              "sheet_area_n = area fraction with |J| > n J_rms, sheet_<channel>_s_n = that area's contribution to the box mean; beyond_<threshold>_s = fraction of block cells beyond the threshold\n"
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

    #! (f) fraction of block cells beyond each threshold
    ax = axs[1, 2]
    drawn = False
    for s in SPECIES:
        for label, a, b, beta_0, style in ANISOTROPY_THRESHOLDS[SPECIES_KIND[s]]:
            ax.plot(time_values, table[f"beyond_{threshold_key(label)}_{s}"], color=SPECIES_COLOUR[s], ls=style, lw=1.4, label=f"{label} ({SPECIES_SYMBOL[s]})")
            drawn = True
    if not drawn:
        ax.text(0.5, 0.5, "no thresholds set\n(ANISOTROPY_THRESHOLDS)", transform=ax.transAxes, ha="center", va="center", fontsize=11, color="0.5")
    ax.set_title("(f) Fraction of cells beyond the thresholds")

    for ax in axs.flat:
        ax.set_xlabel(time_label)
        ax.tick_params(axis="both", which="major", labelsize=10, length=6)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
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

comm.Barrier()
if setup.rank == 0:
    print("\nDone.\n\n--------------------------\n\n", flush=True)