"""
Created on Thu Sep 10 2026
Revised on Wed Nov 25 2026

@author: Pranab JD, Claude AI

Decaying turbulence with a guide field along Z -- energy histories from entity's stats CSV, with the bulk-flow / thermal split,
the single-fluid flow energy and the cross-helicity from the field dumps (heating_anisotropy.txt, written by Plot_heating_anisotropy.py).

Usage:

    stats="/scratch/project_465002528/pjd/turbulence/stats.csv"
    output="/scratch/project_465002528/pjd/turbulence/plots/"

    python3 ../postprocessing/Energetics.py "$stats" "$output" --Lx 500.0 --larmor0 1.414 --mass-ratio 100

    Required:  stats (Entity stats CSV), outdir (energy_history.png; default location of heating_anisotropy.txt), --Lx, --larmor0, --mass-ratio
    Optional:  --skindepth0     [scales] skindepth0 = d0 [code length], defined with the total density n0 (default 1)
               --b-guide        guide field [B0] (default 1); sets the normalisation U_guide(0) = sigma0 B_guide^2 / 2
               --electron-mass  m_1 [m0] (default 1)
               --params         setup printout (default: Simulation_params.txt next to the stats CSV): u_rms and the outer eddy time
               --heating        dump moments (default: <outdir>/heating_anisotropy.txt); without it nothing that needs them is plotted
               --u-rms          loaded u_rms [c] (overrides --params)
               --t-eddy         outer eddy time [code time] (overrides --params)
               --jdote-factor   stats J.E -> n0 m0 c^2 per code time (default sigma0 / AMP = 1 / rho0)

Required stats (TOML [output.stats] quantities):  "B^2", "T00", "Rho";  recommended "E^2", "J.E", "T00_1", "Rho_1", "T00_2", "Rho_2"
Required for the flow panels: heating_anisotropy.txt from Plot_heating_anisotropy.py (K_flow, K_flow_noise, cross_flow_dB need the current version)

Units of the plasma as a whole (cold; c = 1)
--------------------------------------------
    n0       = total number density, summed over species; each species has n_s = n0/2 (read from Rho_s / m_s in the stats)
    omega_p0 = sqrt(4 pi n0 e^2 / m0),  d0 = c / omega_p0
    species  omega_p,s = omega_p0 sqrt(n_s m0 / m_s),  d_s = c / omega_p,s = d0 sqrt(m_s / (m0 n_s))   (density per species)
    rho0     = m0 c^2 / (e B0),  sigma0 = (d0 / rho0)^2,  AMP = d0^2 / rho0:   J = AMP curl B,  dE/dt = curl B - J / AMP
    energy densities in n0 m0 c^2, plotted normalised to the guide-field energy density at t = 0, U_guide(0) = sigma0 B_guide^2 / 2

Physics
-------
    Fields         U_B = sigma0 <B^2> / 2,  U_E = sigma0 <E^2> / 2;  in-plane sigma0 <dB_x^2 + dB_y^2> / 2,  compressive sigma0 (<B_z^2> - <B_z>^2) / 2
    Particles      K_s = <T00_s - Rho_s> (stats: bulk flow + thermal);  E_th,s = <rest-frame internal energy> (dumps),  K_bulk,s = K_s - E_th,s
    Exchange       d<K>/dt = (sigma0 / AMP) <J.E>  (periodic box);  stats J.E = <J^{n+1/2} . E^{n+1}>: E half a step late (panel e)
    Flow           single fluid, from the dumps:  K_flow = <|sum_s I_s V_s|^2 / (2 sum_s I_s)>,  I_s = relativistic inertia ((e + p) Gamma^2 -> m_s n_s)
                   = <rho |V_cm|^2 / 2> non-relativistically. sum_s K_bulk,s also contains the counter-drift of the current carriers,
                   sum_s I_s |V_s - V_cm|^2 / 2, and the particle noise of the cell-mean velocities; K_flow drops the drift, and the noise floor
                   K_flow_noise = <sum_s (I_s / I) E_th,s / N_s> (N_s particles per moment) is subtracted:  plotted flow = K_flow - K_flow_noise
    Cross-helicity energy-weighted, from the dumps:  sigma_c = 2 sqrt(sigma0) <sqrt(I) V_cm . dB> / (2 (K_flow - K_flow_noise) + sigma0 <|dB|^2>),  dB = B - <B>
                   (Elsasser variables sqrt(I) V_cm +- sqrt(sigma0) dB; non-relativistic Alfven normalisation, accurate to O(sigma_h))
    Turbulent      in-plane + compressive magnetic + electric (stats, interpolated to the dumps) + flow (dumps)

Outputs
-------
    energy_history.png    (a) turbulent energy: in-plane dB^2, flow (and sum_s K_bulk,s for reference)   (b) thermal energy per species (dumps)
                          (c) total kinetic energy per species (stats)   (d) total magnetic and kinetic energy   (e) energy exchange
                          (f) cross-helicity (dumps)
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

#! ============================================================
#! Settings
#! ============================================================
PARAMS_NAME        = "Simulation_params.txt"     #! default setup printout, next to the stats CSV
HEATING_NAME       = "heating_anisotropy.txt"    #! default dump moments, in outdir
TIME_COLUMNS       = ("time", "Time", "t")
GUIDE_TOLERANCE    = 1.0e-3                       #! warn if <B_z^2>(0) / B_guide^2 - 1 exceeds this
KINETIC_TOLERANCE  = 1.0e-2                       #! warn if K_total_s (dumps) and K_s (stats) differ by more than this (relative)
DENSITY_PER_SPECIES = 0.5                         #! n_s / n0 for omega_p,s when Rho_1, Rho_2 are not in the stats (n0 counts both species)
REQUIRED_MOMENTS   = ("time", "K_bulk_1", "E_th_1", "K_total_1", "K_bulk_2", "E_th_2", "K_total_2")
FLOW_MOMENTS       = ("K_flow", "K_flow_noise", "inertia_mean", "cross_flow_dB", "dB_squared")     #! written by the current Plot_heating_anisotropy.py

#! ============================================================
#! Arguments
#! ============================================================
parser = argparse.ArgumentParser(description="Energy histories from the stats CSV and the dump moments")
parser.add_argument("stats",  type=str, help="Entity stats CSV")
parser.add_argument("outdir", type=str, help="output directory (energy_history.png)")
parser.add_argument("--Lx",            type=float, required=True, help="box length along X [code length]")
parser.add_argument("--larmor0",       type=float, required=True, help="[scales] larmor0 = rho0 [code length]")
parser.add_argument("--mass-ratio",    type=float, required=True, dest="mass_ratio", help="m_2 / m_1 (1: pair plasma)")
parser.add_argument("--skindepth0",    type=float, default=1.0, help="[scales] skindepth0 = d0 [code length] (default 1)")
parser.add_argument("--b-guide",       type=float, default=1.0, dest="b_guide", help="guide field [B0] (default 1); sets U_guide(0)")
parser.add_argument("--electron-mass", type=float, default=1.0, dest="electron_mass", help="m_1 [m0] (default 1)")
parser.add_argument("--params",        type=str,   default=None, help=f"setup printout (default: {PARAMS_NAME} next to the stats CSV)")
parser.add_argument("--heating",       type=str,   default=None, help=f"dump moments (default: <outdir>/{HEATING_NAME})")
parser.add_argument("--u-rms",         type=float, default=None, dest="u_rms", help="loaded u_rms [c] (overrides --params)")
parser.add_argument("--t-eddy",        type=float, default=None, dest="t_eddy", help="outer eddy time [code time] (overrides --params)")
parser.add_argument("--jdote-factor",  type=float, default=None, dest="jdote_factor", help="stats J.E -> n0 m0 c^2 per code time (default sigma0 / AMP)")
args = parser.parse_args()

if not os.path.isfile(args.stats):
    parser.error(f"stats: {args.stats} not found")
for name, value in (("--Lx", args.Lx), ("--larmor0", args.larmor0), ("--skindepth0", args.skindepth0), ("--electron-mass", args.electron_mass)):
    if not value > 0.0:
        parser.error(f"{name} must be positive")
if args.mass_ratio < 1.0:
    parser.error("--mass-ratio must be >= 1 (species 1 = electrons is the lighter species)")
if args.b_guide == 0.0:
    parser.error("--b-guide must be nonzero (it sets the normalisation)")

os.makedirs(args.outdir, exist_ok=True)
BOX_LENGTH_X   = args.Lx
LARMOR0        = args.larmor0
SKINDEPTH0     = args.skindepth0
MASS_RATIO     = args.mass_ratio
ELECTRON_MASS  = args.electron_mass
B_guide        = args.b_guide
params_path    = args.params if args.params is not None else os.path.join(os.path.dirname(os.path.abspath(args.stats)), PARAMS_NAME)
heating_path   = args.heating if args.heating is not None else os.path.join(args.outdir, HEATING_NAME)
species_2_name = "Positrons" if MASS_RATIO == 1.0 else "Ions"   #! species 1 is always the electrons

#! ============================================================
#! Values from the setup printout
#! ============================================================
def read_setup_value(path, labels):
    #* first number after "=" on the line whose label (text before "=", stripped) is one of `labels`; None if absent
    #* exact label match, so "u_perturbed_rms [c]" does not pick up "u_perturbed_rms [c] target" or "u_perturbed RMS (X, Y, Z) [c]"
    try:
        with open(path, "r") as params_file:
            for line in params_file:
                if "=" not in line:
                    continue
                label, value = line.split("=", 1)
                if label.strip() in labels:
                    return float(value.split()[0])
    except (OSError, ValueError, IndexError):
        return None
    return None

#* u_rms: "loaded" label in older printouts, plain label in the current one
if args.u_rms is not None:
    u_rms_loaded = float(args.u_rms)
    print(f"u_rms loaded = {u_rms_loaded:.6g} c  (--u-rms)", flush=True)
else:
    u_rms_loaded = read_setup_value(params_path, ("u_perturbed_rms [c] loaded", "u_perturbed_rms [c]"))
    if u_rms_loaded is not None:
        print(f"u_rms loaded = {u_rms_loaded:.6g} c  (read from {params_path})", flush=True)
    else:
        print(f"NOTE: no 'u_perturbed_rms [c]' line in {params_path}; no t = 0 flow check.", flush=True)

#* outer eddy time t_eddy = 1 / (k_min u_rms), as the pgen computes it (kmin and the shortest active side included)
if args.t_eddy is not None:
    eddy_time = float(args.t_eddy)
    print(f"eddy time = {eddy_time:.6g}  (--t-eddy)", flush=True)
else:
    eddy_time = read_setup_value(params_path, ("Eddy time 1/(k_min u_perturbed_rms)",))
    if eddy_time is not None:
        print(f"eddy time = {eddy_time:.6g}  (read from {params_path})", flush=True)
    elif u_rms_loaded is not None and u_rms_loaded > 0:
        eddy_time = BOX_LENGTH_X / (2.0 * np.pi * u_rms_loaded)      #! fallback: assumes kmin = 1 and L_min = L_x
        print(f"eddy time = {eddy_time:.6g}  (L_x / (2 pi u_rms); assumes kmin = 1 and L_x is the shortest side)", flush=True)
    else:
        print("NOTE: no eddy time in the printout and no u_rms; t/tau_eddy is left out of the title.", flush=True)

#! ============================================================
#! Read the stats CSV (comma-separated, possible trailing comma per row)
#! ============================================================
with open(args.stats, "r") as csv_file:
    header_line = csv_file.readline()
column_names = [name.strip() for name in header_line.strip().split(",")]
column_names = [name for name in column_names if name != ""]

data = np.genfromtxt(args.stats, delimiter=",", skip_header=1)
if data.ndim == 1:
    data = data[None, :]
if data.shape[1] == len(column_names) + 1 and np.all(np.isnan(data[:, -1])):
    data = data[:, :-1]
if data.shape[1] != len(column_names):
    raise SystemExit(f"{data.shape[1]} data columns but {len(column_names)} header names in {args.stats}.")
if data.shape[0] < 2:
    raise SystemExit(f"Only {data.shape[0]} row(s) in {args.stats}: nothing to plot.")

columns = {name: data[:, index] for index, name in enumerate(column_names)}

def find_column(*candidates):
    #* first candidate present; abort with the available names otherwise
    for name in candidates:
        if name in columns:
            return columns[name]
    raise SystemExit(f"None of {candidates} found in the stats.\n  Available: {list(columns.keys())}")

def find_optional_column(*candidates):
    for name in candidates:
        if name in columns:
            return columns[name]
    return None

time                   = find_column(*TIME_COLUMNS)
magnetic_x_squared     = find_column("B1^2", "Bx^2", "B_1^2", "B1_2")
magnetic_y_squared     = find_column("B2^2", "By^2", "B_2^2", "B2_2")
magnetic_z_squared     = find_column("B3^2", "Bz^2", "B_3^2", "B3_2")
total_energy_density   = find_column("T00", "T_00", "Ttt")                  #! T^00 [n0 m0 c^2], includes rest mass
rest_mass_density      = find_column("Rho", "rho")                          #! sum_s n_s m_s [n0 m0]
magnetic_z_mean        = find_optional_column("B3", "Bz", "B_3")            #! <B_z>, if written
electric_x_squared     = find_optional_column("E1^2", "Ex^2", "E_1^2", "E1_2")
electric_y_squared     = find_optional_column("E2^2", "Ey^2", "E_2^2", "E2_2")
electric_z_squared     = find_optional_column("E3^2", "Ez^2", "E_3^2", "E3_2")
J_dot_E                = find_optional_column("J.E", "JdotE", "J_E")        #! <J.E> [code units]
total_energy_density_1 = find_optional_column("T00_1")
rest_mass_density_1    = find_optional_column("Rho_1")
total_energy_density_2 = find_optional_column("T00_2")
rest_mass_density_2    = find_optional_column("Rho_2")
has_species = all(column is not None for column in (total_energy_density_1, rest_mass_density_1, total_energy_density_2, rest_mass_density_2))
has_E       = all(column is not None for column in (electric_x_squared, electric_y_squared, electric_z_squared))

#! ============================================================
#! Normalisation constants
#! ============================================================
time_light_crossing = time / BOX_LENGTH_X                  #! t c / L_x  (c = 1)
sigma0              = (SKINDEPTH0 / LARMOR0) ** 2          #! sigma0 = (d0 / rho0)^2
ampere_coefficient  = SKINDEPTH0 ** 2 / LARMOR0            #! AMP = d0^2 / rho0:  J = AMP curl B,  dE/dt = curl B - J / AMP
JdotE_to_energy     = args.jdote_factor if args.jdote_factor is not None else sigma0 / ampere_coefficient
Bz_mean             = magnetic_z_mean if magnetic_z_mean is not None else np.full_like(time, B_guide)   #! <B_z> is conserved in a periodic box

#* density per species [n0] for omega_p,s = sqrt(n_s / m_s) / d0: n_s = Rho_s / m_s at t = 0 from the stats, else DENSITY_PER_SPECIES
density_1 = rest_mass_density_1[0] / ELECTRON_MASS if rest_mass_density_1 is not None else DENSITY_PER_SPECIES
density_2 = rest_mass_density_2[0] / (ELECTRON_MASS * MASS_RATIO) if rest_mass_density_2 is not None else DENSITY_PER_SPECIES
density_source = "Rho_s / m_s in the stats" if (rest_mass_density_1 is not None and rest_mass_density_2 is not None) else f"DENSITY_PER_SPECIES = {DENSITY_PER_SPECIES:g} (no Rho_1, Rho_2 in the stats)"

print(f"L_x = {BOX_LENGTH_X:.6g},  sigma0 = {sigma0:.6g},  AMP = {ampere_coefficient:.6g},  J.E factor = {JdotE_to_energy:.6g}", flush=True)

def cumulative_integral(integrand, abscissa):
    #* running integral of y dt by the trapezoid rule
    result = np.zeros_like(integrand)
    result[1:] = np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(abscissa))
    return result

def interpolate_to(target_time, stats_series):
    #* stats -> other times by linear interpolation (stats are written more often than dumps)
    return np.interp(target_time, time, stats_series)

#! ============================================================
#! Energy densities [n0 m0 c^2]
#!     fields:    sigma0 B^2 / 2
#!     particles: K = T00 - Rho  (bulk flow + thermal)
#! ============================================================
magnetic_inplane = 0.5 * sigma0 * (magnetic_x_squared + magnetic_y_squared)         #! <dB_x^2 + dB_y^2>: zero-mean components, all fluctuation
magnetic_z_total = 0.5 * sigma0 * magnetic_z_squared                                #! <B_z^2> = B_guide^2 + <dB_z^2>
magnetic_z_fluct = 0.5 * sigma0 * (magnetic_z_squared - Bz_mean ** 2)               #! compressive <dB_z^2>
magnetic_squared = magnetic_x_squared + magnetic_y_squared + magnetic_z_squared
electric_squared = (electric_x_squared + electric_y_squared + electric_z_squared) if has_E else np.zeros_like(time)
electric         = 0.5 * sigma0 * electric_squared
kinetic          = total_energy_density - rest_mass_density
kinetic_1        = total_energy_density_1 - rest_mass_density_1 if has_species else None
kinetic_2        = total_energy_density_2 - rest_mass_density_2 if has_species else None

#* normalisation: guide-field energy density at t = 0,  U_guide(0) = sigma0 B_guide^2 / 2  [n0 m0 c^2]
norm0 = 0.5 * sigma0 * B_guide ** 2
#* <B_z^2>(0) = B_guide^2 + <dB_z^2>(0): a mismatch means a wrong --b-guide or a dB_z loaded at t = 0
guide_mismatch = magnetic_z_squared[0] / B_guide ** 2 - 1.0
print(f"<B_z^2>(0) / B_guide^2 - 1                   = {guide_mismatch:.3g}  (should be ~0)", flush=True)
if abs(guide_mismatch) > GUIDE_TOLERANCE:
    print(f"WARNING: <B_z^2>(0) differs from B_guide^2 by > {GUIDE_TOLERANCE:g}; check --b-guide (or dB_z is loaded at t = 0).", flush=True)

#! ============================================================
#! Dump moments (heating_anisotropy.txt): bulk flow vs thermal per species, single-fluid flow, cross-helicity
#!     K_s = K_bulk_s + E_th_s;  K_flow, K_flow_noise, inertia_mean, cross_flow_dB, dB_squared (current heating script only)
#!     the stats hold no flow moments: without the file, nothing that needs it is plotted
#! ============================================================
def read_dump_moments(path, required_names, optional_names):
    #* columns named on the "# time ..." header line: the required ones (None if the file, the header or one of them is missing) and the optional ones present
    if not os.path.isfile(path):
        print(f"NOTE: {path} not found; no flow/thermal split: flow curves in (a), panels (b) and (f) left out.", flush=True)
        return None
    header_names = None
    with open(path, "r") as moments_file:
        for line in moments_file:
            words = line.lstrip("#").split()
            if line.startswith("#") and words[:1] == ["time"]:
                header_names = words
                break
    if header_names is None:
        print(f"NOTE: no '# time ...' header line in {path}; no flow/thermal split.", flush=True)
        return None
    missing_names = [name for name in required_names if name not in header_names]
    if missing_names:
        print(f"NOTE: {missing_names} not in {path}; no flow/thermal split.", flush=True)
        return None
    table = np.loadtxt(path, comments="#", ndmin=2)
    if table.shape[1] != len(header_names):
        print(f"NOTE: {table.shape[1]} data columns but {len(header_names)} header names in {path}; no flow/thermal split.", flush=True)
        return None
    return {name: table[:, header_names.index(name)] for name in tuple(required_names) + tuple(optional_names) if name in header_names}

dump_moments = read_dump_moments(heating_path, REQUIRED_MOMENTS, FLOW_MOMENTS)
has_split    = dump_moments is not None
if has_split:
    #* only dumps inside the stats time range (np.interp would clamp silently outside it)
    time_tolerance     = 1.0e-9 * max(abs(time[-1]), 1.0)
    inside_stats_range = (dump_moments["time"] >= time[0] - time_tolerance) & (dump_moments["time"] <= time[-1] + time_tolerance)
    if not np.all(inside_stats_range):
        print(f"NOTE: {np.count_nonzero(~inside_stats_range)} dump(s) outside the stats time range [{time[0]:.6g}, {time[-1]:.6g}] left out.", flush=True)
    if np.count_nonzero(inside_stats_range) < 2:
        print("NOTE: fewer than 2 dumps inside the stats time range; no flow/thermal split.", flush=True)
        has_split = False

def dump_column(name):
    #* a heating_anisotropy.txt column at the dumps inside the stats range; None if absent or all non-finite
    if not has_split or name not in dump_moments:
        return None
    values = dump_moments[name][inside_stats_range]
    return values if np.any(np.isfinite(values)) else None

if has_split:
    time_dump                = dump_moments["time"][inside_stats_range]
    time_dump_light_crossing = time_dump / BOX_LENGTH_X                     #! t c / L_x at the dumps
    flow_1    = dump_column("K_bulk_1")
    flow_2    = dump_column("K_bulk_2")
    thermal_1 = dump_column("E_th_1")
    thermal_2 = dump_column("E_th_2")
    bulk_all  = flow_1 + flow_2                                             #! sum_s K_bulk,s: flow + counter-drift + noise
    thermal   = thermal_1 + thermal_2

#* single-fluid flow without drift and noise: K_flow - K_flow_noise (current heating script); otherwise sum_s K_bulk,s with a note
flow_single  = dump_column("K_flow")
flow_noise   = dump_column("K_flow_noise")
inertia_mean = dump_column("inertia_mean")
has_flow     = flow_single is not None
if has_split:
    if has_flow:
        flow = flow_single - flow_noise if flow_noise is not None else flow_single
        flow_label = r"Flow $\langle I |V_{\rm cm}|^2\rangle/2$" + (" $-$ noise" if flow_noise is not None else " (noise not subtracted)")
        if flow_noise is None:
            print("NOTE: no K_flow_noise in the heating file (no Nppc in the dumps): the particle-noise floor is not subtracted from the flow.", flush=True)
    else:
        flow = bulk_all
        flow_label = r"$\sum_s K_{\rm bulk,s}$ (incl. drift, noise)"
        print(f"NOTE: {heating_path} has no K_flow (older heating script): (a) shows sum_s K_bulk,s, which includes the counter-drift and the noise floor; (f) is left out. Rerun Plot_heating_anisotropy.py.", flush=True)

#* the two sources of K_s must agree: K_total_s (dumps) vs T00_s - Rho_s (stats); K_total_s is a Maxwell-Juttner model if T00_s was not dumped
kinetic_mismatch = None
if has_split and has_species:
    kinetic_mismatch_1 = np.max(np.abs(dump_moments["K_total_1"][inside_stats_range] - interpolate_to(time_dump, kinetic_1))) / np.max(np.abs(kinetic_1))
    kinetic_mismatch_2 = np.max(np.abs(dump_moments["K_total_2"][inside_stats_range] - interpolate_to(time_dump, kinetic_2))) / np.max(np.abs(kinetic_2))
    kinetic_mismatch   = (kinetic_mismatch_1, kinetic_mismatch_2)

#* flow at the first dump vs the loaded flow: <I> u_rms^2 / 2 (single fluid, ~1 once drift and noise are removed), else Rho_2 u_rms^2 / 2 (species 2 bulk)
loaded_flow_ratio, loaded_flow_label = None, ""
if has_split and u_rms_loaded is not None and u_rms_loaded > 0:
    if has_flow and inertia_mean is not None:
        loaded_flow_ratio = flow[0] / (0.5 * inertia_mean[0] * u_rms_loaded ** 2)
        loaded_flow_label = "flow at first dump / (<I> u_rms^2 / 2)       "
    elif has_species:
        loaded_flow_ratio = flow_2[0] / (0.5 * interpolate_to(time_dump[0], rest_mass_density_2) * u_rms_loaded ** 2)
        loaded_flow_label = f"{species_2_name} bulk at first dump / (Rho_2 u_rms^2 / 2)"

#* turbulent (free) energy: in-plane and compressive magnetic + electric (stats, interpolated) + flow (dumps), at the dump times
field_free_energy = magnetic_inplane + magnetic_z_fluct + electric
turbulent         = interpolate_to(time_dump, field_free_energy) + flow if has_split else None

#! ============================================================
#! Diagnostics
#! ============================================================
#* (e) energy exchange; periodic box (Poynting flux integrates to 0):  dK/dt = (sigma0 / AMP) <J.E>
field_total       = magnetic_inplane + magnetic_z_total + electric
field_energy_lost = -(field_total - field_total[0])
particle_gained   = kinetic - kinetic[0]
JdotE_integral    = JdotE_to_energy * cumulative_integral(J_dot_E, time) if J_dot_E is not None else None

#* total-energy conservation, relative to the initial turbulent (free) energy
total_energy     = field_total + total_energy_density                                #! T00 includes rest mass; Rho should be constant
free_energy0     = field_free_energy[0] + (flow[0] if has_split else 0.0)           #! initial free energy: fields (stats) + flow (first dump)
free_energy0     = free_energy0 if free_energy0 > 0 else magnetic_inplane[0]
conservation_err = (total_energy - total_energy[0]) / free_energy0 if free_energy0 > 0 else np.zeros_like(time)

#* (f) cross-helicity from the dumps, energy-weighted Elsasser variables z+- = sqrt(I) V_cm +- sqrt(sigma0) dB:
#*     sigma_c = (<|z+|^2> - <|z-|^2>) / (<|z+|^2> + <|z-|^2>) = 2 sqrt(sigma0) <sqrt(I) V_cm . dB> / (<I |V_cm|^2> + sigma0 <|dB|^2>),
#*     <I |V_cm|^2> = 2 (K_flow - K_flow_noise): the noise of V_cm would otherwise inflate the denominator; the numerator has no noise bias
cross_flow_dB  = dump_column("cross_flow_dB")
dB_squared     = dump_column("dB_squared")
cross_valid    = has_split and has_flow and (cross_flow_dB is not None) and (dB_squared is not None)
cross_helicity = None
if cross_valid:
    denominator           = 2.0 * flow + sigma0 * dB_squared
    cross_helicity        = np.full_like(time_dump, np.nan)
    valid                 = denominator > 0.0
    cross_helicity[valid] = 2.0 * np.sqrt(sigma0) * cross_flow_dB[valid] / denominator[valid]

#* particle mass must be conserved exactly (periodic box)
rho_drift = np.max(np.abs(rest_mass_density / rest_mass_density[0] - 1.0))

print(f"in-plane magnetic energy left at end         = {magnetic_inplane[-1] / magnetic_inplane[0]:.4g} of initial", flush=True)
if magnetic_z_mean is not None:
    print(f"max |<B_z> - B_guide| / B_guide              = {np.max(np.abs(magnetic_z_mean - B_guide)) / abs(B_guide):.3g}  (should be ~0)", flush=True)
else:
    print("NOTE: <B_z> not in stats; dB_z^2 assumes <B_z> = B_guide (conserved in a periodic box).", flush=True)
print(f"max |total-energy error| / turbulent(0)      = {np.max(np.abs(conservation_err)):.3g}", flush=True)
print(f"max |Rho / Rho(0) - 1| (mass conservation)   = {rho_drift:.3g}", flush=True)
if JdotE_integral is not None:
    exchange_scale    = np.max(np.abs(particle_gained)) if np.max(np.abs(particle_gained)) > 0 else 1.0
    exchange_mismatch = np.max(np.abs(JdotE_integral - particle_gained)) / exchange_scale
    print(f"max |int J.E dt - Delta K| / max |Delta K|   = {exchange_mismatch:.3g}  (stats J.E uses E half a step late; a few % expected)", flush=True)
if has_split:
    print(f"flow/thermal split from {heating_path}: {time_dump.size} dumps, t = {time_dump[0]:.6g} to {time_dump[-1]:.6g}", flush=True)
    if kinetic_mismatch is not None:
        print(f"max |K_total_s(dumps) - K_s(stats)| / max K_s = {kinetic_mismatch[0]:.3g} / {kinetic_mismatch[1]:.3g}  (electrons / {species_2_name}; should be << 1)", flush=True)
        if max(kinetic_mismatch) > KINETIC_TOLERANCE:
            print(f"WARNING: dump and stats kinetic energies disagree by > {KINETIC_TOLERANCE:g}; check that T00_s is in the dumps (else K_total_s is a model).", flush=True)
    if has_flow:
        drift_and_noise = bulk_all[0] - flow_single[0]
        print(f"at first dump: sum_s K_bulk,s / flow         = {bulk_all[0] / flow[0]:.4g}  (drift + noise = {drift_and_noise / flow[0]:.3g}, of which noise {(flow_noise[0] / flow[0]) if flow_noise is not None else float('nan'):.3g})", flush=True)
    if loaded_flow_ratio is not None:
        print(f"{loaded_flow_label} = {loaded_flow_ratio:.4g}  (~1)", flush=True)
    print(f"turbulent energy dissipated by end           = {1.0 - turbulent[-1] / turbulent[0]:.4g} of initial  (dumps, t = {time_dump[-1]:.6g})", flush=True)
    print(f"thermal energy end / start                   = {thermal[-1] / thermal[0]:.4g}  (dumps)", flush=True)
if cross_valid:
    print(f"cross-helicity sigma_c at first dump / end   = {cross_helicity[0]:.3g} / {cross_helicity[-1]:.3g}  (dumps)", flush=True)
if eddy_time is not None:
    print(f"run length                                   = {time[-1] / eddy_time:.4g} outer eddy times  (tau_eddy = {eddy_time:.6g})", flush=True)
if has_species:
    species_sum_error = np.max(np.abs(kinetic_1 + kinetic_2 - kinetic)) / np.max(np.abs(kinetic))
    print(f"max |K_1 + K_2 - K| / max K                  = {species_sum_error:.3g}  (should be ~0)", flush=True)
    print(f"K gained, electrons / {species_2_name:<9s}              = {kinetic_1[-1] - kinetic_1[0]:.4g} / {kinetic_2[-1] - kinetic_2[0]:.4g}  [n0 m0 c^2]", flush=True)
    print(f"n_1, n_2 at t = 0                            = {density_1:.6g}, {density_2:.6g} n0  (density per species: sets omega_p,s and d_s; n_1 + n_2 = {density_1 + density_2:.6g})", flush=True)
    if abs(density_1 + density_2 - 1.0) > 1.0e-3:
        print(f"WARNING: n_1 + n_2 = {density_1 + density_2:.6g} n0, not 1: the injected density differs from n0, which defines d0.", flush=True)
    mass_ratio_data = rest_mass_density_2[0] / rest_mass_density_1[0]                #! Rho_s = n_s m_s with n_1 = n_2
    if abs(mass_ratio_data / MASS_RATIO - 1.0) > 1.0e-3:
        print(f"WARNING: --mass-ratio = {MASS_RATIO:g}, but Rho_2/Rho_1 in the stats = {mass_ratio_data:.6g}; the species labels may be wrong.", flush=True)
else:
    print("NOTE: T00_1, Rho_1, T00_2, Rho_2 not in stats; panel (c) is empty.", flush=True)
if has_split:
    #* Q_s = E_th_s(end) - E_th_s(first dump)
    heating_1 = thermal_1[-1] - thermal_1[0]
    heating_2 = thermal_2[-1] - thermal_2[0]
    print(f"thermal end / start, electrons / {species_2_name:<9s}   = {thermal_1[-1] / thermal_1[0]:.4g} / {thermal_2[-1] / thermal_2[0]:.4g}  (dumps)", flush=True)
    if heating_1 != 0:
        print(f"heating ratio {species_2_name} / electrons          = {heating_2 / heating_1:.4g}  (dumps)", flush=True)
if not has_E:
    print("NOTE: E^2 not in stats; electric energy left out of (e) and of the turbulent energy.", flush=True)

#! ============================================================
#! Plot: 3 panels on top, 3 below
#! ============================================================
fig  = plt.figure(figsize=(18, 9.5), constrained_layout=True)
grid = GridSpec(2, 6, figure=fig)
ax_a = fig.add_subplot(grid[0, 0:2]);  ax_b = fig.add_subplot(grid[0, 2:4]);  ax_c = fig.add_subplot(grid[0, 4:6])
ax_d = fig.add_subplot(grid[1, 0:2]);  ax_e = fig.add_subplot(grid[1, 2:4]);  ax_f = fig.add_subplot(grid[1, 4:6])

#* ---- (a) in-plane field fluctuations and the flow (single fluid, noise removed); sum_s K_bulk,s for reference ----
ax_a.plot(time_light_crossing, magnetic_inplane / norm0, color="blue", lw=1.8, label=r"$\delta B_x^2 + \delta B_y^2$")
if has_split:
    ax_a.plot(time_dump_light_crossing, flow / norm0, color="red", lw=1.8, label=flow_label)
    if has_flow:
        ax_a.plot(time_dump_light_crossing, bulk_all / norm0, color="0.55", lw=1.0, ls="--", label=r"$\sum_s K_{\rm bulk,s}$ (incl. drift, noise)")
ax_a.set_ylabel(r"$U(t) \,/\, U_{\rm guide}(0)$", fontsize=14)
ax_a.set_title("(a) Turbulent energy", fontsize=13)
ax_a.legend(fontsize=9)

#* ---- (b) thermal (dumps) and (c) total kinetic energy (stats) by species; the same colour per species in both panels ----
#* species 1 first and thick, species 2 drawn over it and thin
species_1_tag  = r"$e^-$"
species_2_tag  = r"$e^+$" if MASS_RATIO == 1.0 else "Ions"
species_styles = ((species_1_tag, "limegreen", 2.5, 2), (species_2_tag, "orange", 1.5, 3))   #! (label, colour, line width, zorder)
if has_species:
    for (population_name, color_s, line_width, z_order), kinetic_s in zip(species_styles, (kinetic_1, kinetic_2)):
        ax_c.plot(time_light_crossing, kinetic_s / norm0, color=color_s, lw=line_width, zorder=z_order, label=population_name)
    ax_c.legend(fontsize=10)
else:
    ax_c.text(0.5, 0.5, "add T00_1, Rho_1, T00_2, Rho_2 to stats", ha="center", va="center", transform=ax_c.transAxes, fontsize=12)
if has_split:
    for (population_name, color_s, line_width, z_order), thermal_s in zip(species_styles, (thermal_1, thermal_2)):
        ax_b.plot(time_dump_light_crossing, thermal_s / norm0, color=color_s, lw=line_width, zorder=z_order, label=population_name)
    ax_b.legend(fontsize=10)
else:
    ax_b.text(0.5, 0.5, f"{os.path.basename(heating_path)} not found:\nno flow/thermal split", ha="center", va="center", transform=ax_b.transAxes, fontsize=11)
ax_b.set_ylabel(r"$K_{\mathrm{th},s}(t) \,/\, U_{\rm guide}(0)$", fontsize=14)
ax_b.set_title("(b) Thermal energy", fontsize=13)
ax_c.set_ylabel(r"$K_s(t) \,/\, U_{\rm guide}(0)$", fontsize=14)
ax_c.set_title("(c) Kinetic energy (total)", fontsize=13)

#* ---- (d) total magnetic and particle kinetic energy ----
ax_d.plot(time_light_crossing, (magnetic_inplane + magnetic_z_total) / norm0, color="blue", lw=1.8, label=r"Magnetic")
ax_d.plot(time_light_crossing, kinetic / norm0, color="red", lw=1.8, label="Kinetic")
ax_d.set_ylabel(r"$U(t) \,/\, U_{\rm guide}(0)$", fontsize=14)
ax_d.set_title("(d) Total Energies", fontsize=13)
ax_d.legend(fontsize=10)

#* ---- (e) energy exchange ----
ax_e.plot(time_light_crossing, field_energy_lost / norm0, color="black", lw=1.8, label="field energy lost")
ax_e.plot(time_light_crossing, particle_gained / norm0, color="red", lw=1.4, ls="--", label="particle energy gained")
if JdotE_integral is not None:
    #* stats J.E = <J^{n+1/2} . E^{n+1}>, both averaged to cell corners; the exact exchange is <J^{n+1/2} . (E^n + E^{n+1}) / 2> at the Yee positions
    ax_e.plot(time_light_crossing, JdotE_integral / norm0, color="green", lw=1.2, ls=":", label=r"$(\sigma_0/{\rm AMP})\int \langle J^{n+1/2}\cdot E^{n+1}\rangle\, dt$")
    ax_e.text(0.97, 0.05, "minor time-stagger error", color="green", ha="right", va="bottom", transform=ax_e.transAxes, fontsize=10)
ax_e.set_ylabel(r"$\Delta U \,/\, U_{\rm guide}(0)$", fontsize=14)
ax_e.set_title("(e) Energy exchange (curves should overlap)", fontsize=13)
ax_e.legend(fontsize=10)

#* ---- (f) cross-helicity (dumps) ----
if cross_valid:
    ax_f.plot(time_dump_light_crossing, cross_helicity, color="teal", lw=1.8)
    ax_f.axhline(0.0, color="black", lw=0.8)
else:
    ax_f.text(0.5, 0.5, f"needs cross_flow_dB, dB_squared, K_flow\nin {os.path.basename(heating_path)}\n(current Plot_heating_anisotropy.py)", ha="center", va="center", transform=ax_f.transAxes, fontsize=11)
ax_f.set_ylabel(r"$\sigma_c(t)$", fontsize=14)
ax_f.set_title(r"(f) Cross-helicity ($\sqrt{I}\,V_{\rm cm}$, $\sqrt{\sigma_0}\,\delta B$; dumps)", fontsize=13)

for ax in (ax_a, ax_b, ax_c, ax_d, ax_e, ax_f):
    ax.set_xlabel(r"$t\,c/L_x$", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)

#* final time, cold, at the density per species n_s (n0/2 each; Rho_s / m_s from the stats):
#*   omega_p,s = omega_p0 sqrt(n_s m0 / m_s),  omega_p0 = c / d0
#*   Omega_ce = e B_guide / (m_e c) = B_guide / (rho0 m_e / m0),  Omega_ci = Omega_ce / MASS_RATIO
#*   t / tau_eddy with the outer eddy time tau_eddy = 1 / (k_min u_rms)
omega_ce_t = time[-1] * abs(B_guide) / (LARMOR0 * ELECTRON_MASS)
omega_pe_t = time[-1] * np.sqrt(density_1 / ELECTRON_MASS) / SKINDEPTH0
print(f"omega_p,s from the density per species        = {density_source}", flush=True)

title_text = rf"$\Omega_{{c,e}} t$ = {omega_ce_t:.4g},      $\omega_{{p,e}} t$ = {omega_pe_t:.5g}"
if MASS_RATIO > 1.0:
    omega_ci_t  = omega_ce_t / MASS_RATIO
    omega_pi_t  = time[-1] * np.sqrt(density_2 / (ELECTRON_MASS * MASS_RATIO)) / SKINDEPTH0
    title_text += rf",      $\Omega_{{c,i}} t$ = {omega_ci_t:.4g},      $\omega_{{p,i}} t$ = {omega_pi_t:.5g}"
if eddy_time is not None:
    title_text += "\n" + rf"$t/\tau_{{\rm eddy}}$ = {time[-1] / eddy_time:.2f}  ($\tau_{{\rm eddy}}$ = {eddy_time:.4g})"

fig.suptitle(title_text, fontsize=18)

output_file = os.path.join(args.outdir, "energy_history.png")
fig.savefig(output_file, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\nSaved {output_file}", flush=True)