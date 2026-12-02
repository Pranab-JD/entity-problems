"""
Created on Sun Nov 29 2026

@author: Pranab JD, Claude AI

Decaying kinetic turbulence -- current, density and field-to-particle energy conversion.
Merges Plot_J_rho.py and Plot_EB_JE.py and adds the species and non-ideal energy transfer: every dump is read ONCE and
three figures are written per snapshot.

Usage:

    input="/scratch/project_465002528/pjd/turbulence/fields/"
    output="/scratch/project_465002528/pjd/turbulence/plots/"

    srun python3 ../postprocessing/Plot_J_conversion.py "$input" "$output" --Lx 500.0 --Ly 500.0 --larmor0 10.0 --mass-ratio 100

    Required:  --Lx, --Ly (--Lz for 3D), --larmor0, --mass-ratio        (see analysis_module.add_common_arguments)
    Optional:  --skindepth0, --b-guide, --params, --u-rms, --t-eddy, --per-frame, --list-vars
               --dens-var    density variable (default fN; fN_1 / fN_2 for one species)
               --linear      linear colour scale for |J| and n/<n> (default: log)
               --J-from      "data": the dump's J, AMP curl(B) if absent (default); "curl": always AMP curl(B), filtered like the dump
               --stats       Entity stats CSV: draws the stats J.E (deposited current, exact) in figure 3 and checks the dump <J.E> against it

    IMPORTANT: box means of J.E (and J_par E_par, J_perp.E_perp, J_e.E, D_s) from J = AMP curl(B) are biased by the correlation of
    grid-scale electromagnetic noise with E; the bias grows as the noise builds up (measured: x2 at 0.5 tau_eddy, x25 at 3 tau_eddy).
    Use the dumped J ("J" in the TOML, --J-from data) for energy budgets, and check against --stats: the log prints the ratio.

Inputs (TOML [output.fields] quantities):  "B", "E", "N" (or "N_1", "N_2");  "J" (else AMP curl B);  "V_2" and/or "V_1" for figure 3

Outputs
-------
    moments_2D_NNNNNNNNN.png    J_x, J_y, J_z, |J|, n/<n>, J.E
    EB_JE_2D_NNNNNNNNN.png      E.B/(|E||B|), RMS current vs time, J_par E_par, J_perp.E_perp
    nonideal_2D_NNNNNNNNN.png   J_e.E, J_i.E, D_e, D_i, their box means vs time, cumulative species share of J.E   (needs V and N)
    J_rms.txt                   one row per dump: time, t c/L_x, t/tau_eddy, J_XY_rms, J_Z_rms, <J.E>, <J_par E_par>, <J_perp.E_perp>
    energy_transfer.txt         one row per dump: time, t/tau_eddy, <J.E>, <J.E> from the stats (if --stats), <J_1.E>, <J_2.E>, <D_1>, <D_2>,
                                and the fraction of cells excluded from <D_1>, <D_2> (|V_s| >= c)

Species and non-ideal energy transfer (figure 3)
------------------------------------------------
    J_s.E = q_s n_s V_s . E          work done by the field on species s;  J_1.E + J_2.E = J.E  (exact when V_1 is reconstructed from J)
    D_s   = gamma_s [ J.(E + V_s x B) - rho_c (V_s . E) ]        (Zenitani et al. 2011, PRL 106, 195003; gamma_s = 1/sqrt(1 - V_s^2))
            cells where a reconstructed |V_s| >= c (noise in J/n) are EXCLUDED from <D_s> and blanked in the maps; their fraction is in energy_transfer.txt
            energy conversion in the frame moving with species s: it removes the reversible work on bulk flows that the lab J.E
            contains, so D_e marks non-ideal (dissipation) regions. rho_c = AMP div E (Gauss's law, code units).
    V_s from fVi_s; a species without V_s in the dump follows from J = q_1 n_1 V_1 + q_2 n_2 V_2.

Maps vs box means
-----------------
    Maps are block-averaged over BLOCK_DE x BLOCK_DE [d_e]. Products and magnitudes (|J|, J.E, J_par E_par, J_perp.E_perp,
    E.B angle) are formed from the block-averaged COMPONENTS: a per-cell product would rectify the particle noise.
    The box means in the titles and in J_rms.txt are per-cell averages at full resolution: they are the actual
    energy-transfer rates (compare with the stats J.E), and therefore include the noise-noise correlation.

    J.E in the lab frame mixes dissipation with reversible work on bulk flows; treat it as a locator, not a dissipation measure.
    E.B/(|E||B|) is blanked where the block-averaged |E| < E_FLOOR x its plane RMS (the angle is noise there).

Parallelisation
---------------
    Snapshots are distributed round-robin over the MPI ranks. Pass 1: each rank reads its dumps once and keeps the
    block-averaged maps (BLOCK_DE = 1 d_e: ~(Nx/15)^2 values per panel). The time series and the colour limits are then
    exchanged with allgather, so the fixed colour scale uses ALL snapshots without re-reading any file. Pass 2: each rank
    plots its own snapshots. 3D: the J rms uses the full volume (dump J, read RMS_CHUNK_Z planes at a time); maps use the mid-plane.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
from mpi4py import MPI
from adios2 import Stream
import argparse, os
import matplotlib.pyplot as plt

from analysis_module import (add_common_arguments, check_common_arguments, RunSetup, list_variables, step_from_fname, read_time, grid_sizes, read_plane, read_current, species_state, charge_density_from_gauss, read_stats_csv, block_size, block_average, parse_colour_limits, accumulate_extrema, merge_extrema, limits_from_extrema, print_limits, draw_map)

#! ============================================================
#! Settings
#! ============================================================
BLOCK_DE        = 1.0          #! maps are block-averaged over BLOCK_DE x BLOCK_DE [d_e]
E_FLOOR         = 0.05         #! blank E.B/(|E||B|) where block-averaged |E| < E_FLOOR x its plane RMS
RMS_CHUNK_Z     = 16           #! 3D: z-planes read at a time for the volume RMS of J
AUTO_PERCENTILE = 99.5         #! automatic limits: this percentile of the data over ALL snapshots

#! Colour limits, as they appear on the colourbar; None -> automatic (the log prints the limits used)
COLOUR_LIMITS = {
    "J_inplane": None,             #! J_x and J_y:       V -> [-V, V]        [n0 e c]
    "J_z":       None,             #! J_z:               V -> [-V, V]        [n0 e c]
    "J_mag":     (7e-3, 7e-2),     #! |J|:               (LOW, HIGH)         [n0 e c]
    "density":   (0.3, 2.0),       #! n/<n>:             (LOW, HIGH)
    "JdotE":     None,             #! J.E:               V -> [-V, V]        [n0 e c B0]
    "EB_angle":  None,             #! E.B/(|E||B|):      V -> [-V, V]
    "JE_split":  None,             #! J_par E_par and J_perp.E_perp (shared):  V -> [-V, V]   [n0 e c B0]
    "JsE":       None,             #! J_e.E and J_i.E (shared):                V -> [-V, V]   [n0 e c B0]
    "D_nonideal": None,            #! D_e and D_i (shared):                    V -> [-V, V]   [n0 e c B0]
}
DENSITY_FLOOR = 1.0e-3            #! n_s floored at DENSITY_FLOOR x <n_s> where it divides (V_e from J)

#! curl-B J filter: None -> read from Simulation_params.txt ("Current filter passes", "Resolution")
CURRENT_FILTER_PASSES = None
SIMULATION_RESOLUTION = None

#! ============================================================
#! Arguments and run setup
#! ============================================================
comm = MPI.COMM_WORLD

parser = argparse.ArgumentParser(description="Current, density and energy-conversion maps (merged J_rho + EB_JE)")
add_common_arguments(parser)
parser.add_argument("--dens-var", type=str, default="fN", dest="dens_var", help="Density variable (fN, fN_1, fN_2, ...)")
parser.add_argument("--linear",   action="store_true", help="Linear colour scale for |J| and n/<n> (default: log)")
parser.add_argument("--J-from",   type=str, default="data", choices=["data", "curl"], dest="J_from", help="J from the dump (AMP curl(B) if absent) or always AMP curl(B)")
parser.add_argument("--stats",    type=str, default=None, help="Entity stats CSV: exact J.E (deposited current) for comparison")
args = parser.parse_args()
check_common_arguments(parser, args)
if args.stats is not None and not os.path.isfile(args.stats):
    parser.error(f"--stats: {args.stats} not found")

setup = RunSetup(args, comm, filter_passes=CURRENT_FILTER_PASSES, simulation_resolution=SIMULATION_RESOLUTION)

if args.list_vars:
    if setup.rank == 0:
        print("\n".join(list_variables(setup.files[0])), flush=True)
    raise SystemExit(0)

#! ============================================================
#! Panels: (label, kind, cmap, group)
#! ============================================================
JX_LABEL, JY_LABEL, JZ_LABEL = r"$J_x$", r"$J_y$", r"$J_z$"
JMAG_LABEL   = r"$|J|$"
DENS_LABEL   = r"$n / \langle n \rangle$"
JE_LABEL     = r"$\mathbf{J}\cdot\mathbf{E}$"
EB_LABEL     = r"$\mathbf{E}\cdot\mathbf{B}\,/\,(|\mathbf{E}||\mathbf{B}|)$"
JEPAR_LABEL  = r"$J_\parallel E_\parallel$"
JEPER_LABEL  = r"$\mathbf{J}_\perp\cdot\mathbf{E}_\perp$"

MAGNITUDE_KIND = "seq" if args.linear else "log"

MOMENT_PANELS = [
    (JX_LABEL,   "div",          "seismic", "J_inplane"),
    (JY_LABEL,   "div",          "seismic", "J_inplane"),
    (JZ_LABEL,   "div",          "seismic", "J_z"),
    (JMAG_LABEL, MAGNITUDE_KIND, "inferno", "J_mag"),
    (DENS_LABEL, MAGNITUDE_KIND, "inferno", "density"),
    (JE_LABEL,   "div",          "seismic", "JdotE"),
]
CONVERSION_PANELS = [
    (EB_LABEL,    "div", "seismic", "EB_angle"),
    (JEPAR_LABEL, "div", "seismic", "JE_split"),
    (JEPER_LABEL, "div", "seismic", "JE_split"),
]
CONVERSION_POSITIONS = [(0, 0), (1, 0), (1, 1)]          #! (row, column) of each map; the J rms series is at (0, 1)

SPECIES_SYMBOL = {1: "e", 2: "i"} if setup.is_electron_ion else {1: "e^-", 2: "e^+"}
SPECIES_COLOUR = {1: "tab:blue", 2: "tab:red"}
JSE_LABEL = {s: rf"$\mathbf{{J}}_{{{SPECIES_SYMBOL[s]}}}\cdot\mathbf{{E}}$" for s in (1, 2)}
D_LABEL   = {s: rf"$D_{{{SPECIES_SYMBOL[s]}}}$" for s in (1, 2)}
FRAME_NAME = {1: "electron", 2: ("ion" if setup.is_electron_ion else "positron")}
MAP_TITLES = {D_LABEL[s]: rf"{D_LABEL[s]}   ($\mathbf{{J}}\cdot\mathbf{{E}}$ in the {FRAME_NAME[s]} frame of reference)" for s in (1, 2)}
NONIDEAL_PANELS = [
    (JSE_LABEL[1], "div", "seismic", "JsE"),
    (JSE_LABEL[2], "div", "seismic", "JsE"),
    (D_LABEL[1],   "div", "seismic", "D_nonideal"),
    (D_LABEL[2],   "div", "seismic", "D_nonideal"),
]
NONIDEAL_POSITIONS = [(0, 0), (0, 1), (1, 0), (1, 1)]    #! box-mean series at (0, 2), cumulative species share at (1, 2)
ALL_PANELS = MOMENT_PANELS + CONVERSION_PANELS + NONIDEAL_PANELS

PANEL_UNITS = {JSE_LABEL[1]: r"[$n_0 e c B_0$]", JSE_LABEL[2]: r"[$n_0 e c B_0$]", D_LABEL[1]: r"[$n_0 e c B_0$]", D_LABEL[2]: r"[$n_0 e c B_0$]", JX_LABEL: r"[$n_0 e c$]", JY_LABEL: r"[$n_0 e c$]", JZ_LABEL: r"[$n_0 e c$]", JMAG_LABEL: r"[$n_0 e c$]", DENS_LABEL: "", JE_LABEL: r"[$n_0 e c B_0$]", EB_LABEL: "", JEPAR_LABEL: r"[$n_0 e c B_0$]", JEPER_LABEL: r"[$n_0 e c B_0$]"}

USER_LIMITS = parse_colour_limits(COLOUR_LIMITS, ALL_PANELS)

setup.print_summary([f"Density variable    = {args.dens_var}",
                     f"Magnitude panels    = {'linear' if args.linear else 'log'} colour scale",
                     f"J requested from    = {'the dump (AMP curl(B) if absent)' if args.J_from == 'data' else 'AMP curl(B)'}",
                     f"E.B angle blanked where block-averaged |E| < {E_FLOOR:g} x its RMS"])

#! ============================================================
#! Pass 1: read each local dump once
#! ============================================================
def volume_current_rms(stream, Nx, Ny, Nz):
    #* 3D: (rms J_XY, rms J_Z) over the whole volume from the dump's J, RMS_CHUNK_Z planes at a time; NaN if absent
    sum_xy_sq, sum_z_sq, n_points = 0.0, 0.0, 0
    try:
        for k_start in range(0, Nz, RMS_CHUNK_Z):
            count = [min(RMS_CHUNK_Z, Nz - k_start), int(Ny), int(Nx)]
            Jx, Jy, Jz = (np.asarray(stream.read(name, start=[k_start, 0, 0], count=count), dtype=np.float64) for name in ("fJ1", "fJ2", "fJ3"))
            sum_xy_sq += float(np.sum(Jx**2 + Jy**2))
            sum_z_sq  += float(np.sum(Jz**2))
            n_points  += Jz.size
    except Exception:
        return float("nan"), float("nan")
    return np.sqrt(sum_xy_sq / n_points), np.sqrt(sum_z_sq / n_points)

def mean64(array):
    return float(np.nanmean(array, dtype=np.float64)) if array is not None else float("nan")

def analyse_snapshot(fname):
    """
    One read of one dump -> dict with the block-averaged panels of BOTH figures, the full-resolution box means and the J rms.
    """
    missing = set()
    with Stream(fname, "r") as stream:
        next(stream.steps())
        t_code     = read_time(stream)
        Nx, Ny, Nz = grid_sizes(stream)
        k_mid      = (Nz // 2) if Nz is not None else 0

        Bx, By, Bz = (read_plane(stream, name, Nx, Ny, Nz, k_mid, missing) for name in ("fB1", "fB2", "fB3"))
        Ex, Ey, Ez = (read_plane(stream, name, Nx, Ny, Nz, k_mid, missing) for name in ("fE1", "fE2", "fE3"))
        Jx, Jy, Jz, J_source = read_current(stream, setup, Nx, Ny, Nz, k_mid, missing, J_from=args.J_from)
        density = read_plane(stream, args.dens_var, Nx, Ny, Nz, k_mid, missing)

        #! species densities and velocities (V_e from J if not dumped) and rho_c = AMP div E, for figure 3
        notes = set()
        densities, velocities, _ = species_state(stream, setup, Nx, Ny, Nz, k_mid, missing, notes, J_from=args.J_from, current=(Jx, Jy, Jz, J_source), density_floor=DENSITY_FLOOR)
        charge_density = charge_density_from_gauss(stream, setup, Ex, Ey, Nx, Ny, Nz, k_mid, missing) if (Ex is not None and Ey is not None) else None

        J_xy_rms, J_z_rms, rms_domain = float("nan"), float("nan"), "plane"
        if Nz is not None and J_source == "dump":
            J_xy_rms, J_z_rms = volume_current_rms(stream, Nx, Ny, Nz)
            rms_domain = "volume"

    have_B = Bx is not None and By is not None and Bz is not None
    have_E = Ex is not None and Ey is not None and Ez is not None
    have_J = J_source is not None

    #! J rms of the plane (2D: the whole box)
    if have_J and rms_domain == "plane":
        J_xy_rms = float(np.sqrt(np.mean(Jx.astype(np.float64)**2 + Jy.astype(np.float64)**2)))
        J_z_rms  = float(np.sqrt(np.mean(Jz.astype(np.float64)**2)))

    #! full-resolution box means:  J.E = J_par E_par + J_perp.E_perp,  J_par = J.b,  E_par = E.b,  b = B/|B|
    box_JdotE, box_JE_par, box_JE_perp = float("nan"), float("nan"), float("nan")
    if have_J and have_E:
        JdotE_cell = Jx * Ex + Jy * Ey + Jz * Ez
        box_JdotE  = mean64(JdotE_cell)
        if have_B:
            with np.errstate(divide="ignore", invalid="ignore"):
                inverse_B = 1.0 / np.sqrt(Bx**2 + By**2 + Bz**2)
            JE_par_cell = (Jx * Bx + Jy * By + Jz * Bz) * (Ex * Bx + Ey * By + Ez * Bz) * inverse_B**2
            box_JE_par  = mean64(JE_par_cell)
            box_JE_perp = box_JdotE - box_JE_par
            del JE_par_cell, inverse_B
        del JdotE_cell

    #! species transfer J_s.E = q_s n_s V_s.E and non-ideal D_s = gamma_s [J.(E + V_s x B) - rho_c V_s.E]  (full resolution: box means)
    have_species = have_J and have_E and have_B and charge_density is not None and all(velocities[s] is not None and densities[s] is not None for s in (1, 2))
    box_JsE, box_D = {1: float("nan"), 2: float("nan")}, {1: float("nan"), 2: float("nan")}
    excluded       = {1: float("nan"), 2: float("nan")}
    if have_species:
        for s in (1, 2):
            Vx, Vy, Vz = velocities[s]
            box_JsE[s] = setup.species_charge[s] * mean64(densities[s] * (Vx * Ex + Vy * Ey + Vz * Ez))
            speed_squared = Vx.astype(np.float64)**2 + Vy**2 + Vz**2
            subluminal    = speed_squared < 1.0                                                     #! a reconstructed V_e can exceed c where J/n_e is noisy
            lorentz       = 1.0 / np.sqrt(np.where(subluminal, 1.0 - speed_squared, 1.0))
            E_frame       = (Ex + Vy * Bz - Vz * By, Ey + Vz * Bx - Vx * Bz, Ez + Vx * By - Vy * Bx)        #! E + V_s x B
            D_cell        = lorentz * (Jx * E_frame[0] + Jy * E_frame[1] + Jz * E_frame[2] - charge_density * (Vx * Ex + Vy * Ey + Vz * Ez))
            box_D[s]      = float(np.mean(D_cell[subluminal], dtype=np.float64)) if np.any(subluminal) else float("nan")   #! cells with |V_s| >= c excluded
            excluded[s]   = 1.0 - float(np.mean(subluminal))
            del speed_squared, subluminal, lorentz, E_frame, D_cell

    #! block-average the components FIRST, then form magnitudes, products and angles
    block = block_size(setup, Nx, Ny, BLOCK_DE)
    Bx_b, By_b, Bz_b = (block_average(component, block) for component in (Bx, By, Bz))
    Ex_b, Ey_b, Ez_b = (block_average(component, block) for component in (Ex, Ey, Ez))
    Jx_b, Jy_b, Jz_b = (block_average(component, block) for component in (Jx, Jy, Jz))

    density_map = None
    if density is not None:
        density_mean = float(np.mean(density, dtype=np.float64))                     #! plane mean: the panel reads as a compression factor
        density_map  = block_average(density / density_mean if density_mean > 0.0 else density, block)

    J_mag_map = np.sqrt(Jx_b**2 + Jy_b**2 + Jz_b**2) if have_J else None
    JdotE_map = (Jx_b * Ex_b + Jy_b * Ey_b + Jz_b * Ez_b) if (have_J and have_E) else None

    EB_map, JE_par_map, JE_perp_map = None, None, None
    if have_E and have_B:
        E_mag = np.sqrt(Ex_b**2 + Ey_b**2 + Ez_b**2)
        B_mag = np.sqrt(Bx_b**2 + By_b**2 + Bz_b**2)
        E_rms = float(np.sqrt(np.mean(E_mag.astype(np.float64)**2)))
        valid = (E_mag > E_FLOOR * E_rms) & (B_mag > 0.0)
        EB_map = np.full(E_mag.shape, np.nan, dtype=np.float32)
        EB_map[valid] = ((Ex_b * Bx_b + Ey_b * By_b + Ez_b * Bz_b)[valid] / (E_mag[valid] * B_mag[valid]))
        if have_J:
            with np.errstate(divide="ignore", invalid="ignore"):
                b_x, b_y, b_z = Bx_b / B_mag, By_b / B_mag, Bz_b / B_mag
            JE_par_map  = (Jx_b * b_x + Jy_b * b_y + Jz_b * b_z) * (Ex_b * b_x + Ey_b * b_y + Ez_b * b_z)
            JE_perp_map = JdotE_map - JE_par_map

    JsE_map, D_map = {1: None, 2: None}, {1: None, 2: None}
    if have_species:
        rho_b = block_average(charge_density, block)
        for s in (1, 2):
            V_b   = [block_average(component, block) for component in velocities[s]]
            Js_b  = [block_average(setup.species_charge[s] * densities[s] * component, block) for component in velocities[s]]   #! q n V per cell is linear in the particles
            JsE_map[s] = Js_b[0] * Ex_b + Js_b[1] * Ey_b + Js_b[2] * Ez_b
            speed_b    = V_b[0].astype(np.float64)**2 + V_b[1]**2 + V_b[2]**2
            lorentz_b  = np.where(speed_b < 1.0, 1.0 / np.sqrt(np.where(speed_b < 1.0, 1.0 - speed_b, 1.0)), np.nan)   #! blank |V_b| >= c
            E_frame_b  = (Ex_b + V_b[1] * Bz_b - V_b[2] * By_b, Ey_b + V_b[2] * Bx_b - V_b[0] * Bz_b, Ez_b + V_b[0] * By_b - V_b[1] * Bx_b)
            D_map[s]   = lorentz_b * (Jx_b * E_frame_b[0] + Jy_b * E_frame_b[1] + Jz_b * E_frame_b[2] - rho_b * (V_b[0] * Ex_b + V_b[1] * Ey_b + V_b[2] * Ez_b))

    panels = {JX_LABEL: Jx_b, JY_LABEL: Jy_b, JZ_LABEL: Jz_b, JMAG_LABEL: J_mag_map, DENS_LABEL: density_map, JE_LABEL: JdotE_map, EB_LABEL: EB_map, JEPAR_LABEL: JE_par_map, JEPER_LABEL: JE_perp_map,
              JSE_LABEL[1]: JsE_map[1], JSE_LABEL[2]: JsE_map[2], D_LABEL[1]: D_map[1], D_LABEL[2]: D_map[2]}
    panels = {label: (None if data is None else np.asarray(data, dtype=np.float32)) for label, data in panels.items()}

    return {"fname": fname, "step": step_from_fname(fname), "t_code": t_code, "panels": panels, "missing": missing, "notes": notes, "J_source": J_source, "rms_domain": rms_domain, "has_species": have_species,
            "series": (t_code, J_xy_rms, J_z_rms, box_JdotE, box_JE_par, box_JE_perp, box_JsE[1], box_JsE[2], box_D[1], box_D[2], excluded[1], excluded[2])}

records = [analyse_snapshot(fname) for fname in setup.files_local]

#! ============================================================
#! Exchange: time series, colour limits, warnings
#! ============================================================
series_rows = sorted([row for rows in comm.allgather([record["series"] for record in records]) for row in rows], key=lambda row: row[0])
series      = np.array(series_rows, dtype=float).reshape(-1, 12)
series_time, series_J_xy, series_J_z, series_JdotE, series_JE_par, series_JE_perp, series_J1E, series_J2E, series_D1, series_D2, series_excluded1, series_excluded2 = series.T

#! stats: exact J.E (deposited current) and species kinetic energies T00_s - Rho_s, read on rank 0 and broadcast
stats = None
if setup.rank == 0 and args.stats:
    try:
        raw   = read_stats_csv(args.stats)
        stats = {"time": raw["time"], "J.E": raw["J.E"]}
        for s in (1, 2):
            if f"T00_{s}" in raw and f"Rho_{s}" in raw:
                stats[f"K_{s}"] = raw[f"T00_{s}"] - raw[f"Rho_{s}"]                       #! species kinetic energy [n0 m_e c^2]
    except (OSError, KeyError, ValueError) as error:
        print(f"  [warn] stats file not used: {error}", flush=True)
stats = comm.bcast(stats, root=0)
stats_JdotE_at_dumps = np.interp(series_time, stats["time"], stats["J.E"]) if stats is not None else np.full_like(series_time, np.nan)
has_species = any(comm.allgather(any(record["has_species"] for record in records)))
has_rms = bool(np.any(np.isfinite(series_J_z)))
t_peak  = float(series_time[np.nanargmax(series_J_z)]) if has_rms else float("nan")        #! time of maximum J_Z rms

missing_all  = set().union(*comm.allgather(set().union(*[record["missing"] for record in records]) if records else set()))
sources_all  = set().union(*comm.allgather({record["J_source"] for record in records}))
domains_all  = set().union(*comm.allgather({record["rms_domain"] for record in records}))
notes_all    = set().union(*comm.allgather(set().union(*[record["notes"] for record in records]) if records else set()))

if setup.per_frame:
    fixed_limits = None
else:
    local_extrema = {}
    for record in records:
        accumulate_extrema(local_extrema, record["panels"], ALL_PANELS, AUTO_PERCENTILE)
    fixed_limits = limits_from_extrema(merge_extrema(comm.allgather(local_extrema), ALL_PANELS), ALL_PANELS, USER_LIMITS)

if setup.rank == 0:
    if missing_all:
        print(f"  [warn] not in the dumps (panels left blank or J from curl B): {', '.join(sorted(missing_all))}", flush=True)
    print(f"    J from              = {', '.join(sorted(str(source) for source in sources_all))}", flush=True)
    print(f"    J rms over the      = {', '.join(sorted(domains_all))}", flush=True)
    if notes_all:
        print(f"    Reconstructed       = {'; '.join(sorted(notes_all))}", flush=True)
    if not has_species:
        print("  [note] no species velocities/densities (V_s, N): figure 3 (species and non-ideal transfer) is skipped", flush=True)
    if has_rms:
        print(f"    J_Z rms peaks at t  = {t_peak:.4g}  (t c/L_x = {t_peak / setup.Lx:.4g}): {np.nanmax(series_J_z):.4g}", flush=True)
        if t_peak == series_time[-1]:
            print("  [note] the peak is at the LAST snapshot: J_Z rms may still be growing", flush=True)
    if stats is not None:
        #! the dump <J.E> must reproduce the stats J.E (same J and E); a growing ratio > 1 is the curl-B noise bias
        significant = np.abs(stats_JdotE_at_dumps) > 0.05 * np.nanmax(np.abs(stats_JdotE_at_dumps))
        ratio = series_JdotE[significant] / stats_JdotE_at_dumps[significant]
        if ratio.size:
            print(f"    <J.E> dump / stats  = median {np.median(ratio):.3g}, range [{np.min(ratio):.3g}, {np.max(ratio):.3g}]  ({ratio.size} dumps)", flush=True)
            if not (0.8 < np.median(ratio) < 1.25):
                print("  [warn] the dump <J.E> disagrees with the stats: J.E box means (and J_par E_par, J_s.E, D_s) are NOT reliable"
                      + (" -- J is from curl(B); dump J and use --J-from data" if "AMP curl(B)" in sources_all else ""), flush=True)
    for s, series_excluded in ((1, series_excluded1), (2, series_excluded2)):
        if np.any(series_excluded > 0.0):
            print(f"  [note] D_{s}: up to {np.nanmax(series_excluded):.2e} of the cells have |V_{s}| >= c (reconstructed velocity) and are excluded", flush=True)
    if fixed_limits is not None:
        print_limits(fixed_limits, USER_LIMITS, f"Colour limits (automatic from all {len(series_time)} snapshots unless set by hand):")

    #! J_rms.txt: the first five columns keep the old layout
    eddy_column = series_time / setup.t_eddy if setup.t_eddy is not None else np.full_like(series_time, np.nan)
    table  = np.column_stack([series_time, series_time / setup.Lx, eddy_column, series_J_xy, series_J_z, series_JdotE, series_JE_par, series_JE_perp])
    header = ("RMS current and box-mean energy transfer, one row per field dump; J in n0 e c, J.E in n0 e c B0, time in code units\n"
              "J_XY_rms = sqrt(<J_x^2 + J_y^2>), J_Z_rms = sqrt(<J_z^2>) over the " + ", ".join(sorted(domains_all)) + "; <.> = full-resolution mean of the (mid-)plane; t_peak (max J_Z_rms) = " + f"{t_peak:.6g}" + "\n"
              + "".join(f"{name:>17s}" for name in ("time", "t c/L_x", "t/tau_eddy", "J_XY_rms", "J_Z_rms", "<J.E>", "<J_par E_par>", "<J_perp.E_perp>")))
    np.savetxt(os.path.join(setup.outdir, "J_rms.txt"), table, fmt="%17.8e", header=header, comments="# ")
    print(f"Wrote {os.path.join(setup.outdir, 'J_rms.txt')}", flush=True)

    if has_species:
        transfer_table  = np.column_stack([series_time, eddy_column, series_JdotE, stats_JdotE_at_dumps, series_J1E, series_J2E, series_D1, series_D2, series_excluded1, series_excluded2])
        transfer_header = ("Box-mean energy transfer, one row per field dump (full-resolution means of the (mid-)plane), in n0 e c B0; time in code units\n"
                           f"J_s.E = q_s n_s V_s.E (species 1 = {setup.species_name[1]}, 2 = {setup.species_name[2]});  D_s = gamma_s [J.(E + V_s x B) - rho_c V_s.E],  rho_c = AMP div E;\n"
                           "<J.E>_stats = the stats J.E interpolated to the dump times (NaN without --stats); excluded_s = fraction of cells with |V_s| >= c left out of <D_s>\n"
                           + "".join(f"{name:>17s}" for name in ("time", "t/tau_eddy", "<J.E>", "<J.E>_stats", "<J_1.E>", "<J_2.E>", "<D_1>", "<D_2>", "excluded_1", "excluded_2")))
        np.savetxt(os.path.join(setup.outdir, "energy_transfer.txt"), transfer_table, fmt="%17.8e", header=transfer_header, comments="# ")
        print(f"Wrote {os.path.join(setup.outdir, 'energy_transfer.txt')}", flush=True)
    print(" ", flush=True)

#! ============================================================
#! Pass 2: plot the local snapshots
#! ============================================================
extent        = setup.map_extent()
plane_or_box  = "plane" if setup.is_3d else "box"

for record in records:
    panels = record["panels"]
    limits = fixed_limits if fixed_limits is not None else limits_from_extrema(accumulate_extrema({}, panels, ALL_PANELS, AUTO_PERCENTILE), ALL_PANELS, USER_LIMITS)
    title  = setup.time_label(record["t_code"], record["step"])
    box_means = {JE_LABEL: record["series"][3], JEPAR_LABEL: record["series"][4], JEPER_LABEL: record["series"][5]}

    def panel_title(label):
        value = box_means.get(label)
        return f"{label}   ({plane_or_box} mean = {value:.3g})" if (value is not None and np.isfinite(value)) else label

    #* figure 1: current and density
    fig, axs = plt.subplots(2, 3, figsize=(12, 6))
    for ax, (label, kind, cmap, group) in zip(axs.flat, MOMENT_PANELS):
        draw_map(fig, ax, panels[label], kind, cmap, limits[group], extent, setup.length_symbol, panel_title(label), PANEL_UNITS[label])
    fig.suptitle(title, fontsize=14, y=1.00)
    fig.tight_layout()
    fig.savefig(os.path.join(setup.outdir, f"moments_2D_{record['step']:09d}.png"), dpi=150)
    plt.close(fig)

    #* figure 2: E.B angle, J rms series, J.E split along / across b
    fig, axs = plt.subplots(2, 2, figsize=(11, 9))
    for (row, column), (label, kind, cmap, group) in zip(CONVERSION_POSITIONS, CONVERSION_PANELS):
        draw_map(fig, axs[row, column], panels[label], kind, cmap, limits[group], extent, setup.length_symbol, panel_title(label), PANEL_UNITS[label])

    ax = axs[0, 1]
    ax.set_title(r"RMS current density")
    if has_rms:
        ax.plot(series_time / setup.Lx, series_J_xy, color="blue", lw=1.6, label=r"$J_{\rm XY}^{\rm rms}$ (in plane)")
        ax.plot(series_time / setup.Lx, series_J_z,  color="red",  lw=1.6, label=r"$J_{\rm Z}^{\rm rms}$ (out of plane)")
        ax.axvline(t_peak / setup.Lx, color="green", lw=1.2, ls="--")
        ax.plot([t_peak / setup.Lx], [np.nanmax(series_J_z)], "o", color="green", ms=5)
        ax.annotate(r"$t_{\rm peak}$", (t_peak / setup.Lx, np.nanmax(series_J_z)), textcoords="offset points", xytext=(5, -16), color="green", fontsize=11)
        if np.isfinite(record["t_code"]):
            ax.axvline(record["t_code"] / setup.Lx, color="0.5", lw=1.0)
        ax.set_ylim(bottom=0.0)
        ax.legend(fontsize=10, loc="lower right")
    else:
        ax.text(0.5, 0.5, "J not available", transform=ax.transAxes, ha="center", va="center", fontsize=11, color="0.5")
    ax.set_xlabel(r"$t\,c/L_x$")
    ax.set_ylabel(r"$J^{\rm rms}$ [$n_0 e c$]")
    ax.tick_params(axis="both", which="major", labelsize=10, length=6)

    fig.suptitle(title, fontsize=14, y=1.00)
    fig.tight_layout()
    fig.savefig(os.path.join(setup.outdir, f"EB_JE_2D_{record['step']:09d}.png"), dpi=150)
    plt.close(fig)

    #* figure 3: species and non-ideal energy transfer
    if has_species:
        fig, axs = plt.subplots(2, 3, figsize=(17, 9.5))
        for (row, column), (label, kind, cmap, group) in zip(NONIDEAL_POSITIONS, NONIDEAL_PANELS):
            draw_map(fig, axs[row, column], panels[label], kind, cmap, limits[group], extent, setup.length_symbol, MAP_TITLES.get(label, label), PANEL_UNITS[label])
        time_values, time_axis_label = setup.time_axis(series_time)
        snapshot_time = setup.time_axis(record["t_code"])[0]

        ax = axs[0, 2]
        ax.plot(time_values, series_JdotE, color="k", lw=1.6, label=r"$\langle\mathbf{J}\cdot\mathbf{E}\rangle$")
        if stats is not None:
            ax.plot(setup.time_axis(stats["time"])[0], stats["J.E"], color="k", lw=1.2, ls=":", label=r"$\langle\mathbf{J}\cdot\mathbf{E}\rangle$ stats (exact)")
        for s, series_JsE, series_D in ((1, series_J1E, series_D1), (2, series_J2E, series_D2)):
            ax.plot(time_values, series_JsE, color=SPECIES_COLOUR[s], lw=1.6, label=rf"$\langle\mathbf{{J}}_{{{SPECIES_SYMBOL[s]}}}\cdot\mathbf{{E}}\rangle$")
            ax.plot(time_values, series_D,   color=SPECIES_COLOUR[s], lw=1.4, ls="--", label=rf"$\langle D_{{{SPECIES_SYMBOL[s]}}}\rangle$")
        ax.axhline(0.0, color="0.5", lw=0.8)
        ax.axvline(snapshot_time, color="0.5", lw=1.0)
        ax.set_title(f"{plane_or_box.capitalize()}-mean energy transfer")
        ax.set_ylabel(r"[$n_0 e c B_0$]")

        #! cumulative share of the field-to-particle transfer received by each species:  int <J_s.E> dt / int <J.E> dt
        ax = axs[1, 2]
        total_transfer = np.concatenate([[0.0], np.cumsum(0.5 * (series_JdotE[1:] + series_JdotE[:-1]) * np.diff(series_time))])
        scale = np.nanmax(np.abs(total_transfer)) if np.any(np.isfinite(total_transfer)) else 0.0
        for s, series_JsE in ((1, series_J1E), (2, series_J2E)):
            species_transfer = np.concatenate([[0.0], np.cumsum(0.5 * (series_JsE[1:] + series_JsE[:-1]) * np.diff(series_time))])
            with np.errstate(invalid="ignore", divide="ignore"):
                share = np.where(np.abs(total_transfer) > 1e-3 * scale, species_transfer / total_transfer, np.nan)
            ax.plot(time_values, share, color=SPECIES_COLOUR[s], lw=1.6, label=rf"$\int\langle\mathbf{{J}}_{{{SPECIES_SYMBOL[s]}}}\cdot\mathbf{{E}}\rangle dt\,/\int\langle\mathbf{{J}}\cdot\mathbf{{E}}\rangle dt$")
        if stats is not None and "K_1" in stats and "K_2" in stats:
            #! exact shares from the stats:  int <J_s.E> dt / rho0 = Delta K_s,  share_s = Delta K_s / (Delta K_1 + Delta K_2)
            gains = {s: stats[f"K_{s}"] - stats[f"K_{s}"][0] for s in (1, 2)}
            total_gain = gains[1] + gains[2]
            gain_scale = np.nanmax(np.abs(total_gain))
            for s in (1, 2):
                with np.errstate(invalid="ignore", divide="ignore"):
                    exact_share = np.where(np.abs(total_gain) > 1e-3 * gain_scale, gains[s] / total_gain, np.nan)
                ax.plot(setup.time_axis(stats["time"])[0], exact_share, color=SPECIES_COLOUR[s], lw=1.2, ls=":", label=rf"$\Delta K_{{{SPECIES_SYMBOL[s]}}} / \Delta K$ stats (exact)")
        ax.axhline(0.0, color="0.5", lw=0.8)
        ax.axhline(1.0, color="0.5", lw=0.8, ls=":")
        ax.axvline(snapshot_time, color="0.5", lw=1.0)
        ax.set_title("Cumulative species share of J.E")
        for ax in (axs[0, 2], axs[1, 2]):
            ax.set_xlabel(time_axis_label)
            ax.tick_params(axis="both", which="major", labelsize=10, length=6)
            ax.legend(fontsize=9)
        fig.suptitle(title, fontsize=14, y=1.00)
        fig.tight_layout()
        fig.savefig(os.path.join(setup.outdir, f"nonideal_2D_{record['step']:09d}.png"), dpi=150)
        plt.close(fig)

    print(f"Saved moments_2D, EB_JE_2D{', nonideal_2D' if has_species else ''} for step {record['step']:09d}", flush=True)

comm.Barrier()
if setup.rank == 0:
    print("\nDone.\n\n--------------------------\n\n", flush=True)