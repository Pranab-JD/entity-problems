"""
Created on Tue Nov 03 2026   (shared-module version: Sun Nov 29 2026)

@author: Pranab JD, Claude AI

Decaying kinetic turbulence -- B and E snapshots.

Usage:

    input="/scratch/project_465002528/pjd/turbulence/fields/"
    output="/scratch/project_465002528/pjd/turbulence/plots/"

    srun python3 ../postprocessing/Plot_B_E.py "$input" "$output" --Lx 500.0 --Ly 500.0 --larmor0 10.0 --mass-ratio 100

    Required:  --Lx, --Ly (--Lz for 3D), --larmor0, --mass-ratio        (see analysis_module.add_common_arguments)
    Optional:  --skindepth0, --b-guide, --params, --u-rms, --t-eddy, --per-frame, --list-vars
               --linear     linear colour scale for |B_XY| and |E_XY| (default: log)

Inputs (TOML [output.fields] quantities):  "B", "E"

Outputs
-------
    fields_2D_NNNNNNNNN.png     B_x, B_y, B_z, |B_XY|, E_x, E_y, E_z, |E_XY|      (2 x 4 panels)
    B_E_rms.txt                 one row per dump: time, t c/L_x, t/tau_eddy, dB_XY_rms, dB_Z_rms, E_XY_rms, E_Z_rms
                                (dB_Z = B_z - <B_z>: the compressive fluctuation; rms over the (mid-)plane, full resolution)

Maps are block-averaged over BLOCK_DE x BLOCK_DE [d_e]; the in-plane magnitudes are formed from the block-averaged
components, so particle noise in E is not rectified into |E_XY|. The colour limits are fixed across ALL snapshots
(COLOUR_LIMITS, else automatic), so a decaying amplitude looks like one.

Parallelisation: snapshots round-robin over MPI ranks, each dump read once; the ranks exchange colour extrema and the
rms time series (allgather), then plot their own snapshots.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
from mpi4py import MPI
from adios2 import Stream
import argparse, os
import matplotlib.pyplot as plt

from analysis_module import (add_common_arguments, check_common_arguments, RunSetup, list_variables, step_from_fname, read_time, grid_sizes, read_plane, block_size, block_average, parse_colour_limits, accumulate_extrema, merge_extrema, limits_from_extrema, print_limits, draw_map)

#! ============================================================
#! Settings
#! ============================================================
BLOCK_DE        = 1.0          #! maps are block-averaged over BLOCK_DE x BLOCK_DE [d_e]
AUTO_PERCENTILE = 99.5         #! automatic limits: this percentile of the data over ALL snapshots

#! Colour limits, as they appear on the colourbar; None -> automatic (the log prints the limits used)
COLOUR_LIMITS = {
    "B_inplane": None,         #! B_x and B_y:     V -> [-V, V]      [B0]
    "B_z":       None,         #! B_z:             (LOW, HIGH)       [B0]
    "B_mag":     None,         #! |B_XY|:          (LOW, HIGH)       [B0]
    "E_inplane": None,         #! E_x and E_y:     V -> [-V, V]      [B0]
    "E_z":       None,         #! E_z:             V -> [-V, V]      [B0]
    "E_mag":     None,         #! |E_XY|:          (LOW, HIGH)       [B0]
}

#! ============================================================
#! Arguments and run setup
#! ============================================================
comm = MPI.COMM_WORLD

parser = argparse.ArgumentParser(description="B and E maps")
add_common_arguments(parser)
parser.add_argument("--linear", action="store_true", help="Linear colour scale for |B_XY| and |E_XY| (default: log)")
args = parser.parse_args()
check_common_arguments(parser, args)

setup = RunSetup(args, comm)

if args.list_vars:
    if setup.rank == 0:
        print("\n".join(list_variables(setup.files[0])), flush=True)
    raise SystemExit(0)

#! ============================================================
#! Panels: (label, kind, cmap, group)
#! ============================================================
MAGNITUDE_KIND = "seq" if args.linear else "log"

PANELS = [
    (r"$B_x$",      "div",          "seismic", "B_inplane"),
    (r"$B_y$",      "div",          "seismic", "B_inplane"),
    (r"$B_z$",      "seq",          "plasma",  "B_z"),
    (r"$|B_{XY}|$", MAGNITUDE_KIND, "inferno", "B_mag"),
    (r"$E_x$",      "div",          "seismic", "E_inplane"),
    (r"$E_y$",      "div",          "seismic", "E_inplane"),
    (r"$E_z$",      "div",          "seismic", "E_z"),
    (r"$|E_{XY}|$", MAGNITUDE_KIND, "inferno", "E_mag"),
]
USER_LIMITS = parse_colour_limits(COLOUR_LIMITS, PANELS)

setup.print_summary([f"Magnitude panels    = {'linear' if args.linear else 'log'} colour scale"])

#! ============================================================
#! Pass 1: read each local dump once
#! ============================================================
def rms(*components):
    #* sqrt(<sum of squares>) at full resolution
    return float(np.sqrt(np.mean(sum(component.astype(np.float64)**2 for component in components))))

def analyse_snapshot(fname):
    missing = set()
    with Stream(fname, "r") as stream:
        next(stream.steps())
        t_code     = read_time(stream)
        Nx, Ny, Nz = grid_sizes(stream)
        k_mid      = (Nz // 2) if Nz is not None else 0
        Bx, By, Bz = (read_plane(stream, name, Nx, Ny, Nz, k_mid, missing) for name in ("fB1", "fB2", "fB3"))
        Ex, Ey, Ez = (read_plane(stream, name, Nx, Ny, Nz, k_mid, missing) for name in ("fE1", "fE2", "fE3"))

    have_B = Bx is not None and By is not None and Bz is not None
    have_E = Ex is not None and Ey is not None and Ez is not None

    #! rms fluctuations (full resolution): in-plane B, compressive dB_z = B_z - <B_z>, in-plane E, E_z
    dB_xy_rms = rms(Bx, By) if have_B else float("nan")
    dB_z_rms  = rms(Bz - float(np.mean(Bz, dtype=np.float64))) if have_B else float("nan")
    E_xy_rms  = rms(Ex, Ey) if have_E else float("nan")
    E_z_rms   = rms(Ez) if have_E else float("nan")

    #! block-average the components FIRST, then the in-plane magnitudes |B_XY| = sqrt(B_x^2 + B_y^2), |E_XY| = sqrt(E_x^2 + E_y^2)
    block = block_size(setup, Nx, Ny, BLOCK_DE)
    Bx_b, By_b, Bz_b = (block_average(component, block) for component in (Bx, By, Bz))
    Ex_b, Ey_b, Ez_b = (block_average(component, block) for component in (Ex, Ey, Ez))
    panels = {r"$B_x$": Bx_b, r"$B_y$": By_b, r"$B_z$": Bz_b, r"$|B_{XY}|$": (np.sqrt(Bx_b**2 + By_b**2) if have_B else None),
              r"$E_x$": Ex_b, r"$E_y$": Ey_b, r"$E_z$": Ez_b, r"$|E_{XY}|$": (np.sqrt(Ex_b**2 + Ey_b**2) if have_E else None)}
    panels = {label: (None if data is None else np.asarray(data, dtype=np.float32)) for label, data in panels.items()}
    return {"step": step_from_fname(fname), "t_code": t_code, "panels": panels, "missing": missing, "series": (t_code, dB_xy_rms, dB_z_rms, E_xy_rms, E_z_rms)}

records = [analyse_snapshot(fname) for fname in setup.files_local]

#! ============================================================
#! Exchange: rms series, colour limits, warnings
#! ============================================================
series = np.array(sorted([row for rows in comm.allgather([record["series"] for record in records]) for row in rows], key=lambda row: row[0]), dtype=float).reshape(-1, 5)
missing_all = set().union(*comm.allgather(set().union(*[record["missing"] for record in records]) if records else set()))

if setup.per_frame:
    fixed_limits = None
else:
    local_extrema = {}
    for record in records:
        accumulate_extrema(local_extrema, record["panels"], PANELS, AUTO_PERCENTILE)
    fixed_limits = limits_from_extrema(merge_extrema(comm.allgather(local_extrema), PANELS), PANELS, USER_LIMITS)

if setup.rank == 0:
    if missing_all:
        print(f"  [warn] not in the dumps, panels left blank: {', '.join(sorted(missing_all))}", flush=True)
    if fixed_limits is not None:
        print_limits(fixed_limits, USER_LIMITS, f"Colour limits (automatic from all {len(series)} snapshots unless set by hand):")
    time = series[:, 0]
    eddy_column = time / setup.t_eddy if setup.t_eddy is not None else np.full_like(time, np.nan)
    header = ("RMS fluctuations over the (mid-)plane at full resolution, one row per field dump; B, E in B0, time in code units\n"
              "dB_XY_rms = sqrt(<B_x^2 + B_y^2>), dB_Z_rms = sqrt(<(B_z - <B_z>)^2>), E_XY_rms = sqrt(<E_x^2 + E_y^2>), E_Z_rms = sqrt(<E_z^2>)\n"
              + "".join(f"{name:>17s}" for name in ("time", "t c/L_x", "t/tau_eddy", "dB_XY_rms", "dB_Z_rms", "E_XY_rms", "E_Z_rms")))
    np.savetxt(os.path.join(setup.outdir, "B_E_rms.txt"), np.column_stack([time, time / setup.Lx, eddy_column, series[:, 1:]]), fmt="%17.8e", header=header, comments="# ")
    print(f"Wrote {os.path.join(setup.outdir, 'B_E_rms.txt')}\n", flush=True)

#! ============================================================
#! Pass 2: plot the local snapshots
#! ============================================================
extent = setup.map_extent()
UNITS  = r"[$B_0$]"

for record in records:
    panels = record["panels"]
    limits = fixed_limits if fixed_limits is not None else limits_from_extrema(accumulate_extrema({}, panels, PANELS, AUTO_PERCENTILE), PANELS, USER_LIMITS)
    fig, axs = plt.subplots(2, 4, figsize=(16, 8))
    for ax, (label, kind, cmap, group) in zip(axs.flat, PANELS):
        draw_map(fig, ax, panels[label], kind, cmap, limits[group], extent, setup.length_symbol, label, UNITS)
    fig.suptitle(setup.time_label(record["t_code"], record["step"]), fontsize=14, y=1.00)
    fig.tight_layout()
    fig.savefig(os.path.join(setup.outdir, f"fields_2D_{record['step']:09d}.png"), dpi=150)
    plt.close(fig)
    print(f"Saved fields_2D_{record['step']:09d}.png", flush=True)

comm.Barrier()
if setup.rank == 0:
    print("\nDone.\n\n--------------------------\n\n", flush=True)