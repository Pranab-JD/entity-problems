"""
Created on Sat Jun 13 2026

@author: Pranab JD, Claude AI

Plot particle spectra dN/dln(gamma-1) from entity's spectra.*.bp files.
One panel per species, lines overlaid and coloured by t c / L_x.
Optional second row: spectra in the LOCAL FLUID FRAME of each species, from the particle dumps and the dumped bulk velocity V_s.

Top axis: relativistic gyroradius at B = B_guide in units of the species' own skin depth (cold, at the density per species n_s):
    electrons, positrons:  r_L / d_e,   d_e = skindepth0 / sqrt(n_s)
    ions:                  r_L / d_i,   d_i = sqrt(m_i/m_e) skindepth0 / sqrt(n_s)
    r_L = larmor0 (m_s/m_e) u / B_guide,  u = sqrt(gamma^2 - 1)   =>   r_L / d_s = larmor0 sqrt(m_s/m_e) sqrt(n_s) u / (B_guide skindepth0)
    n_s in units of n0 (n0 counts both species; n_s = 0.5 by default, --species-density)

Fluid-frame spectra (second row, with --particles and --fields)
---------------------------------------------------------------
    The lab-frame spectrum counts each particle's gamma - 1, i.e. thermal motion PLUS the bulk flow of its fluid element. For ions in
    decaying turbulence the flow can exceed the thermal energy (u_rms^2/2 > 3 theta_i/2), so the decay of the flow and the heating
    nearly cancel in the lab frame. The fluid-frame spectrum removes the local flow:
        gamma' = Gamma (gamma - V.u)                     (u: particle four-velocity, gamma = sqrt(1 + u^2); V: local 3-velocity of species s)
        gamma' - 1 = G + g + G g - (1 + G) V.u           g = u^2 / (sqrt(1 + u^2) + 1),  G = Gamma - 1 = V^2 / ((1 + sqrt(1 - V^2)) sqrt(1 - V^2))
                                                         (cancellation-free; non-relativistically |u - V|^2 / 2)
    V: the dumped V_s (Entity "V_s", mean 3-velocity at cell centres) averaged over blocks of --fluid-block [code length], so the
       particle noise in V does not leak into the spectrum; each particle takes the V of the block it is in (periodic box).
    Particles: Entity [output.particles] (X physical coordinates, U four-velocities, W weights if present; every stride-th particle).
    Particle and field dumps are paired by the step number in the file name.
    Checks printed per snapshot and species:
        outside   = fraction of particles outside [origin, origin + L): must be ~0 (wrong --origin or box lengths otherwise)
        V check   = <w v.V> / <w V^2>: ~1 if the dumped V is the particles' mean velocity (catches a mis-scaled V, e.g. V/m_s)
        thermal   = <gamma' - 1> / <gamma - 1>: the fraction of the lab-frame kinetic energy that is not bulk flow

Usage
-----
    spectra="/scratch/project_465003132/RMR_pair_3D/sigma_10_Z100/RMR/spectra"
    output="/scratch/project_465003132/RMR_pair_3D/sigma_10_Z100/RMR/plots"

    srun -N 1 -n 1 python3 -u ../postprocessing/Plot_spectra.py "$spectra" "$output" \
        --Lx 256 --R 64 --larmor0 0.5 --skindepth0 1 --mass-ratio 1

    with fluid-frame spectra (2D, ions):
    srun -N 1 -n 1 python3 -u ../postprocessing/Plot_spectra.py "$spectra" "$output" \
        --Lx 500 --Ly 500 --larmor0 1.414 --mass-ratio 100 --particles "$particles" --fields "$fields" --fluid-species 2

    Required:
        --Lx          box length along X in code units (sets the t c/L_x normalisation)
        --larmor0     [scales] larmor0, for the gyroradius axis along the top
        --mass-ratio  species 2 / species 1 mass: 1 = pair plasma (species 2 = positrons), > 1 = electron-ion plasma (species 2 = ions)

    Optional:
        --skindepth0     [scales] skindepth0 = d0 (default 1), defined with the total density n0
        --species-density  density per species n_s [n0] for the skin depth on the top axis (default 0.5)
        --b-guide        guide field [B0] for the gyroradius axis (default 1)
        --R              tube radius in code units; adds t c/R to the figure title
        --species        comma-separated species indices (default "1,2")
        --list_vars      print the BP variable names (spectra, and the first particle / field dump if given) and exit
        --particles      directory with the particle dumps (PARTICLE_GLOB): adds the fluid-frame row
        --fields         directory with the field dumps holding V_s (FIELD_GLOB); required with --particles
        --Ly, --Lz       box lengths [code units]; --Ly required with --particles (2D and 3D), --Lz in 3D
        --origin         lower box corner "x0,y0[,z0]" [code units] (default 0)
        --fluid-species  comma-separated species for the fluid-frame row (default "2")
        --fluid-block    block size [code length] for averaging V_s (default: skindepth0)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")

from adios2 import Stream

import argparse, os, glob, re
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize

#! ============================================================
#! USER SETTINGS
#! ============================================================
#! Axis limits; None -> auto on that side. The Y limits are shared by every species.
#! Y is a RATIO to the initial peak, not a count, so 1.0 is the t = 0 peak.
Y_MIN, Y_MAX           = 1e-4, 2.0
XLIGHT_MIN, XLIGHT_MAX = 1e-3, 5e1         #! electrons and positrons
XION_MIN, XION_MAX     = 1e-4, 5e0         #! ions

TIME_KEY   = "Time"
BIN_VARS   = ["sEbn", "ebins", "e_bins", "bins", "energy", "gamma"]        #! first match wins
COUNT_VARS = ["sN_{s}", "sN{s}", "spectrum_{s}", "f_{s}", "N{s}"]          #! {s} = species index

#! Fluid-frame spectra
PARTICLE_GLOB          = "particles.*.bp"                                  #! particle dumps in --particles
FIELD_GLOB             = "*.bp"                                            #! field dumps in --fields (paired with the particles by step)
POSITION_VARS          = ["pX{i}_{s}"]                                     #! {i} = 1, 2, 3 component, {s} = species; first match wins
FOURVELOCITY_VARS      = ["pU{i}_{s}"]
WEIGHT_VARS            = ["pW_{s}"]                                        #! optional; unit weights if absent
BULK_VELOCITY_VARS     = ["fV{i}_{s}"]                                     #! dumped mean 3-velocity of species s (TOML "V_s")
PARTICLE_CHUNK         = 10_000_000                                        #! particles read per chunk (memory)
FLUID_LOG_EDGES        = (-7.0, 3.0, 400)                                  #! log10(gamma' - 1): min, max, number of bins
OUTSIDE_TOLERANCE      = 1.0e-3                                            #! abort if more particles than this fraction lie outside the box
VELOCITY_CHECK_RANGE   = (0.8, 1.25)                                       #! warn if <w v.V> / <w V^2> is outside this range

#! ============================================================
#! Args
#! ============================================================
parser = argparse.ArgumentParser()
parser.add_argument("base",         type=str)
parser.add_argument("outdir",       type=str)
parser.add_argument("--Lx",         type=float, required=True)
parser.add_argument("--Ly",         type=float, default=None, help="box length along Y [code units]; required with --particles")
parser.add_argument("--Lz",         type=float, default=None, help="box length along Z [code units]; required with --particles in 3D")
parser.add_argument("--R",          type=float, default=None, help="tube radius in code units; adds t c/R to the title")
parser.add_argument("--larmor0",    type=float, required=True)
parser.add_argument("--skindepth0", type=float, default=1.0, help="[scales] skindepth0 = d0, defined with the total density n0: d_s = sqrt(m_s/(m_e n_s)) skindepth0")
parser.add_argument("--species-density", dest="species_density", type=float, default=0.5, help="density per species n_s [n0] for the top-axis skin depth (n0 counts both species; default 0.5)")
parser.add_argument("--b-guide",    dest="b_guide", type=float, default=1.0, help="guide field [B0] for the gyroradius axis")
parser.add_argument("--mass-ratio", dest="mass_ratio", type=float, required=True, help="m_2/m_1: 1 = pair plasma, > 1 = electron-ion plasma")
parser.add_argument("--species",    type=str, default="1,2")
parser.add_argument("--list_vars",  action="store_true")
parser.add_argument("--particles",  type=str, default=None, help="directory with the particle dumps: adds fluid-frame spectra")
parser.add_argument("--fields",     type=str, default=None, help="directory with the field dumps holding V_s (required with --particles)")
parser.add_argument("--origin",     type=str, default=None, help="lower box corner 'x0,y0[,z0]' in code units (default 0)")
parser.add_argument("--fluid-species", dest="fluid_species", type=str, default="2", help="species for the fluid-frame row (default 2)")
parser.add_argument("--fluid-block",   dest="fluid_block", type=float, default=None, help="block size [code length] for averaging V_s (default skindepth0)")

args = parser.parse_args()

BASE, OUTDIR = args.base, args.outdir
SPECIES      = [int(s) for s in args.species.split(",") if s.strip() != ""]
LX, LARMOR0  = float(args.Lx), float(args.larmor0)
SKINDEPTH0   = float(args.skindepth0)
SPECIES_DENSITY = float(args.species_density)   #! n_s / n0 per species
B_GUIDE      = float(args.b_guide)
R_TUBE       = float(args.R) if args.R is not None else None
MR           = float(args.mass_ratio)
IS_PAIR      = (MR == 1.0)                       #! mass ratio 1 -> species 2 = positrons; > 1 -> species 2 = ions

FLUID_ENABLED = args.particles is not None
FLUID_SPECIES = [int(s) for s in args.fluid_species.split(",") if s.strip() != ""] if FLUID_ENABLED else []
FLUID_BLOCK   = float(args.fluid_block) if args.fluid_block is not None else SKINDEPTH0

if LX <= 0.0:
    parser.error("--Lx must be positive")
if LARMOR0 <= 0.0:
    parser.error("--larmor0 must be positive")
if SKINDEPTH0 <= 0.0:
    parser.error("--skindepth0 must be positive")
if SPECIES_DENSITY <= 0.0:
    parser.error("--species-density must be positive")
if B_GUIDE == 0.0:
    parser.error("--b-guide must be nonzero")
if R_TUBE is not None and R_TUBE <= 0.0:
    parser.error("--R must be positive")
if MR < 1.0:
    parser.error("--mass-ratio must be >= 1 (species 1 = electrons is the lighter species)")
if FLUID_ENABLED:
    if args.fields is None:
        parser.error("--particles needs --fields (the field dumps holding V_s)")
    if args.Ly is None or args.Ly <= 0.0:
        parser.error("--particles needs a positive --Ly")
    if args.Lz is not None and args.Lz <= 0.0:
        parser.error("--Lz must be positive")
    if FLUID_BLOCK <= 0.0:
        parser.error("--fluid-block must be positive")
    if not FLUID_SPECIES:
        parser.error("--fluid-species is empty")

os.makedirs(OUTDIR, exist_ok=True)

files = sorted(glob.glob(f"{BASE}/spectra.*.bp"))
if len(files) == 0:
    raise SystemExit(f"No spectra.*.bp in {BASE}   (is [output.spectra] enable = true in the TOML?)")

#! ============================================================
#! Helpers
#! ============================================================
def read_time(stream):
    """Simulation time in code units: variable first, then attribute."""
    for getter in (lambda: stream.read(TIME_KEY), lambda: stream.read_attribute(TIME_KEY)):
        try:
            v = getter()
            if v is not None:
                return float(np.asarray(v).ravel()[0])
        except Exception:
            pass
    return float("nan")

def available_vars(stream):
    try:
        return list(stream.available_variables().keys())
    except Exception:
        return []

def pick_var(names, candidates, s=None, i=None):
    """First candidate present in the file; {s} is filled with the species index and {i} with the component when given."""
    for cand in candidates:
        name = cand.format(s=s, i=i) if (s is not None or i is not None) else cand
        if name in names:
            return name
    return None

def species_info(sp):
    """
    Label, X limits, mass m_s/m_e and the skin-depth symbol for one species index.
    Species 1 is the electron; species 2 is a positron for mass ratio 1 and an ion otherwise.
    """
    if sp == 1:
        return "Electron", XLIGHT_MIN, XLIGHT_MAX, 1.0, "e"
    if sp == 2:
        return ("Positron", XLIGHT_MIN, XLIGHT_MAX, 1.0, "e") if IS_PAIR else ("Ion", XION_MIN, XION_MAX, MR, "i")
    return f"Species {sp}", XLIGHT_MIN, XLIGHT_MAX, 1.0, "e"

def gyroradius_axis(mass_ratio_species):
    """
    Forward and inverse maps between gamma - 1 and r_L / d_s for the secondary axis.
        r_L / d_s = A u,   A = larmor0 sqrt(m_s/m_e) sqrt(n_s) / (|B_guide| skindepth0),   u = sqrt((gamma-1)(gamma+1)),   d_s = skindepth0 sqrt(m_s/(m_e n_s))
    The cancellation-free forms u = sqrt(g (g + 2)) and gamma - 1 = u^2 / (sqrt(1 + u^2) + 1) keep ions (gamma - 1 ~ 1e-5) accurate.
    """
    scale = LARMOR0 * np.sqrt(mass_ratio_species) * np.sqrt(SPECIES_DENSITY) / (abs(B_GUIDE) * SKINDEPTH0)

    def to_radius(gamma_minus_one):
        g = np.clip(np.asarray(gamma_minus_one, dtype=float), 0.0, None)
        return scale * np.sqrt(g * (g + 2.0))

    def to_gamma_minus_one(radius):
        u = np.clip(np.asarray(radius, dtype=float), 0.0, None) / scale
        return u * u / (np.sqrt(1.0 + u * u) + 1.0)

    return to_radius, to_gamma_minus_one, scale

def dN_dlng(bins, counts):
    """
    Bin centres, dN/dln(gamma-1), and the mask of plottable bins for one spectrum.
    Factored out so a curve and the reference it is normalised by are computed identically.
    """
    x = 0.5 * (bins[1:] + bins[:-1]) if bins.size == counts.size + 1 else bins
    with np.errstate(divide="ignore", invalid="ignore"):
        y = counts / np.gradient(np.log(x))      #! counts per bin -> dN/dln(gamma-1)
    good = (x > 0) & (counts > 0) & np.isfinite(y)
    return x, y, good

def step_from_name(fname):
    """Output step: the last group of digits before '.bp' in the file name; None if there is none."""
    found = re.findall(r"(\d+)\.bp$", os.path.basename(fname.rstrip("/")))
    return int(found[-1]) if found else None

def block_mean(array, block_cells):
    """
    Mean over blocks of block_cells cells along every axis (the last block along an axis may be shorter).
    Sums are accumulated in float64 axis by axis, so the full-resolution array is never copied to float64.
    """
    result = np.asarray(array)
    for axis in range(result.ndim):
        n_axis = result.shape[axis]
        starts = np.arange(0, n_axis, block_cells)
        sums   = np.add.reduceat(result, starts, axis=axis, dtype=np.float64)
        widths = np.diff(np.append(starts, n_axis)).astype(np.float64)
        shape  = [1] * result.ndim
        shape[axis] = widths.size
        result = sums / widths.reshape(shape)
    return result

def fluid_frame_energy(u1, u2, u3, V1, V2, V3):
    """
    gamma' - 1 of particles with four-velocity u in the frame moving with 3-velocity V (cancellation-free, float64):
        gamma' - 1 = G + g + G g - (1 + G) V.u,   g = u^2 / (sqrt(1 + u^2) + 1),   G = V^2 / ((1 + sqrt(1 - V^2)) sqrt(1 - V^2))
    Returns (gamma' - 1, gamma - 1, V.v, V^2) with v = u / gamma the particle 3-velocity (for the V check).
    """
    u_squared = u1 * u1 + u2 * u2 + u3 * u3
    V_squared = V1 * V1 + V2 * V2 + V3 * V3
    root_V    = np.sqrt(1.0 - V_squared)
    g = u_squared / (np.sqrt(1.0 + u_squared) + 1.0)                     #! gamma - 1
    G = V_squared / ((1.0 + root_V) * root_V)                            #! Gamma - 1
    V_dot_u = V1 * u1 + V2 * u2 + V3 * u3
    energy_fluid = G + g + G * g - (1.0 + G) * V_dot_u                   #! gamma' - 1
    return energy_fluid, g, V_dot_u / (1.0 + g), V_squared

if args.list_vars:
    listings = [("spectra", files[0])]
    if args.particles is not None:
        particle_files = sorted(glob.glob(os.path.join(args.particles, PARTICLE_GLOB)))
        if particle_files:
            listings.append(("particles", particle_files[0]))
    if args.fields is not None:
        field_files = sorted(glob.glob(os.path.join(args.fields, FIELD_GLOB)))
        if field_files:
            listings.append(("fields", field_files[0]))
    for kind, fname in listings:
        with Stream(fname, "r") as s:
            next(s.steps())
            names = available_vars(s)
        print(f"\nVariables in {os.path.basename(fname)} ({kind}):")
        for n in names:
            print("   ", n)
    print("\nEdit BIN_VARS / COUNT_VARS (spectra) or POSITION_VARS / FOURVELOCITY_VARS / WEIGHT_VARS / BULK_VELOCITY_VARS at the top if these do not match.\n")
    raise SystemExit(0)

#! ============================================================
#! Read every file:  spectra[sp] = list of (t c/L_x, bins, counts)
#! ============================================================
print(f"\nFound {len(files)} spectra files   (L_x = {LX:g}, larmor0 = {LARMOR0:g}, skindepth0 = {SKINDEPTH0:g}, B_guide = {B_GUIDE:g}, mass ratio = {MR:g} -> {'pair' if IS_PAIR else 'electron-ion'} plasma)", flush=True)

spectra    = {sp: [] for sp in SPECIES}
times      = []                                   #! t c / L_x, used for the colour scale
times_code = []                                   #! raw t in code units, used for the title

for fname in files:
    with Stream(fname, "r") as s:
        next(s.steps())
        names  = available_vars(s)
        t_code = read_time(s)                        #! NaN propagates if Time is missing
        t_lc   = t_code / LX

        bin_var = pick_var(names, BIN_VARS)
        if bin_var is None:
            print(f"  [skip] {os.path.basename(fname)}: no bin array found", flush=True)
            continue
        bins = np.asarray(s.read(bin_var)).ravel()

        for sp in SPECIES:
            cvar = pick_var(names, COUNT_VARS, sp)
            if cvar is not None:
                spectra[sp].append((t_lc, bins, np.asarray(s.read(cvar)).ravel()))
    times.append(t_lc)
    times_code.append(t_code)

for sp in SPECIES:
    print(f"    species {sp}: {len(spectra[sp])} spectra", flush=True)

#! ============================================================
#! Fluid-frame spectra:  fluid_spectra[sp] = list of (t c/L_x, bin edges, weighted counts)
#! ============================================================
FLUID_EDGES   = np.logspace(FLUID_LOG_EDGES[0], FLUID_LOG_EDGES[1], FLUID_LOG_EDGES[2] + 1)
fluid_spectra = {sp: [] for sp in FLUID_SPECIES}

def read_bulk_velocity(fname, sp, box_lengths):
    """
    Block-averaged V_s from one field dump: list of 3 arrays (axis order as stored: [y, x] in 2D, [z, y, x] in 3D),
    the block size in cells along each axis, the cell size along each axis, and the dump time. None if V_s is missing.
    """
    with Stream(fname, "r") as stream:
        next(stream.steps())
        names = available_vars(stream)
        t_field = read_time(stream)
        component_names = [pick_var(names, BULK_VELOCITY_VARS, sp, i) for i in (1, 2, 3)]
        if any(name is None for name in component_names):
            return None
        components = [np.asarray(stream.read(name)) for name in component_names]
    shape = components[0].shape
    if len(shape) not in (2, 3) or len(box_lengths) != len(shape):
        raise SystemExit(f"{os.path.basename(fname)}: V_{sp} has shape {shape}; give --Ly (2D) and --Lz (3D) to match it")
    lengths_stored = box_lengths[::-1]                                                  #! stored axis order: [..., y, x]
    cell_sizes  = [length / n for length, n in zip(lengths_stored, shape)]             #! the dump may be downsampled
    block_cells = [max(int(round(FLUID_BLOCK / size)), 1) for size in cell_sizes]
    if len(set(block_cells)) == 1:
        blocks = [block_mean(component, block_cells[0]) for component in components]
    else:
        raise SystemExit(f"non-cubic dump cells {cell_sizes}: block averaging along each axis is not implemented")
    return blocks, block_cells, cell_sizes, t_field

def fluid_frame_spectrum(particle_file, field_file, sp, box_lengths, origin):
    """
    Weighted histogram of gamma' - 1 for species sp in one particle dump, and the checks. None if a variable is missing.
    """
    bulk = read_bulk_velocity(field_file, sp, box_lengths)
    if bulk is None:
        print(f"  [skip] {os.path.basename(field_file)}: no V_{sp} (add \"V_{sp}\" to [output.fields] quantities)", flush=True)
        return None
    V_blocks, block_cells, cell_sizes, t_field = bulk
    n_dims       = len(cell_sizes)
    n_blocks     = V_blocks[0].shape                                                    #! stored axis order
    counts       = np.zeros(FLUID_EDGES.size - 1)
    sums         = {"weight": 0.0, "outside": 0.0, "lab": 0.0, "fluid": 0.0, "v_dot_V": 0.0, "V_squared": 0.0, "superluminal": 0.0}

    with Stream(particle_file, "r") as stream:
        next(stream.steps())
        names  = available_vars(stream)
        t_prtl = read_time(stream)
        position_names = [pick_var(names, POSITION_VARS, sp, i) for i in range(1, n_dims + 1)]
        velocity_names = [pick_var(names, FOURVELOCITY_VARS, sp, i) for i in (1, 2, 3)]
        weight_name    = pick_var(names, WEIGHT_VARS, sp)
        if any(name is None for name in position_names + velocity_names):
            print(f"  [skip] {os.path.basename(particle_file)}: species {sp} positions/four-velocities not found (see --list_vars)", flush=True)
            return None
        n_particles = int(np.prod(stream.inquire_variable(velocity_names[0]).shape()))

        for start in range(0, n_particles, PARTICLE_CHUNK):
            count = min(PARTICLE_CHUNK, n_particles - start)
            positions  = [np.asarray(stream.read(name, start=[start], count=[count]), dtype=np.float64) for name in position_names]
            velocities = [np.asarray(stream.read(name, start=[start], count=[count]), dtype=np.float64) for name in velocity_names]
            weights    = np.asarray(stream.read(weight_name, start=[start], count=[count]), dtype=np.float64) if weight_name else np.ones(count)

            #! block index of each particle along each stored axis (x -> last axis); periodic wrap, out-of-box particles counted
            block_index = [None] * n_dims
            outside = np.zeros(count, dtype=bool)
            for axis_physical in range(n_dims):                                         #! 0 = x, 1 = y, 2 = z
                axis_stored = n_dims - 1 - axis_physical
                relative = (positions[axis_physical] - origin[axis_physical]) / box_lengths[axis_physical]
                outside |= (relative < 0.0) | (relative >= 1.0)
                cell = np.floor((relative % 1.0) * box_lengths[axis_physical] / cell_sizes[axis_stored]).astype(np.int64)
                block_index[axis_stored] = np.minimum(cell // block_cells[axis_stored], n_blocks[axis_stored] - 1)
            V_particle = [V_block[tuple(block_index)] for V_block in V_blocks]

            #! skip particles where the block-averaged |V| >= 1 (cannot boost); report their fraction
            subluminal = (V_particle[0]**2 + V_particle[1]**2 + V_particle[2]**2) < 1.0
            energy_fluid, energy_lab, v_dot_V, V_squared = fluid_frame_energy(*(component[subluminal] for component in velocities), *(component[subluminal] for component in V_particle))
            w = weights[subluminal]

            counts += np.histogram(energy_fluid, bins=FLUID_EDGES, weights=w)[0]
            sums["weight"]       += float(np.sum(weights))
            sums["outside"]      += float(np.sum(weights[outside]))
            sums["superluminal"] += float(np.sum(weights[~subluminal]))
            sums["lab"]          += float(np.sum(w * energy_lab))
            sums["fluid"]        += float(np.sum(w * energy_fluid))
            sums["v_dot_V"]      += float(np.sum(w * v_dot_V))
            sums["V_squared"]    += float(np.sum(w * V_squared))

    if sums["weight"] <= 0.0:
        return None
    outside_fraction = sums["outside"] / sums["weight"]
    if outside_fraction > OUTSIDE_TOLERANCE:
        raise SystemExit(f"{os.path.basename(particle_file)}: {outside_fraction:.3g} of species {sp} lie outside [origin, origin + L): check --origin, --Lx/--Ly/--Lz (positions must be physical)")
    velocity_check = sums["v_dot_V"] / sums["V_squared"] if sums["V_squared"] > 0.0 else float("nan")
    thermal_share  = sums["fluid"] / sums["lab"] if sums["lab"] > 0.0 else float("nan")
    if np.isfinite(t_field) and np.isfinite(t_prtl) and abs(t_field - t_prtl) > 1e-6 * max(abs(t_prtl), 1.0):
        print(f"  [warn] {os.path.basename(particle_file)}: particle time {t_prtl:.6g} differs from field time {t_field:.6g}", flush=True)
    print(f"    species {sp}, t = {t_prtl:.6g}: {n_particles} particles, outside = {outside_fraction:.2e}, |V| >= 1: {sums['superluminal'] / sums['weight']:.2e}, "
          f"V check <w v.V>/<w V^2> = {velocity_check:.3f}, thermal <gamma'-1>/<gamma-1> = {thermal_share:.3f}", flush=True)
    if not (VELOCITY_CHECK_RANGE[0] <= velocity_check <= VELOCITY_CHECK_RANGE[1]):
        print(f"  [warn] species {sp}: V check {velocity_check:.3g} outside {VELOCITY_CHECK_RANGE}: the dumped V_{sp} does not match the particles' mean velocity (scaling or naming)", flush=True)
    return t_prtl, counts

if FLUID_ENABLED:
    particle_files = sorted(glob.glob(os.path.join(args.particles, PARTICLE_GLOB)))
    field_files    = sorted(glob.glob(os.path.join(args.fields, FIELD_GLOB)))
    field_by_step  = {step_from_name(fname): fname for fname in field_files if step_from_name(fname) is not None}
    box_lengths    = [LX, float(args.Ly)] + ([float(args.Lz)] if args.Lz is not None else [])
    origin         = [float(value) for value in args.origin.split(",")] if args.origin else [0.0] * len(box_lengths)
    if len(origin) != len(box_lengths):
        parser.error(f"--origin needs {len(box_lengths)} values (one per box length)")
    print(f"\nFluid-frame spectra: {len(particle_files)} particle dumps, {len(field_by_step)} field dumps, species {FLUID_SPECIES}, V_s averaged over {FLUID_BLOCK:g}-long blocks", flush=True)
    unmatched = 0
    for particle_file in particle_files:
        field_file = field_by_step.get(step_from_name(particle_file))
        if field_file is None:
            unmatched += 1
            continue
        for sp in FLUID_SPECIES:
            result = fluid_frame_spectrum(particle_file, field_file, sp, box_lengths, origin)
            if result is not None:
                t_prtl, counts = result
                fluid_spectra[sp].append((t_prtl / LX, FLUID_EDGES, counts))
    if unmatched:
        print(f"  [note] {unmatched} particle dumps without a field dump of the same step were skipped", flush=True)
    for sp in FLUID_SPECIES:
        fluid_spectra[sp].sort(key=lambda entry: entry[0])
        print(f"    species {sp}: {len(fluid_spectra[sp])} fluid-frame spectra", flush=True)

#! ============================================================
#! Plot: one column per species; row 1 lab frame (spectra.*.bp), row 2 fluid frame (particles); shared colourbar in t c / L_x
#! ============================================================
all_times = list(times) + [entry[0] for sp in FLUID_SPECIES for entry in fluid_spectra[sp]]
finite = [t for t in all_times if np.isfinite(t)]
norm   = Normalize(vmin=min(finite) if finite else 0.0, vmax=max(finite) if finite else 1.0)
cmap   = cm.jet

to_plot   = [sp for sp in SPECIES if len(spectra[sp]) > 0]
fluid_row = [sp for sp in FLUID_SPECIES if len(fluid_spectra[sp]) > 0]
columns   = sorted(set(to_plot) | set(fluid_row))
if len(columns) == 0:
    raise SystemExit("No spectra read -- run with --list_vars and fix the variable names.")
n_rows = 2 if fluid_row else 1

fig, axs = plt.subplots(n_rows, len(columns), figsize=(6 * len(columns), 5 * n_rows), squeeze=False, constrained_layout=True)

def draw_spectra(ax, entries, sp, frame_label):
    """Overlay the spectra of one species, normalised to the peak of the earliest one, with the gyroradius top axis."""
    label, xlo, xhi, mass, skin_symbol = species_info(sp)

    #! Normalisation reference: peak of the EARLIEST spectrum for this species
    t0, bins0, counts0 = entries[0]
    _, y0, good0       = dN_dlng(bins0, counts0)
    ref_peak           = y0[good0].max() if np.any(good0) else 0.0
    if not np.isfinite(ref_peak) or ref_peak <= 0.0:
        print(f"  [warn] species {sp} ({frame_label}): initial peak is {ref_peak!r}; plotting unnormalised", flush=True)
        ref_peak = 1.0
    print(f"    species {sp} ({frame_label}): normalising by initial peak = {ref_peak:.6g}   (t c/L_x = {t0:.4g})", flush=True)

    for (t_lc, bins, counts) in entries:
        x, y, good = dN_dlng(bins, counts)
        y = y / ref_peak                         #! <- normalised to the initial peak
        ax.plot(x[good], y[good], color=cmap(norm(t_lc)) if np.isfinite(t_lc) else "gray", lw=1.2, alpha=0.85)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\gamma - 1$" if frame_label == "lab frame" else r"$\gamma' - 1$  (local fluid frame)", fontsize=14)
    ax.set_ylabel(r"$dN/d\ln(\gamma-1)$" if frame_label == "lab frame" else r"$dN/d\ln(\gamma'-1)$", fontsize=12)
    ax.set_title(f"{label} spectrum ({frame_label})", fontsize=14)
    ax.set_xlim(left=xlo, right=xhi)
    ax.set_ylim(bottom=Y_MIN, top=Y_MAX)

    #! top axis: r_L / d_s at B = B_guide, d_s = sqrt(m_s/(m_e n_s)) skindepth0 (d_e for electrons and positrons, d_i for ions)
    to_radius, to_gamma_minus_one, axis_scale = gyroradius_axis(mass)
    print(f"    species {sp} ({frame_label}): top axis r_L/d_{skin_symbol} = {axis_scale:.6g} u   (m/m_e = {mass:g}, n_s = {SPECIES_DENSITY:g} n0, d_{skin_symbol} = {SKINDEPTH0 * np.sqrt(mass / SPECIES_DENSITY):.6g} code units)", flush=True)
    secax = ax.secondary_xaxis("top", functions=(to_radius, to_gamma_minus_one))
    secax.set_xlabel(rf"$r_L/d_{skin_symbol}$  (at $B_{{\rm guide}}$)", fontsize=14)

for column, sp in enumerate(columns):
    if sp in to_plot:
        draw_spectra(axs[0, column], spectra[sp], sp, "lab frame")
    else:
        axs[0, column].axis("off")
    if n_rows == 2:
        if sp in fluid_row:
            draw_spectra(axs[1, column], fluid_spectra[sp], sp, "fluid frame")
        else:
            axs[1, column].axis("off")

sm = cm.ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])
fig.colorbar(sm, ax=list(axs.flat), fraction=0.046, pad=0.02).set_label(r"$t\,c/L_x$", fontsize=14)

outfile = os.path.join(OUTDIR, "spectra.png")
fig.savefig(outfile, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\nSaved {outfile}\n", flush=True)