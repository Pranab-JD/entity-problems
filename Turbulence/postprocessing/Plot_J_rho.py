"""
Created on Tue Nov 03 2026

@author: Pranab JD, Claude AI

Decaying kinetic turbulence -- current, density and dissipation.

Usage:

    input="/scratch/project_465002528/pjd/turbulence/fields/"
    output="/scratch/project_465002528/pjd/turbulence/plots/"

    srun python3 ../postprocessing/Plot_J_rho.py "$input" "$output" --Lx 256.0 --Ly 256.0 --larmor0 10.0 --mass-ratio 1

    Required:
        --Lx          box length along x in code units; the maps are drawn in d_i (mass ratio > 1) or d_e (pair)
        --Ly          box length along y in code units
        --Lz          box length along z in code units; REQUIRED for a 3D run,
                      rejected for a 2D run
        --larmor0     rho0 = m0 c^2 / (e B0) in code units, for Omega_ce t = t B_guide / rho0
        --mass-ratio  m_2/m_1: 1 = pair plasma, > 1 = electron-ion plasma (adds Omega_ci t and omega_pi t to the title,
                      and draws the maps in d_i = sqrt(m_i/m_e) d_e)

    Optional:
        --dens-var    density variable name in the .bp file (default: fN). Use fN_1 /
                      fN_2 if Entity was configured to write per-species moments
        --skindepth0  d0 = d_e in code units, for omega_pe t = t / d0 and the map axes (default: 1)
        --b-guide     guide field [B0] for Omega_ce (default: 1)
        --params      Simulation_params.txt to read the eddy time from (its "Eddy time" line, else its
                      u_perturbed_rms line); default: the fields directory's parent, then the fields directory itself
        --u-rms       turbulent u_rms [c], overriding Simulation_params.txt; t_eddy = 1 / (k_min u_rms), k_min = 2 pi / L_x
        --t-eddy      outer-scale eddy turnover time [code time]; overrides --u-rms and Simulation_params.txt
        --pct         percentile used for the colour limits (default: 99.5)
        --per-frame   rescale colours independently for every snapshot 
                      (default: fixed scale shared by all frames, which is what a DECAYING 
                      run needs so that a decaying amplitude actually looks like one)
        --linear      linear colour scale for |J| and n/<n> (default: log scale)

J.E panel
---------
    J.E is the local rate of field-to-particle energy transfer: positive where the
    field does work on the plasma, negative where the plasma does work on the field.
    In the LAB frame it mixes true dissipation with reversible work from bulk motion,
    so treat it as a current-sheet locator, not a dissipation measurement.

2D/3D compatibility
-------------------
    Entity writes field arrays with the SLOWEST axis first:
        2D run : (Ny, Nx)
        3D run : (Nz, Ny, Nx)        [axis0 = z, axis1 = y, axis2 = x]
    The dimensionality is taken from the presence of the X3 coordinate array, not from
    the shape of a field, and a 3D dump is cut at the mid-plane in z (axis 0).
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
from mpi4py import MPI
from adios2 import Stream
import argparse, os, glob
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

#! ============================================================
#! Settings
#! ============================================================
TIME_KEY = "Time"
N_TICKS  = 5          #! exactly this many equidistant ticks on BOTH axes of EVERY panel
N_SAMPLE = 8          #! snapshots sampled when building the shared colour scale
BLOCK_DE = 1.0        #! maps are block-averaged over BLOCK_DE x BLOCK_DE [d_e] before plotting (no aliasing)
PARAMS_FILE = "Simulation_params.txt"   #! setup printout; the eddy time is read from its "Eddy time" line

#! ============================================================
#! MPI setup
#! ============================================================
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

#! ============================================================
#! Args
#! ============================================================
parser = argparse.ArgumentParser()
parser.add_argument("base",         type=str,   help="Directory with fields.NNNNNNNNN.bp files")
parser.add_argument("outdir",       type=str,   help="Output directory for PNG plots")
parser.add_argument("--Lx",         type=float, required=True, help="Box length along x in code units")
parser.add_argument("--Ly",         type=float, required=True, help="Box length along y in code units")
parser.add_argument("--Lz",         type=float, default=None,  help="Box length along z in code units (required for 3D runs)")
parser.add_argument("--dens-var",   type=str,   default="fN",  dest="dens_var", help="Density variable name (fN, fN_1, fN_2, ...)")
parser.add_argument("--larmor0",    type=float, required=True, help="rho0 = m0 c^2 / (e B0) in code units, for Omega_ce = B_guide / rho0")
parser.add_argument("--mass-ratio", type=float, required=True, dest="mass_ratio", help="m_2/m_1: 1 = pair plasma, > 1 = electron-ion plasma")
parser.add_argument("--skindepth0", type=float, default=1.0,   help="d0 = d_e in code units, for omega_pe t = t / d0 and the map axes (default: 1)")
parser.add_argument("--b-guide",    type=float, default=1.0,   dest="b_guide", help="Guide field [B0] for Omega_ce (default: 1)")
parser.add_argument("--u-rms",      type=float, default=None,  dest="u_rms", help="Turbulent u_rms [c]; overrides Simulation_params.txt; t_eddy = 1 / (k_min u_rms), k_min = 2 pi / L_x")
parser.add_argument("--params",     type=str,   default=None,  help="Simulation_params.txt to read the eddy time from (default: fields dir parent, then fields dir)")
parser.add_argument("--t-eddy",     type=float, default=None,  dest="t_eddy", help="Outer eddy turnover time [code time]; overrides --u-rms and Simulation_params.txt")
parser.add_argument("--pct",        type=float, default=99.5,  help="Percentile for colour limits")
parser.add_argument("--per-frame",  action="store_true", dest="per_frame", help="Rescale colours per snapshot instead of using one fixed scale")
parser.add_argument("--linear",     action="store_true", help="Linear colour scale for the magnitude panels (default: log)")

args       = parser.parse_args()
base       = args.base
outdir     = args.outdir
Lx         = args.Lx
Ly         = args.Ly
Lz         = args.Lz
dens_var   = args.dens_var
t_eddy     = args.t_eddy
larmor0    = args.larmor0
mass_ratio = args.mass_ratio
skindepth0 = args.skindepth0
b_guide    = args.b_guide
u_rms      = args.u_rms
pct        = args.pct
per_frame  = args.per_frame
linear     = args.linear

if Lx <= 0.0:
    parser.error("--Lx must be positive")
if Ly <= 0.0:
    parser.error("--Ly must be positive")
if Lz is not None and Lz <= 0.0:
    parser.error("--Lz must be positive")
if not (50.0 < pct <= 100.0):
    parser.error("--pct must be in (50, 100]")
if t_eddy is not None and t_eddy <= 0.0:
    parser.error("--t-eddy must be positive")
if larmor0 <= 0.0:
    parser.error("--larmor0 must be positive")
if mass_ratio < 1.0:
    parser.error("--mass-ratio must be >= 1 (species 1 = electrons is the lighter species)")
if skindepth0 <= 0.0:
    parser.error("--skindepth0 must be positive")
if u_rms is not None and u_rms <= 0.0:
    parser.error("--u-rms must be positive")

#! length unit of the maps (cold skin depths at the total density n0, as in the pgen):
#!     electron-ion (mass ratio > 1):  d_i = sqrt(m_i/m_e) d0;   pair:  d_e = d0
is_electron_ion = mass_ratio > 1.0
length_unit     = skindepth0 * np.sqrt(mass_ratio) if is_electron_ion else skindepth0
length_symbol   = "d_i" if is_electron_ion else "d_e"
skin_depth_note = rf"$d_i = \sqrt{{m_i/m_e}}\,d_e = {np.sqrt(mass_ratio):.4g}\,d_e$" if is_electron_ion else None   #! one note per figure

#! ============================================================
#! Time title (cold frequencies of the plasma as a whole, total density n0, as in the pgen):
#!     Omega_ce t = t |B_g| / rho0,   omega_pe t = t / d0,   Omega_ci = Omega_ce / mu,   omega_pi = omega_pe / sqrt(mu)
#!     line 1: Omega_ce t, omega_pe t (+ Omega_ci t, omega_pi t for mu > 1);   line 2: t / tau_eddy
#! ============================================================
EDDY_LABELS  = ("Eddy time 1/(k_min u_perturbed_rms)",)
U_RMS_LABELS = ("u_perturbed_rms [c] loaded", "u_perturbed_rms [c]")      #! older and current printouts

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

def find_eddy_time(params_paths, box_length_x):
    #* (eddy_time, source): the pgen's own "Eddy time" line, else L_x / (2 pi u_rms) from its u_perturbed_rms line; (None, reason) if neither
    for path in params_paths:
        value = read_setup_value(path, EDDY_LABELS)
        if value is not None and value > 0:
            return value, path
        value = read_setup_value(path, U_RMS_LABELS)
        if value is not None and value > 0:
            return box_length_x / (2.0 * np.pi * value), f"{path}: L_x / (2 pi u_rms), assumes kmin = 1 and L_x the shortest side"
    return None, "not found in " + ", ".join(params_paths)

#! outer eddy time tau_eddy = 1 / (k_min u_rms): --t-eddy, else --u-rms (k_min = 2 pi / L_x), else Simulation_params.txt
#! (its "Eddy time" line, then its u_perturbed_rms line) in the fields directory's parent, then the fields directory
eddy_source = "--t-eddy"
if t_eddy is None and u_rms is not None:
    t_eddy, eddy_source = Lx / (2.0 * np.pi * u_rms), "--u-rms"
if t_eddy is None:
    if rank == 0:
        candidates = [args.params] if args.params else [os.path.join(os.path.dirname(os.path.normpath(base)), PARAMS_FILE), os.path.join(base, PARAMS_FILE)]
        t_eddy, eddy_source = find_eddy_time(candidates, box_length_x=Lx)
    t_eddy, eddy_source = comm.bcast((t_eddy, eddy_source), root=0)

def time_label_text(t_code):
    #! line 1: Omega_ce t, omega_pe t (+ Omega_ci t, omega_pi t for an electron-ion plasma); line 2: t / tau_eddy
    omega_pe_t = t_code / skindepth0                                                      #! omega_pe t = t / d0
    terms      = []
    if b_guide != 0.0:
        omega_ce_t = t_code * abs(b_guide) / larmor0                                      #! Omega_ce t = t |B_g| / rho0
        terms.append(rf"$\Omega_{{c,e}} t$ = {omega_ce_t:.4g}")
    terms.append(rf"$\omega_{{p,e}} t$ = {omega_pe_t:.5g}")
    if mass_ratio > 1.0:
        if b_guide != 0.0:
            terms.append(rf"$\Omega_{{c,i}} t$ = {omega_ce_t / mass_ratio:.4g}")          #! Omega_ci = Omega_ce / mu
        terms.append(rf"$\omega_{{p,i}} t$ = {omega_pe_t / np.sqrt(mass_ratio):.5g}")   #! omega_pi = omega_pe / sqrt(mu)
    label = ",      ".join(terms)
    if t_eddy is not None:
        label += "\n" + rf"$t/\tau_{{\rm eddy}}$ = {t_code / t_eddy:.2f}  ($\tau_{{\rm eddy}}$ = {t_eddy:.4g});    " + skin_depth_note
    return label

if rank == 0:
    os.makedirs(outdir, exist_ok=True)
comm.Barrier()

#! ============================================================
#! Panel definition
#!   label -> (kind, cmap, group)
#!   kind  = "div" : diverging, symmetric limits about 0 (signed quantities)
#!   kind  = "seq" : sequential, limits [0, vmax]        (magnitudes with --linear)
#!   kind  = "log" : logarithmic, limits [p(100 - pct), p(pct)] of the positive values (magnitudes, default)
#!   group : panels sharing a group share one colour scale
#! ============================================================
JX_LABEL   = r"$J_x$"
JY_LABEL   = r"$J_y$"
JZ_LABEL   = r"$J_z$"
JMAG_LABEL = r"$|J|$"
DENS_LABEL = r"$n / \langle n \rangle$"
JE_LABEL   = r"$\mathbf{J}\cdot\mathbf{E}$"

MAG_KIND = "seq" if linear else "log"          #! colour scale of the magnitude panels

PANELS = [
    (JX_LABEL,   "div", "seismic", "J_inplane"),
    (JY_LABEL,   "div", "seismic", "J_inplane"),
    (JZ_LABEL,   "div", "seismic", "J_z"),
    (JMAG_LABEL, MAG_KIND, "inferno", "J_mag"),
    (DENS_LABEL, MAG_KIND, "inferno", "density"),
    (JE_LABEL,   "div", "seismic", "JdotE"),
]

PANEL_UNITS = {
    JX_LABEL:   r"[$n_0 e c$]",
    JY_LABEL:   r"[$n_0 e c$]",
    JZ_LABEL:   r"[$n_0 e c$]",
    JMAG_LABEL: r"[$n_0 e c$]",
    DENS_LABEL: "",
    JE_LABEL:   r"[$n_0 e c B_0$]",
}

GROUP_KIND = {}
for _label, _kind, _cmap, _group in PANELS:
    GROUP_KIND[_group] = _kind

#! ============================================================
#! Helpers
#! ============================================================
files = sorted(glob.glob(f"{base}/fields.*.bp"))

if len(files) == 0:
    if rank == 0:
        print(f"ERROR: no fields.*.bp in {base}", flush=True)
    raise SystemExit(1)

def step_from_fname(fname):
    base_name = os.path.basename(fname)
    stem      = base_name.rsplit(".", 1)[0]
    try:
        return int(stem.split(".")[-1])
    except ValueError:
        return -1

def read_time(stream):
    try:
        val = stream.read(TIME_KEY)
        if val is not None:
            return float(val)
    except Exception:
        pass
    try:
        return float(stream.read_attribute(TIME_KEY))
    except Exception:
        pass
    return float("nan")

def grid_sizes(stream):
    """
    (Nx, Ny, Nz) from the coordinate arrays; Nz is None for a 2D dump. The coordinate
    arrays are 1D and tiny, so reading them whole costs nothing and settles the
    dimensionality without touching a field variable.
    """
    Nx = np.asarray(stream.read("X1")).size
    Ny = np.asarray(stream.read("X2")).size
    try:
        Nz = np.asarray(stream.read("X3")).size
    except Exception:
        Nz = None
    return Nx, Ny, (Nz if (Nz is not None and Nz > 1) else None)

def probe_dimensionality(fname):
    with Stream(fname, "r") as s:
        next(s.steps())
        _, _, Nz = grid_sizes(s)
    return (Nz is not None), (int(Nz) if Nz is not None else 0)

is_3d, Nz_global = (None, None)
if rank == 0:
    is_3d, Nz_global = probe_dimensionality(files[0])
is_3d, Nz_global = comm.bcast((is_3d, Nz_global), root=0)

if is_3d and Lz is None:
    if rank == 0:
        print("ERROR: this is a 3D run (X3 present); --Lz is required", flush=True)
    raise SystemExit(1)
if (not is_3d) and Lz is not None:
    if rank == 0:
        print("ERROR: this is a 2D run; --Lz is not applicable", flush=True)
    raise SystemExit(1)

if rank == 0:
    print(f"Found {len(files)} files", flush=True)
    print(f"    Dimensionality      = {'3D' if is_3d else '2D'}", flush=True)
    print(f"    Box length L_x       = {Lx:g} code units = {Lx / length_unit:.4g} {length_symbol}", flush=True)
    print(f"    Box length L_y       = {Ly:g} code units = {Ly / length_unit:.4g} {length_symbol}", flush=True)
    if is_3d:
        print(f"    Box length L_z       = {Lz:g} code units = {Lz / length_unit:.4g} {length_symbol}", flush=True)
        print(f"    Cut plane           = z = {0.5 * Lz:g} (k = {Nz_global // 2} of {Nz_global})", flush=True)
    print(f"    Density variable    = {dens_var}", flush=True)
    print(f"    rho0, d0, B_guide    = {larmor0:g}, {skindepth0:g}, {b_guide:g}", flush=True)
    print(f"    Mass ratio          = {mass_ratio:g}  ({'pair' if mass_ratio == 1.0 else 'electron-ion'} plasma; maps in {length_symbol} = {length_unit:g} code units)", flush=True)
    if t_eddy is not None:
        print(f"    Eddy turnover       = {t_eddy:.6g}  ({eddy_source})", flush=True)
    else:
        print(f"    Eddy turnover       = none  ({eddy_source}; pass --t-eddy or --u-rms)", flush=True)
    print(f"    Colour scale        = {'per frame' if per_frame else 'fixed across all frames'}", flush=True)
    print(f"    Magnitude panels    = {'linear' if linear else 'log'} colour scale", flush=True)
    print(" ", flush=True)

files_local = files[rank::size]

def read_plane(stream, name, Nx, Ny, Nz, k, missing):
    """
    One x-y plane as (Ny, Nx): rows = y, columns = x, which is what imshow expects
    with origin='lower' and extent=[0, Lx, 0, Ly].
      2D: the whole (Ny, Nx) array.
      3D: ONLY the k-th plane, as a hyperslab -- start/count, not a numpy slice.

    Returns None, and records the name in 'missing', if the variable is absent or does
    not have the expected plane size. A missing variable is not an error.
    """
    try:
        if Nz is None:
            a = np.asarray(stream.read(name))
        else:
            a = np.asarray(stream.read(name, start=[int(k), 0, 0], count=[1, int(Ny), int(Nx)]))
    except Exception:
        missing.add(name)
        return None

    if a is None or a.size != int(Nx) * int(Ny):
        missing.add(name)
        return None

    return a.reshape(int(Ny), int(Nx))

def block_size(Nx, Ny):
    #! divisor of gcd(Nx, Ny) closest to BLOCK_DE in cells, so the blocks tile the plane exactly
    target   = BLOCK_DE * skindepth0 * Nx / Lx               #! BLOCK_DE d_e in cells, d_e = skindepth0
    common   = int(np.gcd(int(Nx), int(Ny)))
    divisors = [d for d in range(1, common + 1) if common % d == 0]
    return min(divisors, key=lambda d: abs(d - target))

def block_average(data, block):
    #! mean over block x block cells, ignoring blanked (NaN) cells
    if data is None or block <= 1:
        return data
    rows, columns = data.shape
    blocks = data.reshape(rows // block, block, columns // block, block)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nansum(blocks, axis=(1, 3)) / np.sum(np.isfinite(blocks), axis=(1, 3))

def load_panels(fname):
    """
    Everything one figure needs, from one open of the file. Used BOTH by the colour-
    scale scan and by the plotting loop, so the two can never disagree.

    Returns (panels, t_code, x, y, missing); a panel value of None means "not in the
    dump, leave it blank".
    """
    missing = set()

    with Stream(fname, "r") as s:
        next(s.steps())

        x      = np.asarray(s.read("X1"))
        y      = np.asarray(s.read("X2"))
        t_code = read_time(s)

        Nx, Ny, Nz = grid_sizes(s)
        k_mid = (Nz // 2) if Nz is not None else 0      #! mid-plane in z, 3D only

        Jx = read_plane(s, "fJ1", Nx, Ny, Nz, k_mid, missing)
        Jy = read_plane(s, "fJ2", Nx, Ny, Nz, k_mid, missing)
        Jz = read_plane(s, "fJ3", Nx, Ny, Nz, k_mid, missing)

        Ex = read_plane(s, "fE1", Nx, Ny, Nz, k_mid, missing)
        Ey = read_plane(s, "fE2", Nx, Ny, Nz, k_mid, missing)
        Ez = read_plane(s, "fE3", Nx, Ny, Nz, k_mid, missing)

        n  = read_plane(s, dens_var, Nx, Ny, Nz, k_mid, missing)

    have_J = (Jx is not None) and (Jy is not None) and (Jz is not None)
    have_E = (Ex is not None) and (Ey is not None) and (Ez is not None)

    J_mag = np.sqrt(Jx**2 + Jy**2 + Jz**2) if have_J else None
    JdotE = (Jx * Ex + Jy * Ey + Jz * Ez) if (have_J and have_E) else None

    #! Density normalised by the PLANE mean, not by the nominal n = 1 of the pgen: the
    #! two differ by the PIC shot noise and, in 3D, by whatever the mid-plane happens
    #! to hold. The panel then reads directly as a compression factor.
    n_norm = None
    if n is not None:
        n_mean = float(np.mean(n))
        n_norm = n / n_mean if n_mean > 0.0 else n

    block = block_size(Nx, Ny)
    panels = {
        JX_LABEL:   block_average(Jx, block),
        JY_LABEL:   block_average(Jy, block),
        JZ_LABEL:   block_average(Jz, block),
        JMAG_LABEL: block_average(J_mag, block),
        DENS_LABEL: block_average(n_norm, block),
        JE_LABEL:   block_average(JdotE, block),
    }
    return panels, t_code, x, y, missing

def panel_extremum(data, kind):
    #! div: p_pct of |data|;   seq: p_pct of data;   log: (p_(100 - pct), p_pct) of the POSITIVE values
    if data is None:
        return None
    if kind == "log":
        positive = data[np.isfinite(data) & (data > 0.0)]
        if positive.size == 0:
            return None
        return (float(np.percentile(positive, 100.0 - pct)), float(np.percentile(positive, pct)))
    v = np.percentile(np.abs(data), pct) if kind == "div" else np.percentile(data, pct)
    return float(v)

def limits_from_extrema(acc):
    limits = {}
    for group, kind in GROUP_KIND.items():
        v = acc[group]
        if kind == "log":
            #* (low, high) with 0 < low < high; fall back to three decades below high
            low, high = v if v is not None else (np.nan, np.nan)
            if not (np.isfinite(high) and high > 0.0):
                high = 1.0
            if not (np.isfinite(low) and 0.0 < low < high):
                low = 1.0e-3 * high
            limits[group] = (low, high)
            continue
        if v is None or not np.isfinite(v) or v <= 0.0:
            v = 1.0
        limits[group] = (-v, v) if kind == "div" else (0.0, v)
    return limits

def accumulate(acc, panels):
    for label, kind, _, group in PANELS:
        v = panel_extremum(panels[label], kind)
        if v is None:
            continue
        if kind == "log":
            acc[group] = v if acc[group] is None else (min(acc[group][0], v[0]), max(acc[group][1], v[1]))   #! widest range over frames
        else:
            acc[group] = v if acc[group] is None else max(acc[group], v)
    return acc

def scan_limits(all_files):
    """
    One colour scale for the whole movie, built on rank 0 from N_SAMPLE snapshots
    spread evenly over the run, then broadcast.

    Sampling rather than using the first file matters: J and E both start near zero in
    this pgen (E = 0 exactly), so t = 0 limits would saturate every later frame.
    """
    payload = None
    if rank == 0:
        idx = np.unique(np.linspace(0, len(all_files) - 1, min(N_SAMPLE, len(all_files))).astype(int))
        acc = {group: None for group in GROUP_KIND}
        missing = set()
        for i in idx:
            panels, _, _, _, miss = load_panels(all_files[i])
            missing |= miss
            accumulate(acc, panels)

        limits = limits_from_extrema(acc)

        if missing:
            print(f"  [warn] not in the dump, panels left blank: {', '.join(sorted(missing))}", flush=True)
        print(f"Fixed colour limits from {len(idx)} sampled snapshots (p{pct}):", flush=True)
        for group in GROUP_KIND:
            tag = "" if acc[group] is not None else "   (no data)"
            print(f"    {group:12s} [{limits[group][0]:+.4g}, {limits[group][1]:+.4g}]{tag}", flush=True)
        print(" ", flush=True)

        payload = limits

    return comm.bcast(payload, root=0)

def frame_limits(panels):
    acc = {group: None for group in GROUP_KIND}
    accumulate(acc, panels)
    return limits_from_extrema(acc)

def set_equidistant_ticks(ax, xlo, xhi, ylo, yhi, n=N_TICKS):
    xt = np.linspace(xlo, xhi, n)
    yt = np.linspace(ylo, yhi, n)
    ax.set_xticks(xt)
    ax.set_yticks(yt)
    ax.set_xticklabels([f"{v:g}" for v in xt])
    ax.set_yticklabels([f"{v:g}" for v in yt])
    ax.minorticks_off()                     #! "no more, no less" -> no minor ticks either

#! ============================================================
#! Shared colour scale (unless --per-frame)
#! ============================================================
fixed_limits = None if per_frame else scan_limits(files)
comm.Barrier()

#! ============================================================
#! Loop over assigned files
#! ============================================================
x_lo, x_hi = 0.0, Lx / length_unit                      #! map extent in d_i (electron-ion) or d_e (pair)
y_lo, y_hi = 0.0, Ly / length_unit

for fname in files_local:

    step_idx = step_from_fname(fname)

    panels, t_code, x, y, missing = load_panels(fname)

    #! sanity check: the file should agree with --Lx/--Ly to within about one cell
    if rank == 0 and fname == files_local[0]:
        dx_est = (x.max() - x.min()) / max(x.size - 1, 1)
        dy_est = (y.max() - y.min()) / max(y.size - 1, 1)
        if abs(x.max() - x.min() + dx_est - Lx) > 2.0 * dx_est or \
           abs(y.max() - y.min() + dy_est - Ly) > 2.0 * dy_est:
            print(f"  [warn] file extent is x:[{x.min():g},{x.max():g}] y:[{y.min():g},{y.max():g}] "
                  f"but --Lx={Lx:g} --Ly={Ly:g}", flush=True)

    limits = fixed_limits if fixed_limits is not None else frame_limits(panels)

    #! ========================================================
    #! Time labels: the snapshot's own code time, in plasma and cyclotron periods and eddy times
    #! ========================================================
    if not np.isnan(t_code):
        time_label = time_label_text(t_code)
        if is_3d:
            time_label += f"   |   $z = {0.5 * Lz / length_unit:.4g}\\,{length_symbol}$"
    else:
        time_label = f"step {step_idx:09d}   (time not found -- check TIME_KEY)"

    #! ========================================================
    #! Plot
    #! ========================================================
    fig, axs = plt.subplots(2, 3, figsize=(12, 6))

    for ax, (label, kind, cmap, group) in zip(axs.flat, PANELS):

        data = panels[label]

        ax.set_title(label)
        ax.tick_params(axis="both", which="major", labelsize=10, length=6)
        ax.set_xlabel(rf"$x\ [{length_symbol}]$")
        ax.set_ylabel(rf"$y\ [{length_symbol}]$")
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.set_aspect("equal")

        #! exactly 5 equidistant ticks + labels on each axis of this panel
        set_equidistant_ticks(ax, x_lo, x_hi, y_lo, y_hi)

        if data is None:
            ax.text(0.5, 0.5, "not in dump", transform=ax.transAxes,
                    ha="center", va="center", fontsize=11, color="0.5")
            continue

        vmin, vmax = limits[group]

        if kind == "log":
            #! log colour scale; any value <= 0 (a null of the block-averaged magnitude) is drawn in the lowest colour
            cmap_obj = plt.get_cmap(cmap).copy()
            cmap_obj.set_bad(cmap_obj(0.0))
            im = ax.imshow(np.ma.masked_less_equal(data, 0.0), origin="lower", aspect="equal",
                           extent=[x_lo, x_hi, y_lo, y_hi], cmap=cmap_obj, norm=LogNorm(vmin=vmin, vmax=vmax))
        else:
            im = ax.imshow(data, origin="lower", aspect="equal",
                           extent=[x_lo, x_hi, y_lo, y_hi], cmap=cmap, vmin=vmin, vmax=vmax)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        if PANEL_UNITS[label]:
            cbar.set_label(PANEL_UNITS[label])

    fig.suptitle(time_label, fontsize=14, y=1.00)
    fig.tight_layout()

    outfile = f"{outdir}/moments_2D_{step_idx:09d}.png"
    fig.savefig(outfile, dpi=150)
    plt.close(fig)

    print(f"Saved {outfile}", flush=True)

comm.Barrier()

if rank == 0:
    print("\nDone.", flush=True)
    print("\n--------------------------\n\n", flush=True)