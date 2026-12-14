"""
Created on Sun Nov 29 2026

@author: Pranab JD, Claude AI

Shared helpers for the decaying-turbulence post-processing scripts (Entity SRPIC, Cartesian, 2D and 3D):
Plot_B_E.py, Plot_J_conversion.py and Plot_heating_anisotropy.py. Keep this file in the same directory as those scripts.

Contents
--------
    Command line     add_common_arguments, check_common_arguments
    Run setup        RunSetup: box, units, sigma0, AMP, eddy time, current filter, field files, dimensionality, titles
    Reading          read_time, grid_sizes, read_plane, read_current, list_variables, step_from_fname, read_stats_csv
    Numerics         block_size, block_average, centred_derivative, current_from_curl_B
    Species          read_species_density, read_species_velocity, species_state (V_s from J if not dumped), charge_density_from_gauss
    Colour scales    parse_colour_limits, panel_extremum, accumulate_extrema, merge_extrema, limits_from_extrema
    Plotting         set_equidistant_ticks, draw_map

Entity output names (src/output/fields.h, checked at commit 2004df3):
    "f" + quantity + components + "_" + species, e.g. fB1, fE3, fJ2, fN, fN_1, fV2_2, fT13_1.
    "Tij_s" writes the 6 components with i <= j (fT11_s, fT12_s, fT13_s, fT22_s, fT23_s, fT33_s).
    T^ab per particle = m u^a u^b / gamma, V = sum(m v) / sum(m)  (mass-weighted 3-velocity), all in units of n0.

Units (c = 1, lengths in code units, d0 = skindepth0, rho0 = larmor0):
    sigma0 = (d0 / rho0)^2,   AMP = d0^2 / rho0  (J = AMP curl B in units of n0 e c),   beta = 2 p / (sigma0 B^2)
    d0 is defined with the TOTAL density n0 (both species); each species has n_s = n0/2 (--species-density):
    d_s = d0 sqrt(m_s / (m_e n_s)),   omega_p,s t = t sqrt(n_s m_e / m_s) / d0   (density per species)
"""

import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from adios2 import Stream

#! FFT threads PER MPI RANK: default 1, because the scripts parallelise over ranks (several per node); more threads per rank
#! oversubscribe the cores and slow everything down. Raise it only with few ranks per node:  export ANALYSIS_FFT_WORKERS=8
try:
    import scipy.fft as _fft_module
    _FFT_KWARGS = {"workers": max(1, int(os.environ.get("ANALYSIS_FFT_WORKERS", "1")))}
except ImportError:
    _fft_module = np.fft
    _FFT_KWARGS = {}

TIME_KEY     = "Time"
PARAMS_FILE  = "Simulation_params.txt"
N_TICKS      = 5
EDDY_LABELS  = ("Eddy time 1/(k_min u_perturbed_rms)",)
U_RMS_LABELS = ("u_perturbed_rms [c] loaded", "u_perturbed_rms [c]")      #! older and current printouts


#! ============================================================
#! Command line
#! ============================================================
def add_common_arguments(parser):
    #* arguments shared by every field-dump script
    parser.add_argument("base",         type=str,   help="Directory with fields.NNNNNNNNN.bp files")
    parser.add_argument("outdir",       type=str,   help="Output directory for plots and tables")
    parser.add_argument("--Lx",         type=float, required=True, help="Box length along x in code units")
    parser.add_argument("--Ly",         type=float, required=True, help="Box length along y in code units")
    parser.add_argument("--Lz",         type=float, default=None,  help="Box length along z in code units (required for 3D runs)")
    parser.add_argument("--larmor0",    type=float, required=True, help="rho0 = m0 c^2 / (e B0) in code units")
    parser.add_argument("--mass-ratio", type=float, required=True, dest="mass_ratio", help="m_2/m_1: 1 = pair plasma, > 1 = electron-ion plasma")
    parser.add_argument("--skindepth0", type=float, default=1.0,   help="d0 in code units, defined with the total density n0 (default: 1)")
    parser.add_argument("--species-density", type=float, default=0.5, dest="species_density", help="density per species n_s [n0] (n0 counts both species; default 0.5): d_s = d0 sqrt(m_s / (m_e n_s))")
    parser.add_argument("--b-guide",    type=float, default=1.0,   dest="b_guide", help="Guide field [B0] (default: 1)")
    parser.add_argument("--u-rms",      type=float, default=None,  dest="u_rms", help="Turbulent u_rms [c]; t_eddy = L_x / (2 pi u_rms)")
    parser.add_argument("--params",     type=str,   default=None,  help="Simulation_params.txt (default: fields dir parent, then fields dir)")
    parser.add_argument("--t-eddy",     type=float, default=None,  dest="t_eddy", help="Outer eddy turnover time [code time]")
    parser.add_argument("--per-frame",  action="store_true", dest="per_frame", help="Rescale colours per snapshot instead of one fixed scale")
    parser.add_argument("--list-vars",  action="store_true", dest="list_vars", help="Print the variable names of the first dump and exit")

def check_common_arguments(parser, args):
    #* reject non-physical values before any file is opened
    for name, value in (("--Lx", args.Lx), ("--Ly", args.Ly), ("--larmor0", args.larmor0), ("--skindepth0", args.skindepth0), ("--species-density", args.species_density)):
        if value <= 0.0:
            parser.error(f"{name} must be positive")
    for name, value in (("--Lz", args.Lz), ("--t-eddy", args.t_eddy), ("--u-rms", args.u_rms)):
        if value is not None and value <= 0.0:
            parser.error(f"{name} must be positive")
    if args.mass_ratio < 1.0:
        parser.error("--mass-ratio must be >= 1 (species 1 = electrons is the lighter species)")


#! ============================================================
#! Simulation_params.txt (the pgen printout)
#! ============================================================
def read_setup_value(path, labels):
    #* first number after "=" on the line whose label (text before "=", stripped) is one of `labels`; None if absent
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

def read_setup_text(path, label):
    #* text after "=" on the line whose label is `label`; None if absent
    try:
        with open(path, "r") as params_file:
            for line in params_file:
                if "=" in line and line.split("=", 1)[0].strip() == label:
                    return line.split("=", 1)[1].strip()
    except OSError:
        return None
    return None

def find_eddy_time(params_paths, box_length_x):
    #* (eddy_time, source): the pgen's "Eddy time" line, else L_x / (2 pi u_rms) from its u_perturbed_rms line
    for path in params_paths:
        value = read_setup_value(path, EDDY_LABELS)
        if value is not None and value > 0:
            return value, path
        value = read_setup_value(path, U_RMS_LABELS)
        if value is not None and value > 0:
            return box_length_x / (2.0 * np.pi * value), f"{path}: L_x / (2 pi u_rms), assumes kmin = 1"
    return None, "not found in " + ", ".join(params_paths)


#! ============================================================
#! Reading
#! ============================================================
def step_from_fname(fname):
    #* fields.000000251.bp -> 251
    stem = os.path.basename(fname).rsplit(".", 1)[0]
    try:
        return int(stem.split(".")[-1])
    except ValueError:
        return -1

def read_time(stream):
    #* simulation time in code units: variable first, then attribute; NaN if absent
    for getter in (lambda: stream.read(TIME_KEY), lambda: stream.read_attribute(TIME_KEY)):
        try:
            value = getter()
            if value is not None:
                return float(np.asarray(value).ravel()[0])
        except Exception:
            pass
    return float("nan")

def grid_sizes(stream):
    #* (Nx, Ny, Nz) from the 1D coordinate arrays; Nz is None for a 2D dump
    Nx = np.asarray(stream.read("X1")).size
    Ny = np.asarray(stream.read("X2")).size
    try:
        Nz = np.asarray(stream.read("X3")).size
    except Exception:
        Nz = None
    return Nx, Ny, (Nz if (Nz is not None and Nz > 1) else None)

def list_variables(fname):
    #* variable names of one dump
    with Stream(fname, "r") as stream:
        next(stream.steps())
        try:
            return sorted(stream.available_variables().keys())
        except Exception:
            return []

def read_plane(stream, name, Nx, Ny, Nz, k, missing, dtype=np.float32):
    """
    One x-y plane as (Ny, Nx). Entity writes the slowest axis first: 2D (Ny, Nx), 3D (Nz, Ny, Nx).
    3D reads ONLY plane k (a hyperslab). Returns None and records the name in `missing` if absent or mis-sized.
    """
    try:
        if Nz is None:
            array = np.asarray(stream.read(name))
        else:
            array = np.asarray(stream.read(name, start=[int(k) % int(Nz), 0, 0], count=[1, int(Ny), int(Nx)]))
    except Exception:
        missing.add(name)
        return None
    if array is None or array.size != int(Nx) * int(Ny):
        missing.add(name)
        return None
    return array.reshape(int(Ny), int(Nx)).astype(dtype, copy=False)

def read_stats_csv(path):
    """
    Entity stats file (comma separated, padded header, trailing comma) -> {column name: array}.
    Columns used here: time, Rho_s, T00_s (kinetic energy of species s = T00_s - Rho_s).
    """
    with open(path, "r") as stats_file:
        names = [name.strip() for name in stats_file.readline().split(",") if name.strip() != ""]
    table = np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(len(names)), ndmin=2)
    return {name: table[:, column] for column, name in enumerate(names)}


#! ============================================================
#! Run setup: everything the scripts derive from the arguments and the pgen printout
#! ============================================================
class RunSetup:
    """
    Box, units, eddy time, current filter, file list and dimensionality, identical on every MPI rank.
    Rank 0 reads the files, then broadcasts.
    """

    def __init__(self, args, comm, filter_passes=None, simulation_resolution=None, file_pattern="fields.*.bp"):
        self.comm, self.rank, self.size = comm, comm.Get_rank(), comm.Get_size()
        self.base, self.outdir         = args.base, args.outdir
        self.Lx, self.Ly, self.Lz      = args.Lx, args.Ly, args.Lz
        self.larmor0, self.skindepth0  = args.larmor0, args.skindepth0
        self.b_guide, self.mass_ratio  = args.b_guide, args.mass_ratio
        self.per_frame                 = args.per_frame

        #! units:  sigma0 = (d0 / rho0)^2,  AMP = d0^2 / rho0
        self.sigma0             = (self.skindepth0 / self.larmor0) ** 2
        self.ampere_coefficient = self.skindepth0 ** 2 / self.larmor0

        #! skin depths at the density per species n_s [n0]:  d_e = d0 sqrt(1 / n_s),  d_i = d0 sqrt(m_i / (m_e n_s))  (m_e = m0)
        self.species_density     = getattr(args, "species_density", 0.5)
        self.electron_skin_depth = self.skindepth0 * np.sqrt(1.0 / self.species_density)
        self.ion_skin_depth      = self.skindepth0 * np.sqrt(self.mass_ratio / self.species_density)

        #! map length unit: d_i (electron-ion) or d_e (pair), both at the density per species
        self.is_electron_ion = self.mass_ratio > 1.0
        self.length_unit     = self.ion_skin_depth if self.is_electron_ion else self.electron_skin_depth
        self.length_symbol   = "d_i" if self.is_electron_ion else "d_e"
        self.skin_depth_note = rf"$d_i = \sqrt{{m_i/m_e}}\,d_e = {np.sqrt(self.mass_ratio):.4g}\,d_e$" if self.is_electron_ion else None

        #! species 1 = electron (q = -1, m = 1); species 2 = ion or positron (q = +1, m = mass_ratio)
        self.species_charge = {1: -1.0, 2: +1.0}
        self.species_mass   = {1: 1.0, 2: self.mass_ratio}
        self.species_name   = {1: "electron", 2: ("ion" if self.is_electron_ion else "positron")}

        self.params_candidates = [args.params] if args.params else [os.path.join(os.path.dirname(os.path.normpath(self.base)), PARAMS_FILE), os.path.join(self.base, PARAMS_FILE)]

        #! eddy time: --t-eddy, else --u-rms, else the pgen printout
        self.t_eddy, self.eddy_source = args.t_eddy, "--t-eddy"
        if self.t_eddy is None and args.u_rms is not None:
            self.t_eddy, self.eddy_source = self.Lx / (2.0 * np.pi * args.u_rms), "--u-rms"

        #! current filter of the curl-B J: setting, else "Current filter passes" / "Resolution" in the printout
        self.filter_passes, self.filter_source = filter_passes, "script setting"
        self.simulation_cells, self.cells_source = (tuple(simulation_resolution) if simulation_resolution is not None else None), "script setting"

        payload = None
        if self.rank == 0:
            payload = self._read_on_root(file_pattern)
        payload = comm.bcast(payload, root=0)
        (self.t_eddy, self.eddy_source, self.filter_passes, self.filter_source, self.simulation_cells, self.cells_source, self.files, self.is_3d, self.Nz_global, error) = payload

        if error is not None:
            if self.rank == 0:
                print(f"ERROR: {error}", flush=True)
            raise SystemExit(1)

        self.files_local = self.files[self.rank::self.size]           #! round-robin over ranks: snapshots are independent

        if self.rank == 0:
            os.makedirs(self.outdir, exist_ok=True)
        comm.Barrier()

    def _read_on_root(self, file_pattern):
        t_eddy, eddy_source = self.t_eddy, self.eddy_source
        if t_eddy is None:
            t_eddy, eddy_source = find_eddy_time(self.params_candidates, box_length_x=self.Lx)

        filter_passes, filter_source = self.filter_passes, self.filter_source
        simulation_cells, cells_source = self.simulation_cells, self.cells_source
        for path in self.params_candidates:
            if filter_passes is None:
                value = read_setup_value(path, ("Current filter passes",))
                if value is not None:
                    filter_passes, filter_source = int(value), path
            if simulation_cells is None:
                resolution = read_setup_text(path, "Resolution")
                try:
                    simulation_cells, cells_source = tuple(int(n) for n in resolution.split("x")), path
                except (AttributeError, ValueError):
                    pass
        if filter_passes is None:
            filter_passes, filter_source = 0, "not found: NO filter applied to the curl-B J"
        if simulation_cells is None:
            cells_source = "not found: the dump grid is taken as the simulation grid"

        files = sorted(glob.glob(os.path.join(self.base, file_pattern)))
        if len(files) == 0:
            return (t_eddy, eddy_source, filter_passes, filter_source, simulation_cells, cells_source, files, False, 0, f"no {file_pattern} in {self.base}")

        with Stream(files[0], "r") as stream:
            next(stream.steps())
            _, _, Nz = grid_sizes(stream)
        is_3d = Nz is not None
        error = None
        if is_3d and self.Lz is None:
            error = "this is a 3D run (X3 present); --Lz is required"
        if (not is_3d) and self.Lz is not None:
            error = "this is a 2D run; --Lz is not applicable"
        return (t_eddy, eddy_source, filter_passes, filter_source, simulation_cells, cells_source, files, is_3d, (int(Nz) if is_3d else 0), error)

    def map_extent(self):
        #* [x_lo, x_hi, y_lo, y_hi] of the maps in d_i (electron-ion) or d_e (pair)
        return [0.0, self.Lx / self.length_unit, 0.0, self.Ly / self.length_unit]

    def time_axis(self, t_code):
        #* (values, label): t / tau_eddy if known, else t c / L_x
        t_code = np.asarray(t_code, dtype=float)
        if self.t_eddy is not None:
            return t_code / self.t_eddy, r"$t/\tau_{\rm eddy}$"
        return t_code / self.Lx, r"$t\,c/L_x$"

    def time_label(self, t_code, step_index):
        """
        Figure title:  line 1: Omega_ce t = t |B_g| / rho0,  omega_pe t = t sqrt(n_s) / d0 = t / d_e  (+ Omega_ci t = Omega_ce t / mu,  omega_pi t = omega_pe t / sqrt(mu));
                       line 2: t / tau_eddy, t c / L_x (light-crossing time L_x/c) and the d_i note.
        """
        if np.isnan(t_code):
            return f"step {step_index:09d}   (time not found -- check TIME_KEY)"
        omega_pe_t = t_code / self.electron_skin_depth                    #! omega_pe = c / d_e, d_e at the density per species
        terms      = []
        if self.b_guide != 0.0:
            omega_ce_t = t_code * abs(self.b_guide) / self.larmor0
            terms.append(rf"$\Omega_{{c,e}} t$ = {omega_ce_t:.4g}")
        terms.append(rf"$\omega_{{p,e}} t$ = {omega_pe_t:.5g}")
        if self.is_electron_ion:
            if self.b_guide != 0.0:
                terms.append(rf"$\Omega_{{c,i}} t$ = {omega_ce_t / self.mass_ratio:.4g}")
            terms.append(rf"$\omega_{{p,i}} t$ = {omega_pe_t / np.sqrt(self.mass_ratio):.5g}")
        label       = ",      ".join(terms)
        second_line = []
        if self.t_eddy is not None:
            second_line.append(rf"$t/\tau_{{\rm eddy}}$ = {t_code / self.t_eddy:.2f}  ($\tau_{{\rm eddy}}$ = {self.t_eddy:.4g})")
        second_line.append(rf"$t\,c/L_x$ = {t_code / self.Lx:.2f}  ($L_x/c$ = {self.Lx:.4g})")          #! light-crossing time of the box, c = 1
        if self.skin_depth_note is not None:
            second_line.append(self.skin_depth_note)
        if second_line:
            label += "\n" + ";    ".join(second_line)
        if self.is_3d:
            label += f"   |   $z = {0.5 * self.Lz / self.length_unit:.4g}\\,{self.length_symbol}$"
        return label

    def print_summary(self, extra_lines=()):
        #* run summary on rank 0
        if self.rank != 0:
            return
        print(f"Found {len(self.files)} files   ({self.size} MPI ranks)", flush=True)
        print(f"    Dimensionality      = {'3D' if self.is_3d else '2D'}", flush=True)
        print(f"    Box L_x, L_y         = {self.Lx:g}, {self.Ly:g} code units = {self.Lx / self.length_unit:.4g}, {self.Ly / self.length_unit:.4g} {self.length_symbol}", flush=True)
        if self.is_3d:
            print(f"    Box L_z              = {self.Lz:g} code units; maps at the mid-plane k = {self.Nz_global // 2} of {self.Nz_global}", flush=True)
        print(f"    rho0, d0, B_guide    = {self.larmor0:g}, {self.skindepth0:g}, {self.b_guide:g}   (sigma0 = {self.sigma0:.4g}, AMP = {self.ampere_coefficient:.4g})", flush=True)
        print(f"    Mass ratio          = {self.mass_ratio:g}  ({'electron-ion' if self.is_electron_ion else 'pair'} plasma; maps in {self.length_symbol})", flush=True)
        print(f"    Density per species = {self.species_density:g} n0  (d_e = {self.electron_skin_depth:.4g}, d_i = {self.ion_skin_depth:.4g} code units)", flush=True)
        if self.t_eddy is not None:
            print(f"    Eddy turnover       = {self.t_eddy:.6g}  ({self.eddy_source})", flush=True)
        else:
            print(f"    Eddy turnover       = none  ({self.eddy_source}; pass --t-eddy or --u-rms)", flush=True)
        print(f"    curl-B J filter     = {self.filter_passes} passes  ({self.filter_source})", flush=True)
        print(f"    Simulation grid     = {self.simulation_cells if self.simulation_cells is not None else 'dump grid'}  ({self.cells_source})", flush=True)
        print(f"    Colour scale        = {'per frame' if self.per_frame else 'fixed across all frames'}", flush=True)
        for line in extra_lines:
            print(f"    {line}", flush=True)
        print(" ", flush=True)


#! ============================================================
#! Numerics
#! ============================================================
def block_size(setup, Nx, Ny, block_de):
    #* divisor of gcd(Nx, Ny) closest to block_de d_e in cells, so the blocks tile the plane exactly
    target   = block_de * setup.electron_skin_depth * Nx / setup.Lx          #! d_e at the density per species
    common   = int(np.gcd(int(Nx), int(Ny)))
    divisors = [d for d in range(1, common + 1) if common % d == 0]
    return min(divisors, key=lambda d: abs(d - target))

def block_average(data, block):
    #* mean over block x block cells, ignoring NaN cells
    if data is None or block <= 1:
        return data
    rows, columns = data.shape
    blocks = data.reshape(rows // block, block, columns // block, block)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.nansum(blocks, axis=(1, 3), dtype=np.float64) / np.sum(np.isfinite(blocks), axis=(1, 3))).astype(np.float32)

def centred_derivative(field, axis, spacing):
    #* periodic centred difference:  df/dx_i = (f[i+1] - f[i-1]) / (2 dx);  axis 1 = x, axis 0 = y of a (Ny, Nx) plane
    return (np.roll(field, -1, axis=axis) - np.roll(field, 1, axis=axis)) / (2.0 * spacing)

def current_from_curl_B(stream, setup, Nx, Ny, Nz, k, missing):
    """
    J = AMP curl(B) on plane k, passed through the code's binomial current filter so it matches the dumped J:
        transfer = cos^(2N)(k_x dx/2) cos^(2N)(k_y dy/2),  N = current filter passes,  dx, dy = SIMULATION cell
    x, y derivatives spectral (periodic); z derivative centred across planes k -/+ 1 (3D only, unfiltered along z).
    """
    Bx = read_plane(stream, "fB1", Nx, Ny, Nz, k, missing, dtype=np.float64)
    By = read_plane(stream, "fB2", Nx, Ny, Nz, k, missing, dtype=np.float64)
    Bz = read_plane(stream, "fB3", Nx, Ny, Nz, k, missing, dtype=np.float64)
    if (Bx is None) or (By is None) or (Bz is None):
        return None, None, None
    k_x = 2.0 * np.pi * np.fft.fftfreq(int(Nx), d=setup.Lx / int(Nx))[None, :]
    k_y = 2.0 * np.pi * np.fft.fftfreq(int(Ny), d=setup.Ly / int(Ny))[:, None]
    dx_simulation = setup.Lx / setup.simulation_cells[0] if setup.simulation_cells is not None else setup.Lx / int(Nx)
    dy_simulation = setup.Ly / setup.simulation_cells[1] if setup.simulation_cells is not None else setup.Ly / int(Ny)
    transfer = (np.cos(0.5 * k_x * dx_simulation) ** 2 * np.cos(0.5 * k_y * dy_simulation) ** 2) ** setup.filter_passes

    def spectral(field, operator):
        return np.real(_fft_module.ifft2(operator * _fft_module.fft2(field, **_FFT_KWARGS), **_FFT_KWARGS))

    dBx_dz, dBy_dz = 0.0, 0.0
    if Nz is not None:
        dz = setup.Lz / int(Nz)
        Bx_above, By_above = (read_plane(stream, name, Nx, Ny, Nz, k + 1, missing, dtype=np.float64) for name in ("fB1", "fB2"))
        Bx_below, By_below = (read_plane(stream, name, Nx, Ny, Nz, k - 1, missing, dtype=np.float64) for name in ("fB1", "fB2"))
        dBx_dz = (Bx_above - Bx_below) / (2.0 * dz)
        dBy_dz = (By_above - By_below) / (2.0 * dz)

    #! (curl B)_x = dBz/dy - dBy/dz,  (curl B)_y = dBx/dz - dBz/dx,  (curl B)_z = dBy/dx - dBx/dy
    Jx = setup.ampere_coefficient * spectral(spectral(Bz, 1j * k_y) - dBy_dz, transfer)
    Jy = setup.ampere_coefficient * spectral(dBx_dz - spectral(Bz, 1j * k_x), transfer)
    Jz = setup.ampere_coefficient * spectral(spectral(By, 1j * k_x) - spectral(Bx, 1j * k_y), transfer)
    return Jx.astype(np.float32), Jy.astype(np.float32), Jz.astype(np.float32)

def read_current(stream, setup, Nx, Ny, Nz, k, missing, J_from="data"):
    """
    (Jx, Jy, Jz, source) on plane k in n0 e c:
        J_from = "data": the dump's fJ1-3, AMP curl(B) if they are absent;   "curl": always AMP curl(B).
    source is "dump", "AMP curl(B)" or None (nothing available).
    """
    if J_from == "data":
        missing_J = set()
        Jx, Jy, Jz = (read_plane(stream, name, Nx, Ny, Nz, k, missing_J) for name in ("fJ1", "fJ2", "fJ3"))
        if not missing_J:
            return Jx, Jy, Jz, "dump"
    Jx, Jy, Jz = current_from_curl_B(stream, setup, Nx, Ny, Nz, k, missing)
    if Jx is None:
        missing |= {"fJ1", "fJ2", "fJ3"}
        return None, None, None, None
    return Jx, Jy, Jz, "AMP curl(B)"


#! ============================================================
#! Maxwell-Juttner mean Lorentz factor
#! ============================================================
def _mean_lorentz_table(theta_grid, intervals=4000, t_max=9.0):
    #* <gamma>(theta) = K1(1/theta)/K2(1/theta) + 3 theta by Simpson quadrature in t (eps = gamma - 1 = theta t^2),
    #* weight t^2 (1 + eps) sqrt(1 + eps/2) exp(-t^2): no underflow at small theta, exact to ~1e-15 for 1e-3 <= theta <= 1e3
    t        = np.linspace(0.0, t_max, intervals + 1)
    simpson  = np.where((np.arange(intervals + 1) % 2) == 1, 4.0, 2.0)
    simpson[0] = simpson[-1] = 1.0
    eps      = theta_grid[:, None] * t[None, :]**2
    weight   = t[None, :]**2 * (1.0 + eps) * np.sqrt(1.0 + 0.5 * eps) * np.exp(-t[None, :]**2) * simpson[None, :]
    return np.sum((1.0 + eps) * weight, axis=1) / np.sum(weight, axis=1)

_THETA_GRID     = np.logspace(-6.0, 3.0, 1801)
_LOG_THETA_GRID = np.log(_THETA_GRID)
_HEAT_GRID      = (_mean_lorentz_table(_THETA_GRID) - 1.0) / _THETA_GRID           #! (<gamma> - 1) / theta: smooth, 3/2 (cold) -> 3 (ultra-relativistic)

def mean_lorentz_factor(theta):
    #* <gamma> of a Maxwell-Juttner distribution, theta = kT / (m c^2), interpolated as 1 + theta f(ln theta), f = (<gamma> - 1)/theta
    theta = np.maximum(np.asarray(theta, dtype=np.float64), 0.0)
    f = np.interp(np.log(np.clip(theta, _THETA_GRID[0], _THETA_GRID[-1])), _LOG_THETA_GRID, _HEAT_GRID)
    return 1.0 + theta * f


#! ============================================================
#! Species moments: densities, velocities, charge density
#! ============================================================
def read_species_density(stream, s, Nx, Ny, Nz, k, notes):
    #* n_s [n0] from fN_s, else fN / 2 (quasi-neutral plasma with equal species densities); None if neither exists
    probe   = set()
    density = read_plane(stream, f"fN_{s}", Nx, Ny, Nz, k, probe)
    if density is not None:
        return density
    total = read_plane(stream, "fN", Nx, Ny, Nz, k, probe)
    if total is None:
        return None
    notes.add(f"n_{s} = fN / 2")
    return 0.5 * total

def read_species_velocity(stream, s, Nx, Ny, Nz, k):
    #* (Vx, Vy, Vz) [c] of species s from fVi_s (mass-weighted mean 3-velocity), or None
    probe      = set()
    components = [read_plane(stream, f"fV{i}_{s}", Nx, Ny, Nz, k, probe) for i in (1, 2, 3)]
    return None if probe else components

def species_state(stream, setup, Nx, Ny, Nz, k, missing, notes, J_from="data", current=None, density_floor=1.0e-3):
    """
    Densities and velocities of species 1 and 2 on plane k.
    A missing species velocity follows from  J = q_1 n_1 V_1 + q_2 n_2 V_2  (J in n0 e c, n in n0, V in c):
        V_s = (J - q_o n_o V_o) / (q_s n_s),   o = the other species,   n_s floored at density_floor x <n_s>
    current: (Jx, Jy, Jz, source) already read on this plane, or None (read here only if a velocity must be reconstructed).
    Returns (densities, velocities, current); entries are None where nothing is available.
    """
    densities  = {s: read_species_density(stream, s, Nx, Ny, Nz, k, notes) for s in (1, 2)}
    velocities = {s: read_species_velocity(stream, s, Nx, Ny, Nz, k) for s in (1, 2)}
    for s in (1, 2):
        if densities[s] is None:
            missing.add(f"fN_{s} (and fN)")
    if any(velocities[s] is None for s in (1, 2)) and current is None:
        current = read_current(stream, setup, Nx, Ny, Nz, k, missing, J_from=J_from)
    for s in (1, 2):
        if velocities[s] is not None:
            continue
        other = 3 - s
        if velocities[other] is None or current is None or current[3] is None or densities[s] is None or densities[other] is None:
            missing.add(f"fV1_{s}..fV3_{s} (not reconstructible)")
            continue
        density_s     = np.maximum(densities[s], density_floor * float(np.mean(densities[s], dtype=np.float64)))
        velocities[s] = [((current[i] - setup.species_charge[other] * densities[other] * velocities[other][i]) / (setup.species_charge[s] * density_s)).astype(np.float32) for i in range(3)]
        notes.add(f"V_{s} from J and V_{other}")
    return densities, velocities, current

def charge_density_from_gauss(stream, setup, Ex, Ey, Nx, Ny, Nz, k, missing):
    """
    rho_c [n0 e] = AMP div E  (Gauss's law in code units; exact in Entity, whose deposit conserves charge).
    Centred differences in x, y; 3D adds dEz/dz from planes k -/+ 1. More accurate than q_1 n_1 + q_2 n_2 from noisy moments.
    """
    divergence = centred_derivative(Ex, axis=1, spacing=setup.Lx / Nx) + centred_derivative(Ey, axis=0, spacing=setup.Ly / Ny)
    if Nz is not None:
        Ez_above = read_plane(stream, "fE3", Nx, Ny, Nz, k + 1, missing)
        Ez_below = read_plane(stream, "fE3", Nx, Ny, Nz, k - 1, missing)
        if Ez_above is not None and Ez_below is not None:
            divergence = divergence + (Ez_above - Ez_below) / (2.0 * setup.Lz / Nz)
    return (setup.ampere_coefficient * divergence).astype(np.float32)


#! ============================================================
#! Colour scales
#!   panel spec = (label, kind, cmap, group);  kind "div" = symmetric about 0, "seq" = [0, vmax], "log" = (low, high) > 0
#!   panels in the same group share one colour scale
#! ============================================================
def parse_colour_limits(colour_limits, panel_specs):
    #* COLOUR_LIMITS setting -> {group: (vmin, vmax)}: a single V for "div" groups, (LOW, HIGH) otherwise
    user_limits = {}
    for _label, kind, _cmap, group in panel_specs:
        value = colour_limits.get(group)
        if value is None or group in user_limits:
            continue
        if kind == "div":
            if np.ndim(value) != 0 or not float(value) > 0.0:
                raise SystemExit(f"COLOUR_LIMITS[\"{group}\"] must be one positive number V (limits [-V, V]), got {value!r}")
            user_limits[group] = (-float(value), float(value))
        else:
            if np.ndim(value) != 1 or len(value) != 2 or not float(value[0]) < float(value[1]):
                raise SystemExit(f"COLOUR_LIMITS[\"{group}\"] must be (LOW, HIGH) with LOW < HIGH, got {value!r}")
            if kind == "log" and not float(value[0]) > 0.0:
                raise SystemExit(f"COLOUR_LIMITS[\"{group}\"]: LOW must be > 0 on a log scale, got {value!r}")
            user_limits[group] = (float(value[0]), float(value[1]))
    return user_limits

def panel_extremum(data, kind, percentile):
    #* div: p_pct of |data|;  seq: p_pct of data;  log: (p_(100 - pct), p_pct) of the positive values
    if data is None:
        return None
    finite = data[np.isfinite(data)]
    if kind == "log":
        positive = finite[finite > 0.0]
        if positive.size == 0:
            return None
        return (float(np.percentile(positive, 100.0 - percentile)), float(np.percentile(positive, percentile)))
    if finite.size == 0:
        return None
    return float(np.percentile(np.abs(finite), percentile) if kind == "div" else np.percentile(finite, percentile))

def _combine(kind, current, new):
    #* widest range: max for div/seq, (min low, max high) for log
    if new is None:
        return current
    if current is None:
        return new
    if kind == "log":
        return (min(current[0], new[0]), max(current[1], new[1]))
    return max(current, new)

def accumulate_extrema(accumulator, panels, panel_specs, percentile):
    #* fold one snapshot's panels into {group: extremum}
    for label, kind, _cmap, group in panel_specs:
        accumulator[group] = _combine(kind, accumulator.get(group), panel_extremum(panels.get(label), kind, percentile))
    return accumulator

def merge_extrema(accumulators, panel_specs):
    #* combine per-rank accumulators (from comm.allgather) into one
    group_kind = {group: kind for _label, kind, _cmap, group in panel_specs}
    merged = {}
    for accumulator in accumulators:
        for group, value in accumulator.items():
            merged[group] = _combine(group_kind[group], merged.get(group), value)
    return merged

def limits_from_extrema(accumulator, panel_specs, user_limits):
    #* {group: (vmin, vmax)}: COLOUR_LIMITS where set, else the accumulated extrema, with safe fall-backs
    limits = {}
    for _label, kind, _cmap, group in panel_specs:
        if group in limits:
            continue
        if user_limits.get(group) is not None:
            limits[group] = user_limits[group]
            continue
        value = accumulator.get(group)
        if kind == "log":
            low, high = value if value is not None else (np.nan, np.nan)
            if not (np.isfinite(high) and high > 0.0):
                high = 1.0
            if not (np.isfinite(low) and 0.0 < low < high):
                low = 1.0e-3 * high
            limits[group] = (low, high)
            continue
        if value is None or not np.isfinite(value) or value <= 0.0:
            value = 1.0
        limits[group] = (-value, value) if kind == "div" else (0.0, value)
    return limits

def print_limits(limits, user_limits, title):
    #* the limits actually used, so they can be copied into COLOUR_LIMITS
    print(title, flush=True)
    for group, (low, high) in limits.items():
        tag = "   (set by hand)" if user_limits.get(group) is not None else ""
        print(f"    {group:16s} [{low:+.4g}, {high:+.4g}]{tag}", flush=True)
    print(" ", flush=True)


#! ============================================================
#! Plotting
#! ============================================================
def set_equidistant_ticks(ax, extent, n=N_TICKS):
    #* exactly n equidistant ticks on both axes, no minor ticks
    x_ticks = np.linspace(extent[0], extent[1], n)
    y_ticks = np.linspace(extent[2], extent[3], n)
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)
    ax.set_xticklabels([f"{v:g}" for v in x_ticks])
    ax.set_yticklabels([f"{v:g}" for v in y_ticks])
    ax.minorticks_off()

def draw_map(fig, ax, data, kind, cmap, limits, extent, length_symbol, title, units="", bad_colour=None):
    """
    One map panel: title, axes in d_i / d_e, 5 ticks, colourbar.
    log: values <= 0 drawn in the lowest colour;  NaN drawn in bad_colour (default: lowest colour for log, light grey otherwise).
    """
    ax.set_title(title)
    ax.tick_params(axis="both", which="major", labelsize=10, length=6)
    ax.set_xlabel(rf"$x\ [{length_symbol}]$")
    ax.set_ylabel(rf"$y\ [{length_symbol}]$")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    set_equidistant_ticks(ax, extent)
    if data is None:
        ax.text(0.5, 0.5, "not in dump", transform=ax.transAxes, ha="center", va="center", fontsize=11, color="0.5")
        return None
    vmin, vmax = limits
    cmap_object = plt.get_cmap(cmap).copy()
    if kind == "log":
        cmap_object.set_bad(bad_colour if bad_colour is not None else cmap_object(0.0))
        image = ax.imshow(np.ma.masked_less_equal(np.ma.masked_invalid(data), 0.0), origin="lower", aspect="equal", extent=extent, cmap=cmap_object, norm=LogNorm(vmin=vmin, vmax=vmax))
    else:
        cmap_object.set_bad(bad_colour if bad_colour is not None else "0.85")
        image = ax.imshow(np.ma.masked_invalid(data), origin="lower", aspect="equal", extent=extent, cmap=cmap_object, vmin=vmin, vmax=vmax)
    colourbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    if units:
        colourbar.set_label(units)
    return image