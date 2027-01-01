"""MATLAB-derived dynamic-fault post-processing helpers.

The functions in this module translate the legacy MATLAB scripts under
``example/tangshanzw/post_proc`` and ``mfiles/draw_fault`` /
``mfiles/draw_PGVAD`` to Python.  Rank-0 files are already global, so the
old per-rank gather loops are simplified to direct reads; array orientation
follows MATLAB (``(j, k)`` for plane fields) and variable names are matched
case-insensitively so both the legacy lowercase names and the solver's
current names work.
"""

from __future__ import annotations

import glob
import math
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from netCDF4 import Dataset

from cgfd3d.config import load_config

_FAULT_ALL = (
    "Tn", "Ts1", "Ts2", "Vs", "Vs1", "Vs2",
    "Slip", "Slip1", "Slip2", "Peak_vs", "Init_t0",
)
_UNITS = {
    "Tn": "Pa", "Ts1": "Pa", "Ts2": "Pa",
    "Vs": "m/s", "Vs1": "m/s", "Vs2": "m/s",
    "Slip": "m", "Slip1": "m", "Slip2": "m",
    "Peak_vs": "m/s", "Init_t0": "s",
}


def _norm_dir(path) -> str:
    return os.fspath(path)


def _find_fault_file(output_dir: str, fault_id: Optional[int] = None) -> str:
    output_dir = _norm_dir(output_dir)
    if fault_id is not None:
        cand = os.path.join(
            output_dir, f"fault_i{int(fault_id)}_px0_py0_pz0.nc"
        )
        if os.path.exists(cand):
            return cand
        matches = sorted(glob.glob(
            os.path.join(output_dir, f"fault_i{int(fault_id)}_px*_py*_pz*.nc")
        ))
        if matches:
            return matches[0]
    matches = sorted(glob.glob(
        os.path.join(output_dir, "fault_i*_px0_py0_pz0.nc")
    ))
    if not matches:
        matches = sorted(glob.glob(
            os.path.join(output_dir, "fault_i*_px*_py*_pz*.nc")
        ))
    if not matches:
        raise FileNotFoundError(
            f"no fault_i*_px0_py0_pz0.nc found in {output_dir}"
        )
    return matches[0]


def _var_name(ds: Dataset, varnm: str) -> str:
    lookup = {str(name).lower(): str(name) for name in ds.variables}
    key = str(varnm).strip().lower()
    if key in lookup:
        return lookup[key]
    # Legacy aliases with underscores removed (init_t0 vs initt0).
    key2 = key.replace("_", "")
    for name, orig in lookup.items():
        if name.replace("_", "") == key2:
            return orig
    raise ValueError(
        f"variable {varnm!r} not found; available: "
        + ", ".join(sorted(ds.variables))
    )


def _is_config_file(path) -> bool:
    try:
        s = os.fspath(path)
    except TypeError:
        return False
    return os.path.isfile(s)


def _fault_id_from_file(fname: str) -> int:
    base = os.path.basename(fname)
    try:
        return int(base.split("fault_i", 1)[1].split("_", 1)[0])
    except (IndexError, ValueError):
        return 1


# ---------------------------------------------------------------------------
# NetCDF gather functions (MATLAB behavior: (j, k) plane orientation)
# ---------------------------------------------------------------------------

def fault_num_time(output_dir: str, fault_id: Optional[int] = None) -> int:
    fname = _find_fault_file(output_dir, fault_id)
    with Dataset(fname, "r") as ds:
        if "time" in ds.dimensions:
            return int(len(ds.dimensions["time"]))
        if "time" in ds.variables:
            return int(ds.variables["time"].size)
        for dim, var in ds.dimensions.items():
            if str(dim).lower().startswith("time"):
                return int(len(var))
    raise ValueError(f"no time dimension found in {fname}")


def gather_fault_1tlay(output_dir: str, nlayer: int, varnm: str,
                       nproj: Optional[int] = None,
                       nprok: Optional[int] = None,
                       fault_id: Optional[int] = None):
    """Read one 1-based time layer; returns ``(V, t)`` with V shape (j, k)."""
    del nproj, nprok
    fname = _find_fault_file(output_dir, fault_id)
    with Dataset(fname, "r") as ds:
        ds.set_auto_mask(False)
        name = _var_name(ds, varnm)
        time = np.asarray(ds.variables["time"][:], dtype=np.float64).reshape(-1)
        layer = int(nlayer)
        if layer < 1 or layer > time.size:
            raise ValueError(
                f"nlayer={layer} out of range 1..{time.size} in {fname}"
            )
        var = ds.variables[name]
        arr = np.asarray(var[layer - 1], dtype=np.float64)
        # Native storage is (k, j) for 2-D variables; MATLAB reports (j, k).
        if arr.ndim == 2:
            arr = arr.T
        return np.ascontiguousarray(arr), float(time[layer - 1])


def gather_fault_notime(output_dir: str, varnm: str,
                        nproj: Optional[int] = None,
                        nprok: Optional[int] = None,
                        fault_id: Optional[int] = None):
    """Read a time-independent plane variable (e.g. Init_t0) as (j, k)."""
    del nproj, nprok
    fname = _find_fault_file(output_dir, fault_id)
    with Dataset(fname, "r") as ds:
        ds.set_auto_mask(False)
        name = _var_name(ds, varnm)
        arr = np.asarray(ds.variables[name][:], dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"variable {name!r} is not 2-D")
        return np.ascontiguousarray(arr.T)


def gather_fault_full(output_dir: str, fault_id: int, varnm: str):
    """Read all frames of a fault variable as (nt, j, k) plus time (nt,)."""
    fname = _find_fault_file(output_dir, fault_id)
    with Dataset(fname, "r") as ds:
        ds.set_auto_mask(False)
        name = _var_name(ds, varnm)
        time = np.asarray(ds.variables["time"][:], dtype=np.float64).reshape(-1)
        arr = np.asarray(ds.variables[name][:], dtype=np.float64)
        if arr.ndim == 3:
            # native (time, k, j) -> (time, j, k)
            arr = np.transpose(arr, (0, 2, 1))
        return np.ascontiguousarray(arr), time


def gather_fault_coord_matlab(output_dir: str, fault_id: int = 1,
                              nproj: Optional[int] = None,
                              nprok: Optional[int] = None):
    """MATLAB ``gather_fault_coord``: return X, Y, Z with shape (j, k)."""
    del nproj, nprok
    output_dir = _norm_dir(output_dir)
    fname = _find_fault_file(output_dir, fault_id)
    with Dataset(fname, "r") as ds:
        ds.set_auto_mask(False)
        if "fault_index" in ds.ncattrs():
            i_phys = int(np.asarray(ds.getncattr("fault_index")).reshape(-1)[0])
        elif "i_index_with_ghosts_in_this_thread" in ds.ncattrs():
            i_phys = int(np.asarray(
                ds.getncattr("i_index_with_ghosts_in_this_thread")
            ).reshape(-1)[0]) - 3
        else:
            i_phys = 0
    coord_file = os.path.join(output_dir, "coord_px0_py0_pz0.nc")
    if not os.path.exists(coord_file):
        cands = sorted(glob.glob(os.path.join(output_dir, "coord_px*.nc")))
        if not cands:
            raise FileNotFoundError(
                f"coordinate file not found in {output_dir}"
            )
        coord_file = cands[0]
    with Dataset(coord_file, "r") as ds:
        ds.set_auto_mask(False)
        X = np.asarray(ds.variables["x"][:, :, i_phys], dtype=np.float64).T
        Y = np.asarray(ds.variables["y"][:, :, i_phys], dtype=np.float64).T
        Z = np.asarray(ds.variables["z"][:, :, i_phys], dtype=np.float64).T
    return np.ascontiguousarray(X), np.ascontiguousarray(Y), np.ascontiguousarray(Z)


def gather_fault_media(output_dir: str, faultid: int, varnm: str,
                       nproj: Optional[int] = None,
                       nprok: Optional[int] = None):
    """Read a medium component on the fault plane as (j, k)."""
    del nproj, nprok
    output_dir = _norm_dir(output_dir)
    fname = _find_fault_file(output_dir, faultid)
    with Dataset(fname, "r") as ds:
        ds.set_auto_mask(False)
        if "fault_index" in ds.ncattrs():
            idx = int(np.asarray(ds.getncattr("fault_index")).reshape(-1)[0])
        else:
            idx = int(np.asarray(
                ds.getncattr("i_index_with_ghosts_in_this_thread")
            ).reshape(-1)[0]) - 3
    media_file = os.path.join(output_dir, "media_px0_py0_pz0.nc")
    if not os.path.exists(media_file):
        cands = sorted(glob.glob(os.path.join(output_dir, "media_px*.nc")))
        if not cands:
            raise FileNotFoundError(f"media file not found in {output_dir}")
        media_file = cands[0]
    with Dataset(media_file, "r") as ds:
        ds.set_auto_mask(False)
        name = _var_name(ds, varnm)
        arr = np.asarray(ds.variables[name][:, :, idx], dtype=np.float64).T
    return np.ascontiguousarray(arr)


# Flexible modern/MATLAB dispatch wrappers.
def gather_fault(*args, **kwargs):
    """Read fault output.

    MATLAB-compatible call: ``gather_fault(output_dir, faultid, nlayer,
    varnm, nproj=None, nprok=None) -> (V_jk, t)``.  Modern config-based call
    ``gather_fault(parfnm, output_dir, fault_id, varnm, nlayer=None, ...)``
    keeps the native ``(k, j)`` / ``(time, k, j)`` orientation.
    """
    if args and os.path.isdir(_norm_dir(args[0])):
        output_dir = _norm_dir(args[0])
        fault_id = args[1] if len(args) > 1 else kwargs.get("faultid", 1)
        nlayer = args[2] if len(args) > 2 else kwargs.get("nlayer", 1)
        varnm = args[3] if len(args) > 3 else kwargs.get("varnm", "Slip")
        return gather_fault_1tlay(output_dir, nlayer, varnm,
                                  fault_id=fault_id)
    from . import netcdf_io as nio
    # Make variable lookup case-insensitive for the modern API too.
    if len(args) >= 4:
        args = list(args)
        args[3] = _map_var_legacy(args[3])
    elif "varnm" in kwargs:
        kwargs["varnm"] = _map_var_legacy(kwargs["varnm"])
    return nio.gather_fault(*args, **kwargs)


def gather_fault_final(*args, **kwargs):
    """Read final fields.

    MATLAB-compatible call: ``gather_fault_final(output_dir, faultid, varnm,
    nproj=None, nprok=None) -> V_jk``.  Modern config-based call returns
    ``(Peak_vs, Init_t0)``.
    """
    if args and os.path.isdir(_norm_dir(args[0])):
        output_dir = _norm_dir(args[0])
        fault_id = args[1] if len(args) > 1 else kwargs.get("faultid", 1)
        varnm = args[2] if len(args) > 2 else kwargs.get("varnm", "Init_t0")
        return gather_fault_notime(output_dir, varnm, fault_id=fault_id)
    from . import netcdf_io as nio
    return nio.gather_fault_final(*args, **kwargs)


def gather_fault_coord(*args, **kwargs):
    """Read fault coordinates.

    MATLAB-compatible call ``gather_fault_coord(output_dir, faultid=1,
    nproj=None, nprok=None) -> (X, Y, Z)`` with shape (j, k); modern
    config-based call returns a dictionary of plane arrays.
    """
    if args and os.path.isdir(_norm_dir(args[0])):
        output_dir = _norm_dir(args[0])
        fault_id = args[1] if len(args) > 1 else kwargs.get("faultid", 1)
        return gather_fault_coord_matlab(output_dir, int(fault_id))
    from . import netcdf_io as nio
    return nio.gather_fault_coord(*args, **kwargs)


def _map_var_legacy(varnm):
    lookup = {name.lower(): name for name in _FAULT_ALL}
    key = str(varnm).strip().lower()
    return lookup.get(key, varnm)


# ---------------------------------------------------------------------------
# Geometry/plot helpers
# ---------------------------------------------------------------------------

def _box_slices(cfg, fault_id: int, X_shape):
    try:
        boxes = cfg.fault.grid
        if boxes and isinstance(boxes[0], (list, tuple)):
            j1, j2, k1, k2 = [int(v) for v in boxes[fault_id - 1]]
        elif boxes:
            j1, j2, k1, k2 = [int(v) for v in boxes]
        else:
            return slice(None), slice(None)
    except Exception:
        return slice(None), slice(None)
    nj, nk = X_shape
    j1 = max(0, min(j1, nj - 1))
    j2 = max(j1, min(j2, nj - 1))
    k1 = max(0, min(k1, nk - 1))
    k2 = max(k1, min(k2, nk - 1))
    return slice(j1, j2 + 1), slice(k1, k2 + 1)


def _resolve_output_dir(parfnm, output_dir):
    if output_dir is not None:
        return str(output_dir)
    cfg = load_config(str(parfnm))
    return str(cfg.output.directory)


def _view_3d(ax, view=(60, 30)):
    az, el = float(view[0]), float(view[1])
    # MATLAB azimuth is measured clockwise from the negative y axis.
    ax.view_init(elev=el, azim=az - 90.0)


def _equal_box_aspect(ax, X, Y, Z):
    def span(a):
        d = float(np.nanmax(a) - np.nanmin(a))
        return d if d > 0 else 1.0
    ax.set_box_aspect((span(X), span(Y), span(Z)))


def _surface(ax, X, Y, Z, C, title, xlabel="", ylabel="", zlabel="",
             view=(60, 30), cmap="jet", clabel="", shading="flat"):
    rstride = max(1, int(math.ceil(C.shape[0] / 120.0)))
    cstride = max(1, int(math.ceil(C.shape[1] / 120.0)))
    surf = ax.plot_surface(
        X, Y, Z, facecolors=_facecolors(C, cmap, shading),
        rstride=rstride, cstride=cstride, linewidth=0, antialiased=False,
        shade=False,
    )
    ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if zlabel:
        ax.set_zlabel(zlabel)
    _view_3d(ax, view)
    _equal_box_aspect(ax, X, Y, Z)
    return surf


def _facecolors(C, cmap_name, shading):
    from matplotlib import colormaps
    cmap = colormaps.get_cmap(cmap_name)
    c = np.asarray(C, dtype=np.float64)
    finite = np.isfinite(c)
    if not np.any(finite):
        return cmap(np.zeros_like(c))
    lo, hi = float(np.nanmin(c)), float(np.nanmax(c))
    if hi <= lo:
        norm = np.zeros_like(c)
    else:
        norm = (c - lo) / (hi - lo)
    norm = np.clip(np.nan_to_num(norm, nan=0.0), 0.0, 1.0)
    return cmap(norm)


def _add_surface_colorbar(fig, ax, C, cmap_name, label=""):
    from matplotlib import colormaps
    cmap = colormaps.get_cmap(cmap_name)
    c = np.asarray(C, dtype=np.float64)
    if np.any(np.isfinite(c)):
        lo, hi = float(np.nanmin(c)), float(np.nanmax(c))
    else:
        lo, hi = 0.0, 1.0
    if hi <= lo:
        hi = lo + 1.0
    sm = plt.cm.ScalarMappable(cmap=cmap)
    sm.set_clim(lo, hi)
    cb = fig.colorbar(sm, ax=ax, shrink=0.8, pad=0.05)
    if label:
        cb.set_label(label)
    return cb


def _crop_fields(sl_j, sl_k, *arrays):
    return [np.asarray(a)[sl_j, sl_k] for a in arrays]


# ---------------------------------------------------------------------------
# MATLAB-derived plotting functions
# ---------------------------------------------------------------------------

def draw_slip(parfnm: str, output_dir: Optional[str] = None,
              fault_id: int = 1, nlayer=None, savegif: int = 0,
              fnm_gif: str = "slip.gif", flag_print: int = 0,
              save_dir: str = ".", view=(60, 30), clrmp: str = "jet"):
    """Port of ``draw_slip.m``: 3-D fault surface of cumulative Slip."""
    cfg = load_config(str(parfnm))
    out = _resolve_output_dir(parfnm, output_dir)
    nt = fault_num_time(out, fault_id)
    if nlayer is None:
        layers = [nt]
    elif isinstance(nlayer, (int, np.integer)):
        layers = [int(nlayer)]
    else:
        layers = [int(v) for v in nlayer]
    X, Y, Z = gather_fault_coord(out, fault_id)
    X, Y, Z = X / 1e3, Y / 1e3, Z / 1e3
    sl_j, sl_k = _box_slices(cfg, fault_id, X.shape)
    figs, frames = [], []
    for layer in layers:
        slip, t = gather_fault_1tlay(out, layer, "Slip")
        x1, y1, z1, s1 = _crop_fields(sl_j, sl_k, X, Y, Z, slip)
        fig = plt.figure()
        fig.patch.set_facecolor("white")
        ax = fig.add_subplot(111, projection="3d")
        _surface(ax, x1, y1, z1, s1,
                 title=f"Total slip on fault\nt={t} s",
                 ylabel="Strike Distance (km)", zlabel="z-axis (km)",
                 view=view, cmap=clrmp, clabel="m")
        _add_surface_colorbar(fig, ax, s1, clrmp, "m")
        figs.append(fig)
        if savegif:
            _save_png_to_frame(fig, frames)
        if flag_print:
            os.makedirs(save_dir, exist_ok=True)
            fig.savefig(os.path.join(save_dir, f"slip_{layer:05d}.png"),
                        dpi=100)
    if savegif and frames:
        os.makedirs(save_dir, exist_ok=True)
        frames[0].save(
            os.path.join(save_dir, fnm_gif), save_all=True,
            append_images=frames[1:], duration=500, loop=0,
        )
    return figs


def draw_sliprate(parfnm: str, output_dir: Optional[str] = None,
                  fault_id: int = 1, nlayer=None, savegif: int = 0,
                  fnm_gif: str = "slip_rate.gif", flag_print: int = 0,
                  save_dir: str = ".", view=(60, 30),
                  clrmp: str = "jet"):
    """Port of ``draw_sliprate.m``: sqrt(Vs1^2 + Vs2^2) on the fault."""
    cfg = load_config(str(parfnm))
    out = _resolve_output_dir(parfnm, output_dir)
    nt = fault_num_time(out, fault_id)
    if nlayer is None:
        layers = [nt]
    elif isinstance(nlayer, (int, np.integer)):
        layers = [int(nlayer)]
    else:
        layers = [int(v) for v in nlayer]
    X, Y, Z = gather_fault_coord(out, fault_id)
    X, Y, Z = X / 1e3, Y / 1e3, Z / 1e3
    sl_j, sl_k = _box_slices(cfg, fault_id, X.shape)
    figs, frames = [], []
    for layer in layers:
        vs1, t = gather_fault_1tlay(out, layer, "Vs1")
        vs2, _ = gather_fault_1tlay(out, layer, "Vs2")
        v = np.sqrt(vs1 ** 2 + vs2 ** 2)
        x1, y1, z1, v1 = _crop_fields(sl_j, sl_k, X, Y, Z, v)
        fig = plt.figure()
        fig.patch.set_facecolor("white")
        ax = fig.add_subplot(111, projection="3d")
        _surface(ax, x1, y1, z1, v1,
                 title=f"Total slip rate on fault\nt={t} s",
                 xlabel="Hanging-wall Distance (km)",
                 ylabel="Strike Distance (km)", zlabel="Depth (km)",
                 view=view, cmap=clrmp, clabel="m/s")
        _add_surface_colorbar(fig, ax, v1, clrmp, "m/s")
        figs.append(fig)
        if savegif:
            _save_png_to_frame(fig, frames)
        if flag_print:
            os.makedirs(save_dir, exist_ok=True)
            fig.savefig(os.path.join(save_dir, f"sliprate_{layer:05d}.png"),
                        dpi=100)
    if savegif and frames:
        os.makedirs(save_dir, exist_ok=True)
        frames[0].save(
            os.path.join(save_dir, fnm_gif), save_all=True,
            append_images=frames[1:], duration=500, loop=0,
        )
    return figs


def draw_sliprate_3cmp(parfnm: str, output_dir: Optional[str] = None,
                       fault_id: int = 1, nlayer=None, savegif: int = 0,
                       fnm_gif: str = "slip_rate.gif",
                       flag_print: int = 0, save_dir: str = ".",
                       view=(60, 30), clrmp: str = "jet"):
    """Port of ``draw_sliprate_3cmp.m``: Vs1, Vs2 and total slip rate."""
    cfg = load_config(str(parfnm))
    out = _resolve_output_dir(parfnm, output_dir)
    nt = fault_num_time(out, fault_id)
    if nlayer is None:
        layers = [nt]
    elif isinstance(nlayer, (int, np.integer)):
        layers = [int(nlayer)]
    else:
        layers = [int(v) for v in nlayer]
    X, Y, Z = gather_fault_coord(out, fault_id)
    X, Y, Z = X / 1e3, Y / 1e3, Z / 1e3
    sl_j, sl_k = _box_slices(cfg, fault_id, X.shape)
    figs, frames = [], []
    for layer in layers:
        vs1, t = gather_fault_1tlay(out, layer, "Vs1")
        vs2, _ = gather_fault_1tlay(out, layer, "Vs2")
        v = np.sqrt(vs1 ** 2 + vs2 ** 2)
        data = [vs1, vs2, v]
        titles = [
            f"Stike slip rate\nVs1 t={t} s",
            f"Dip slip rate\nVs2 t={t} s",
            f"Total slip rate\nVs t={t} s",
        ]
        fig = plt.figure(figsize=(18, 6))
        fig.patch.set_facecolor("white")
        for idx, arr in enumerate(data):
            ax = fig.add_subplot(1, 3, idx + 1, projection="3d")
            x1, y1, z1, a1 = _crop_fields(sl_j, sl_k, X, Y, Z, arr)
            _surface(
                ax, x1, y1, z1, a1, title=titles[idx],
                ylabel="Strike Distance (km)",
                zlabel="z-axis (km)" if idx == 2 else "",
                view=view, cmap=clrmp,
            )
            _add_surface_colorbar(fig, ax, a1, clrmp)
        figs.append(fig)
        if savegif:
            _save_png_to_frame(fig, frames)
        if flag_print:
            os.makedirs(save_dir, exist_ok=True)
            fig.savefig(
                os.path.join(save_dir, f"sliprate_3cmp_{layer:05d}.png"),
                dpi=100,
            )
    if savegif and frames:
        os.makedirs(save_dir, exist_ok=True)
        frames[0].save(
            os.path.join(save_dir, fnm_gif), save_all=True,
            append_images=frames[1:], duration=500, loop=0,
        )
    return figs


def _save_png_to_frame(fig, frames):
    import io
    from PIL import Image
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    buf.seek(0)
    frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))


def _bilinear_plane(A: np.ndarray, jv, kv):
    """Bilinear sample of A[j, k] at fractional jv, kv arrays."""
    nj, nk = A.shape
    j = np.clip(np.asarray(jv, dtype=np.float64), 0.0, nj - 1.0)
    k = np.clip(np.asarray(kv, dtype=np.float64), 0.0, nk - 1.0)
    j0 = np.floor(j).astype(int)
    k0 = np.floor(k).astype(int)
    j1 = np.minimum(j0 + 1, nj - 1)
    k1 = np.minimum(k0 + 1, nk - 1)
    fj = j - j0
    fk = k - k0
    return (
        A[j0, k0] * (1 - fj) * (1 - fk)
        + A[j1, k0] * fj * (1 - fk)
        + A[j0, k1] * (1 - fj) * fk
        + A[j1, k1] * fj * fk
    )


def _contour_lines_on_surface(ax, X, Y, Z, T, levels, color="r"):
    """Draw 3-D contour lines of T on the (X,Y,Z) fault surface."""
    T = np.asarray(T, dtype=np.float64)
    if not np.any(np.isfinite(T)):
        return
    fig_tmp, ax_tmp = plt.subplots()
    xk = np.arange(T.shape[1], dtype=np.float64)
    yj = np.arange(T.shape[0], dtype=np.float64)
    try:
        cs = ax_tmp.contour(xk, yj, T, levels=levels)
    except Exception:
        plt.close(fig_tmp)
        return
    segs = [seg for level in cs.allsegs for seg in level]
    plt.close(fig_tmp)
    for seg in segs:
        if seg.shape[0] < 2:
            continue
        xv = seg[:, 0]
        yv = seg[:, 1]
        xl = _bilinear_plane(X, yv, xv)
        yl = _bilinear_plane(Y, yv, xv)
        zl = _bilinear_plane(Z, yv, xv)
        ax.plot(xl, yl, zl, color=color, linewidth=1.0)


def draw_slip_init_t0(parfnm: str, output_dir: Optional[str] = None,
                      fault_id: int = 1, nlayer=None,
                      vec_t: Optional[Sequence[float]] = None,
                      flag_print: int = 0, save_dir: str = ".",
                      view=(60, 30), clrmp: str = "jet"):
    """Port of ``draw_slip_init_t0.m``: Slip1/Slip2 with Init_t0 contours."""
    cfg = load_config(str(parfnm))
    out = _resolve_output_dir(parfnm, output_dir)
    nt = fault_num_time(out, fault_id)
    layer = nt if nlayer is None else int(nlayer)
    if vec_t is None:
        vec_t = np.arange(1, 26, dtype=np.float64)
    X, Y, Z = gather_fault_coord(out, fault_id)
    X, Y, Z = X / 1e3, Y / 1e3, Z / 1e3
    sl_j, sl_k = _box_slices(cfg, fault_id, X.shape)
    Slip1, _ = gather_fault_1tlay(out, layer, "Slip1")
    Slip2, _ = gather_fault_1tlay(out, layer, "Slip2")
    t0 = gather_fault_final(out, fault_id, "Init_t0")
    t1 = np.array(t0, copy=True)
    t1[t1 <= 0.0] = np.nan
    figs = []
    for idx, (slip_arr, title, fnm) in enumerate((
        (Slip1, "tangshan fault\nslip along Strike", "ts-l-strike"),
        (Slip2, "tangshan fault\nslip along Dip", "ts-l-dip"),
    )):
        x1, y1, z1, s1, tc = _crop_fields(
            sl_j, sl_k, X, Y, Z, slip_arr, t1
        )
        fig = plt.figure()
        fig.patch.set_facecolor("white")
        ax = fig.add_subplot(111, projection="3d")
        _surface(
            ax, x1, y1, z1, s1, title=title,
            xlabel="Prep-to-strike (km)",
            ylabel="Strike(N40°E) Distance (km)",
            zlabel="Depth (km)", view=view, cmap=clrmp,
        )
        _contour_lines_on_surface(ax, x1, y1, z1, tc, vec_t)
        _add_surface_colorbar(fig, ax, s1, clrmp)
        figs.append(fig)
        if flag_print:
            os.makedirs(save_dir, exist_ok=True)
            fig.savefig(os.path.join(save_dir, f"{fnm}.png"), dpi=100)
    return figs


def draw_seismo_fault(parfnm: str, output_dir: Optional[str] = None,
                      varnm: str = "Vs1", startid: int = 1,
                      endid: Optional[int] = None, flag_print: int = 0,
                      out_dir: str = ".", fault_id: Optional[int] = None):
    """Port of ``draw_seismo_fault.m`` using the global fault-station file."""
    cfg = load_config(str(parfnm))
    out = _resolve_output_dir(parfnm, output_dir)
    event = cfg.output.event or "fault"
    path = os.path.join(out, f"{event}.fault_stations.nc")
    if not os.path.exists(path):
        cands = sorted(glob.glob(os.path.join(out, "*.fault_stations.nc")))
        if not cands:
            raise FileNotFoundError(
                f"fault station output not found in {out}"
            )
        path = cands[0]
    with Dataset(path, "r") as ds:
        ds.set_auto_mask(False)
        time = np.asarray(ds.variables["time"][:], dtype=np.float64).reshape(-1)
        raw_names = ds.variables["station_name"][:]
        names = [
            row.tobytes().decode("utf-8").rstrip("\x00 ")
            if hasattr(row, "tobytes")
            else bytes(row).decode("utf-8").rstrip("\x00 ")
            for row in raw_names
        ]
        name = _var_name(ds, varnm)
        data = np.asarray(ds.variables[name][:], dtype=np.float64)
        if data.ndim == 1:
            data = data[:, None]
    nsta = data.shape[1]
    if endid is None:
        endid = nsta
    if startid < 1 or endid > nsta or startid > endid:
        raise ValueError(
            f"station range {startid}..{endid} invalid for {nsta} stations"
        )
    seismodata = data[:, startid - 1:endid]
    seismot = np.repeat(time[:, None], seismodata.shape[1], axis=1)
    figs = []
    for col, irec in enumerate(range(startid, endid + 1)):
        fig = plt.figure(figsize=(800 / 72.0, 400 / 72.0))
        ax = fig.add_subplot(111)
        fig.patch.set_facecolor("white")
        ax.plot(seismot[:, col], seismodata[:, col], "b", linewidth=1.0)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(f"Amplitude ({_UNITS.get(name, '')})")
        ax.set_title(f"{varnm} recv No.{irec}")
        if flag_print:
            os.makedirs(out_dir, exist_ok=True)
            fig.savefig(
                os.path.join(out_dir, f"{varnm}_rec_no{irec}.png"), dpi=100
            )
        figs.append(fig)
    return figs, seismodata, seismot


def draw_PG_V_A_D(parfnm: Optional[str] = None,
                  output_dir: Optional[str] = None,
                  varnm: str = "PGVx", flag_km: int = 1,
                  flag_print: int = 0, save_dir: str = ".",
                  output_path: Optional[str] = None, clrmp: str = "jet",
                  scl_daspect=(1, 1, 1), figsize=(500 / 72.0, 500 / 72.0)):
    """Port of ``draw_PG_V_A_D.m``: free-surface PGV/PGA/PGD map."""
    if parfnm is not None:
        cfg = load_config(str(parfnm))
        out = _resolve_output_dir(parfnm, output_dir)
        grid_shape = cfg.grid.shape
    else:
        out = str(output_dir)
        cfg = None
        grid_shape = None
    coord_file = os.path.join(out, "coord_px0_py0_pz0.nc")
    with Dataset(coord_file, "r") as ds:
        ds.set_auto_mask(False)
        x = np.asarray(ds.variables["x"][-1], dtype=np.float64)
        y = np.asarray(ds.variables["y"][-1], dtype=np.float64)
    # Determine global physical shape from coordinate file.
    gnj, gni = x.shape
    combined = np.full((gnj, gni), np.nan, dtype=np.float64)
    files = sorted(glob.glob(os.path.join(out, "PG_V_A_D*.nc")))
    if not files:
        raise FileNotFoundError(f"no PG_V_A_D*.nc files in {out}")
    for fname in files:
        with Dataset(fname, "r") as ds:
            ds.set_auto_mask(False)
            name = _var_name(ds, varnm)
            arr = np.asarray(ds.variables[name][:], dtype=np.float64)
            counts = np.asarray(
                ds.getncattr("count_index_of_physical_points")
            ).reshape(-1)
            gstart = np.asarray(
                ds.getncattr("global_index_of_first_physical_points")
            ).reshape(-1)
            ni, nj = int(counts[0]), int(counts[1])
            gi0, gj0 = int(gstart[0]), int(gstart[1])
            # file dims are (j, i) with 3 ghost rows/cols on each side
            block = arr[3 + gj0:3 + gj0 + nj, 3 + gi0:3 + gi0 + ni]
            combined[gj0:gj0 + nj, gi0:gi0 + ni] = block
    if flag_km:
        xp, yp, unit = x / 1e3, y / 1e3, "km"
    else:
        xp, yp, unit = x, y, "m"
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("white")
    mesh = ax.pcolormesh(xp, yp, combined, shading="auto", cmap=clrmp)
    ax.set_xlabel(f"X axis ({unit})")
    ax.set_ylabel(f"Y axis ({unit})")
    ax.set_title(varnm)
    if scl_daspect is not None:
        try:
            ax.set_aspect(float(scl_daspect[0]) / float(scl_daspect[1]))
        except Exception:
            pass
    fig.colorbar(mesh, ax=ax)
    if flag_print:
        os.makedirs(save_dir, exist_ok=True)
        path = output_path or os.path.join(save_dir, f"{varnm}.png")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fig.savefig(path, dpi=100)
    return fig, ax


def draw_snaps_fault(parfnm: str, output_dir: Optional[str] = None,
                     fault_id: int = 1, var1: str = "Vs1",
                     var2: Optional[str] = None, nlayer=None,
                     savegif: int = 0, fnm_gif: str = "fault_snap.gif",
                     flag_km: int = 1, flag_print: int = 0,
                     save_dir: str = ".", view=(60, 30),
                     clrmp: str = "jet"):
    """Port of ``draw_snaps_fault.m``: 3-D surface of one fault variable."""
    cfg = load_config(str(parfnm))
    del cfg
    out = _resolve_output_dir(parfnm, output_dir)
    nt = fault_num_time(out, fault_id)
    if nlayer is None:
        layers = list(range(1, nt + 1))
    elif isinstance(nlayer, (int, np.integer)):
        layers = [int(nlayer)]
    else:
        layers = [int(v) for v in nlayer]
    X, Y, Z = gather_fault_coord(out, fault_id)
    if flag_km:
        X, Y, Z = X / 1e3, Y / 1e3, Z / 1e3
    figs, frames = [], []
    for layer in layers:
        val, t = gather_fault_1tlay(out, layer, var1)
        fig = plt.figure()
        fig.patch.set_facecolor("white")
        ax = fig.add_subplot(111, projection="3d")
        _surface(
            ax, X, Y, Z, val,
            title=f"tangshan fault \n\n{var1} t={t} s",
            view=view, cmap=clrmp,
        )
        _add_surface_colorbar(fig, ax, val, clrmp)
        figs.append(fig)
        if savegif:
            _save_png_to_frame(fig, frames)
        if flag_print:
            os.makedirs(save_dir, exist_ok=True)
            fig.savefig(
                os.path.join(save_dir, f"{var1}_{layer:05d}.png"), dpi=100
            )
    if savegif and frames:
        os.makedirs(save_dir, exist_ok=True)
        frames[0].save(
            os.path.join(save_dir, fnm_gif), save_all=True,
            append_images=frames[1:], duration=500, loop=0,
        )
    return figs


# ---------------------------------------------------------------------------
# Moment magnitude and source conversion
# ---------------------------------------------------------------------------

def calculateMw(parfnm: Optional[str] = None, output_dir: Optional[str] = None,
                fault_id: int = 1, varnm: str = "Slip",
                dh: Optional[float] = None, geometry_dir: Optional[str] = None,
                geometry_file: Optional[str] = None):
    """Port of ``calculateMw.m``: M0 = sum(mu * Slip * jac * dh^2).

    ``Mw = 2*log10(M0)/3 - 6.06``.  ``dh`` defaults to
    ``grid.fault_interval`` from the configuration (the new geometry stores a
    dimensionless ``jac``); pass ``dh=1`` for the legacy unit-cell formula.
    """
    cfg = None
    if parfnm is not None and os.path.isfile(str(parfnm)):
        cfg = load_config(str(parfnm))
        out = _resolve_output_dir(parfnm, output_dir)
        if geometry_file is None:
            gdir = geometry_dir or cfg.fault.geometry_directory
            cand = os.path.join(gdir, f"fault_coord_{int(fault_id)}.nc")
            if not os.path.exists(cand):
                from pathlib import Path
                cfg_dir = Path(parfnm).resolve().parent
                for base in (cfg_dir, cfg_dir.parent):
                    c2 = base / gdir / f"fault_coord_{int(fault_id)}.nc"
                    if c2.exists():
                        cand = str(c2)
                        break
            geometry_file = cand
    else:
        out = str(output_dir if output_dir is not None else parfnm)
    if geometry_file is None:
        gdir = geometry_dir or "preprocess/fault_plane"
        geometry_file = os.path.join(
            gdir, f"fault_coord_{int(fault_id)}.nc"
        )
    with Dataset(geometry_file, "r") as ds:
        ds.set_auto_mask(False)
        jac = np.asarray(ds.variables["jac"][:], dtype=np.float64).T
    nt = fault_num_time(out, fault_id)
    D, t = gather_fault_1tlay(out, nt, varnm)
    try:
        mu = gather_fault_media(out, fault_id, "mu")
    except (FileNotFoundError, ValueError):
        if cfg is None or str(cfg.medium.input) != "homogeneous":
            raise
        hom = cfg.medium.homogeneous
        mu = np.full(D.shape, float(hom["rho"]) * float(hom["vs"]) ** 2,
                     dtype=np.float64)
    if dh is None:
        if cfg is not None:
            dh = float(cfg.grid.fault_interval)
        else:
            dh = 1.0
    A = jac * float(dh) * float(dh)
    sum_D = float(np.sum(D))
    max_D = float(np.max(D))
    M0 = float(np.sum(mu * D * A))
    Mw = float(2.0 * math.log10(M0) / 3.0 - 6.06) if M0 > 0 else float("-inf")
    print(f"sum_D = {sum_D:g}")
    print(f"max_D = {max_D:g}")
    print(f"M0 = {M0:g}")
    print(f"Mw = {Mw:g}")
    return {"M0": M0, "Mw": Mw, "sum_D": sum_D, "max_D": max_D}


def creat_source_info(parfnm: str, output_dir: Optional[str] = None,
                      fault_id: int = 1, skip_it: int = 3,
                      mat_path: Optional[str] = None):
    """Port of ``creat_source_info.m``: collect rake/rate time history."""
    cfg = load_config(str(parfnm))
    out = _resolve_output_dir(parfnm, output_dir)
    nt = fault_num_time(out, fault_id)
    X, Y, Z = gather_fault_coord(out, fault_id)
    sl_j, sl_k = _box_slices(cfg, fault_id, X.shape)
    npt_j = sl_j.stop - sl_j.start
    npt_k = sl_k.stop - sl_k.start
    num_out_tdim = int(nt // skip_it)
    dyn_rake = np.zeros((npt_j, npt_k, num_out_tdim), dtype=np.float64)
    dyn_rate = np.zeros((npt_j, npt_k, num_out_tdim), dtype=np.float64)
    dyn_tdim = np.zeros((num_out_tdim,), dtype=np.float64)
    it_out = 0
    for it in range(1, nt + 1, int(skip_it)):
        if it_out >= num_out_tdim:
            break
        vs1, t = gather_fault_1tlay(out, it, "Vs1")
        vs2, _ = gather_fault_1tlay(out, it, "Vs2")
        vs1f = vs1[sl_j, sl_k]
        vs2f = vs2[sl_j, sl_k]
        vsabs = np.sqrt(vs1f ** 2 + vs2f ** 2)
        rake = np.degrees(np.arctan2(vs2f, vs1f))
        dyn_rake[:, :, it_out] = rake
        dyn_rate[:, :, it_out] = vsabs
        dyn_tdim[it_out] = t
        it_out += 1
    if it_out < num_out_tdim:
        dyn_rake = dyn_rake[:, :, :it_out]
        dyn_rate = dyn_rate[:, :, :it_out]
        dyn_tdim = dyn_tdim[:it_out]
    t0 = gather_fault_notime(out, "Init_t0", fault_id=fault_id)
    dyn_t0 = t0[sl_j, sl_k]
    if mat_path:
        try:
            from scipy.io import savemat
            savemat(
                mat_path,
                {"dyn_rake": dyn_rake, "dyn_rate": dyn_rate,
                 "dyn_tdim": dyn_tdim, "dyn_t0": dyn_t0},
            )
        except Exception:
            np.savez(
                mat_path, dyn_rake=dyn_rake, dyn_rate=dyn_rate,
                dyn_tdim=dyn_tdim, dyn_t0=dyn_t0,
            )
    return {
        "dyn_rake": dyn_rake, "dyn_rate": dyn_rate,
        "dyn_tdim": dyn_tdim, "dyn_t0": dyn_t0,
    }


def _fmt_g(value):
    if isinstance(value, (int, np.integer)):
        return f"{int(value):d}"
    v = float(value)
    if v == 0.0:
        return "0"
    return f"{v:g}"


def src_export(fnm_ou: str, src: Dict[str, Any]) -> None:
    """Port of ``src_export.m``: write a source model ``.src`` text file."""
    evn = str(src.get("evtnm", "source"))
    nsrc = int(src.get("number_of_source", 0))
    stf_discrete = int(src.get("stf_is_discrete", 1))
    cmp_fi = int(src.get("cmp_fi_mij", 2))
    mech = int(src.get("mechansim_type", 1))
    loc_coord = int(src.get("loc_coord_type", 1))
    loc_3d = int(src.get("loc_3dim", 1))
    lines = [evn, str(nsrc)]
    if stf_discrete == 0:
        lines.append(
            f"0 {_fmt_g(src.get('stf_time_length', 0.0))}"
        )
    else:
        lines.append(
            f"1 {_fmt_g(src.get('stf_dt', 0.0))} "
            f"{int(src.get('stf_nt', 1))}"
        )
    lines.append(f"{cmp_fi} {mech}")
    lines.append(f"{loc_coord} {loc_3d}")
    xc = src.get("x_coord", [])
    yc = src.get("y_coord", [])
    zc = src.get("z_coord", [])
    for i in range(nsrc):
        lines.append(
            f"{_fmt_g(xc[i])} {_fmt_g(yc[i])} {_fmt_g(zc[i])}"
        )
    t0 = src.get("t_start", [])
    if stf_discrete == 0:
        names = src.get("stf_name", [])
        coefs = src.get("stf_coefs", np.zeros((10, nsrc)))
        for i in range(nsrc):
            nm = names[i] if i < len(names) else ""
            coef = np.asarray(coefs)[:, i] if np.ndim(coefs) == 2 else coefs
            row = f"{_fmt_g(t0[i])} {nm} " + " ".join(
                _fmt_g(v) for v in coef
            )
            if cmp_fi != 2:
                row += " " + " ".join(
                    _fmt_g(src[k][0, i]) for k in ("Fx", "Fy", "Fz")
                )
            if cmp_fi >= 2:
                if mech == 0:
                    keys = ("Mxx", "Myy", "Mzz", "Myz", "Mxz", "Mxy")
                else:
                    keys = ("strike", "dip", "rake", "mu", "D", "A")
                row += " " + " ".join(
                    _fmt_g(src[k][0, i]) for k in keys
                )
            lines.append(row)
    else:
        nt = int(src.get("stf_nt", 1))
        for i in range(nsrc):
            lines.append(_fmt_g(t0[i]))
            for it in range(nt):
                fields = []
                if cmp_fi != 2:
                    fields.extend(
                        _fmt_g(src[k][it, i]) for k in ("Fx", "Fy", "Fz")
                    )
                if cmp_fi >= 2:
                    if mech == 0:
                        keys = ("Mxx", "Myy", "Mzz", "Myz", "Mxz", "Mxy")
                    else:
                        keys = ("strike", "dip", "rake", "mu", "D", "A")
                    fields.extend(
                        _fmt_g(src[k][it, i]) for k in keys
                    )
                lines.append(" ".join(fields))
    parent = os.path.dirname(fnm_ou)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(fnm_ou, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def _parse_src(text_path: str):
    with open(text_path, "r", encoding="utf-8") as fh:
        raw = [line.strip() for line in fh if line.strip() != ""]
    src = {}
    src["evtnm"] = raw[0]
    nsrc = int(raw[1])
    src["number_of_source"] = nsrc
    flags = raw[2].split()
    src["stf_is_discrete"] = int(flags[0])
    if int(flags[0]) == 0:
        src["stf_time_length"] = float(flags[1])
        src["stf_dt"] = 0.0
        src["stf_nt"] = 1
    else:
        src["stf_dt"] = float(flags[1])
        src["stf_nt"] = int(flags[2])
        src["stf_time_length"] = 0.0
    cm = raw[3].split()
    src["cmp_fi_mij"], src["mechansim_type"] = int(cm[0]), int(cm[1])
    lc = raw[4].split()
    src["loc_coord_type"], src["loc_3dim"] = int(lc[0]), int(lc[1])
    pos = 5
    x = np.zeros(nsrc); y = np.zeros(nsrc); z = np.zeros(nsrc)
    for i in range(nsrc):
        vals = raw[pos].split(); pos += 1
        x[i], y[i], z[i] = map(float, vals[:3])
    src["x_coord"], src["y_coord"], src["z_coord"] = x, y, z
    t0 = np.zeros(nsrc)
    nt = int(src["stf_nt"])
    src["t_start"] = t0
    if int(src["cmp_fi_mij"]) != 2:
        for key in ("Fx", "Fy", "Fz"):
            src[key] = np.zeros((max(nt, 1), nsrc))
    if int(src["cmp_fi_mij"]) >= 2:
        keys = ("Mxx", "Myy", "Mzz", "Myz", "Mxz", "Mxy") \
            if int(src["mechansim_type"]) == 0 else \
            ("strike", "dip", "rake", "mu", "D", "A")
        for key in keys:
            src[key] = np.zeros((max(nt, 1), nsrc))
    if int(src["stf_is_discrete"]) == 1:
        for i in range(nsrc):
            t0[i] = float(raw[pos]); pos += 1
            for it in range(nt):
                vals = list(map(float, raw[pos].split())); pos += 1
                kpos = 0
                if int(src["cmp_fi_mij"]) != 2:
                    for key in ("Fx", "Fy", "Fz"):
                        src[key][it, i] = vals[kpos]; kpos += 1
                if int(src["cmp_fi_mij"]) >= 2:
                    keys = ("Mxx", "Myy", "Mzz", "Myz", "Mxz", "Mxy") \
                        if int(src["mechansim_type"]) == 0 else \
                        ("strike", "dip", "rake", "mu", "D", "A")
                    for key in keys:
                        src[key][it, i] = vals[kpos]; kpos += 1
    return src


def convsrc_latlon2cart(src_in: str, src_out: str,
                        parfnm: Optional[str] = None,
                        fault_config: Optional[str] = None,
                        ref_lat0: Optional[float] = None,
                        ref_lon0: Optional[float] = None):
    """Port of ``convsrc_latlon2cart.m``: local cartesian source export."""
    if fault_config is None:
        fault_config = "preprocess/prep_fault/tangshan_config.json"
    import json
    import sys
    from pathlib import Path
    repo = Path(__file__).resolve().parent.parent
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from preprocess.prep_fault.gen_fault_tangshan import (
        _read_strike_trace, _resolve_path, utm_forward,
    )
    cfg = json.load(open(fault_config, "r", encoding="utf-8")) \
        if fault_config else {}
    strike_file = cfg.get("surface", {}).get(
        "strike_file",
        "preprocess/prep_fault/data/tangshan_strike_reverse.txt",
    )
    lon, lat = _read_strike_trace(_resolve_path(strike_file))
    if ref_lat0 is None:
        ref_lat0 = float(lat[0])
    if ref_lon0 is None:
        ref_lon0 = float(lon[0])
    zone = int(math.floor((ref_lon0 + 180.0) / 6.0)) + 1
    ellipsoid = str(cfg.get("surface", {}).get(
        "utm_ellipsoid", "bessel1841"
    ))
    utmx0, utmy0 = utm_forward(
        np.asarray([ref_lat0]), np.asarray([ref_lon0]), zone, ellipsoid
    )
    ref_utmx0, ref_utmy0 = float(utmx0[0]), float(utmy0[0])
    src = _parse_src(src_in)
    ft_lon = np.asarray(src["x_coord"], dtype=np.float64)
    ft_lat = np.asarray(src["y_coord"], dtype=np.float64)
    fx, fy = utm_forward(ft_lat, ft_lon, zone, ellipsoid)
    src["x_coord"] = fx - ref_utmx0
    src["y_coord"] = fy - ref_utmy0
    src_export(src_out, src)
    return src
