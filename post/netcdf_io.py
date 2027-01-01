"""NetCDF readers for 3-D coordinate, metric, medium, snapshot and station output.

All 3-D volume variables have dimensions ``(k, j, i)`` (x fastest); snapshot
files add a leading ``time`` dimension (``time, k, j, i``).  ``subs/subc/subt``
arguments are one-based starts, counts (``-1`` selects all remaining samples)
and strides in ``(i, j, k)`` order, matching the configuration axis order.
"""

from __future__ import annotations

import os
from typing import Tuple

import torch
from netCDF4 import Dataset

from cgfd3d.config import load_config
from ._shared import axis_slice, event_name


def _open_check(fname: str, func_name: str) -> Dataset:
    if not os.path.exists(fname):
        raise FileNotFoundError(f"{func_name}: file {fname} does not exist")
    ds = Dataset(fname, "r")
    ds.set_auto_mask(False)
    return ds


def open_netcdf(fname: str, func_name: str) -> Dataset:
    """Open an existing NetCDF file with a consistent missing-file error."""
    return _open_check(fname, func_name)


def _dims_ijk(ds: Dataset) -> Tuple[int, int, int]:
    return (
        len(ds.dimensions["i"]),
        len(ds.dimensions["j"]),
        len(ds.dimensions["k"]),
    )


def _read_volume(ds: Dataset, varnm: str, subs, subc, subt, func_name: str):
    ni, nj, nk = _dims_ijk(ds)
    si, ni_sel = _axis_i(ni, subs[0], subc[0], subt[0])
    sj, nj_sel = _axis_i(nj, subs[1], subc[1], subt[1])
    sk, nk_sel = _axis_i(nk, subs[2], subc[2], subt[2])
    if varnm not in ds.variables:
        raise ValueError(
            f"{func_name}: variable {varnm!r} not found; available: "
            + ", ".join(sorted(ds.variables))
        )
    value = ds.variables[varnm][sk, sj, si]
    return torch.as_tensor(value, dtype=torch.float32), (nk_sel, nj_sel, ni_sel)


def _axis_i(length: int, sub: int, cnt: int, step: int):
    return axis_slice(length, sub, cnt, step, "i/j/k")


def gather_coord(output_dir: str, subs=(1, 1, 1), subc=(-1, -1, -1),
                 subt=(1, 1, 1)):
    """Read x, y, z coordinate sub-volumes of shape ``(kc, jc, ic)``."""
    fname = os.path.join(output_dir, "coord_px0_py0_pz0.nc")
    with _open_check(fname, "gather_coord") as ds:
        x, shape = _read_volume(ds, "x", subs, subc, subt, "gather_coord")
        y, _ = _read_volume(ds, "y", subs, subc, subt, "gather_coord")
        z, _ = _read_volume(ds, "z", subs, subc, subt, "gather_coord")
    return x, y, z


def gather_metric(output_dir: str, varnm: str, subs=(1, 1, 1),
                  subc=(-1, -1, -1), subt=(1, 1, 1)):
    """Read a metric component from ``metric_px0_py0_pz0.nc``."""
    fname = os.path.join(output_dir, "metric_px0_py0_pz0.nc")
    with _open_check(fname, "gather_metric") as ds:
        value, _ = _read_volume(
            ds, varnm, subs, subc, subt, "gather_metric"
        )
    return value


def gather_media(output_dir: str, varnm: str, subs=(1, 1, 1),
                 subc=(-1, -1, -1), subt=(1, 1, 1)):
    """Read a medium component from ``media_px0_py0_pz0.nc``."""
    fname = os.path.join(output_dir, "media_px0_py0_pz0.nc")
    with _open_check(fname, "gather_media") as ds:
        value, _ = _read_volume(
            ds, varnm, subs, subc, subt, "gather_media"
        )
    return value


def gather_snap(parfnm: str, output_dir: str, nlayer: int, varnm: str,
                subs=(1, 1, 1), subc=(-1, -1, -1), subt=(1, 1, 1),
                snap_id: int = 1):
    """Read one snapshot frame, returning ``(v, t)`` with ``v`` shape ``(k,j,i)``.

    Stored layers ``1..N`` are post-step frames starting at ``t0 + dt``; layer
    ``0`` returns zeros at ``t0``.
    """
    cfg = load_config(parfnm)
    if snap_id < 1 or snap_id > len(cfg.snapshots):
        raise ValueError(
            f"snapshot id {snap_id} out of range 1..{len(cfg.snapshots)}"
        )
    snap = cfg.snapshots[snap_id - 1]
    snap_name = snap.name or "volume_vel"
    fname = os.path.join(output_dir, f"{snap_name}.nc")
    if not os.path.exists(fname):
        raise FileNotFoundError(f"gather_snap: file {fname} does not exist")
    with Dataset(fname, "r") as ds:
        ds.set_auto_mask(False)
        ni = len(ds.dimensions["i"])
        nj = len(ds.dimensions["j"])
        nk = len(ds.dimensions["k"])
        si, ni_sel = _axis_i(ni, subs[0], subc[0], subt[0])
        sj, nj_sel = _axis_i(nj, subs[1], subc[1], subt[1])
        sk, nk_sel = _axis_i(nk, subs[2], subc[2], subt[2])
        if nlayer < 0:
            raise ValueError(f"snapshot layer must be >= 0, got {nlayer}")
        if nlayer == 0:
            t = float(cfg.time.start)
            return (
                torch.zeros((nk_sel, nj_sel, ni_sel), dtype=torch.float32),
                t,
            )
        ntime = len(ds.dimensions["time"])
        if nlayer - 1 >= ntime:
            raise ValueError(
                f"{nlayer}th layer is beyond current time dim ({ntime}) in "
                f"{fname}"
            )
        if varnm not in ds.variables:
            raise ValueError(
                f"gather_snap: variable {varnm!r} not found in {fname}; "
                "available: " + ", ".join(sorted(ds.variables))
            )
        v = torch.as_tensor(
            ds.variables[varnm][nlayer - 1, sk, sj, si],
            dtype=torch.float32,
        )
        t = float(ds.variables["time"][nlayer - 1])
    return v, t


def gather_slice(parfnm: str, output_dir: str, nlayer: int, varnm: str,
                 axis: str, index: int, snap_id: int = 1):
    """Extract a physical-index slice from a snapshot volume.

    ``axis`` is ``"x"``, ``"y"`` or ``"z"`` and ``index`` is the 0-based
    global grid index along that axis.  Returns ``(v, c1, c2, t)`` where
    ``c1, c2`` are the in-plane physical coordinates using the plotting
    convention: x-slice -> (y, z), y-slice -> (x, z), z-slice ->
    (x, y).
    """
    cfg = load_config(parfnm)
    if snap_id < 1 or snap_id > len(cfg.snapshots):
        raise ValueError(
            f"snapshot id {snap_id} out of range 1..{len(cfg.snapshots)}"
        )
    snap = cfg.snapshots[snap_id - 1]
    axis = str(axis).lower()
    if axis not in ("x", "y", "z"):
        raise ValueError(f"axis must be 'x', 'y' or 'z', got {axis!r}")
    if nlayer < 0:
        raise ValueError(f"snapshot layer must be >= 0, got {nlayer}")
    start = snap.start
    count = snap.count
    inc = snap.increment
    glob = [
        [start[d] + n * inc[d] for n in range(count[d])]
        for d in range(3)
    ]
    axis_pos = {"x": 0, "y": 1, "z": 2}[axis]
    if index not in glob[axis_pos]:
        raise ValueError(
            f"index {index} is not part of snapshot {snap_id} along {axis}"
        )
    plane_pos = glob[axis_pos].index(index)
    fname = os.path.join(output_dir, f"{snap.name or 'volume_vel'}.nc")
    coord_name = os.path.join(output_dir, "coord_px0_py0_pz0.nc")
    with Dataset(fname, "r") as ds, Dataset(coord_name, "r") as cds:
        ds.set_auto_mask(False)
        cds.set_auto_mask(False)
        ntime = len(ds.dimensions["time"])
        if nlayer == 0:
            t = float(cfg.time.start)
            v_full = None
            v_shape = (
                len(glob[2]), len(glob[1]), len(glob[0])
            )
        else:
            if nlayer - 1 >= ntime:
                raise ValueError(
                    f"{nlayer}th layer is beyond current time dim ({ntime}) "
                    f"in {fname}"
                )
            if varnm not in ds.variables:
                raise ValueError(
                    f"gather_slice: variable {varnm!r} not found in {fname}"
                )
            v_full = torch.as_tensor(
                ds.variables[varnm][nlayer - 1], dtype=torch.float32
            )
            t = float(ds.variables["time"][nlayer - 1])
            v_shape = tuple(v_full.shape)
        ik = torch.tensor(glob[2], dtype=torch.long)
        jj = torch.tensor(glob[1], dtype=torch.long)
        ii = torch.tensor(glob[0], dtype=torch.long)
        if v_full is not None:
            sub = v_full.index_select(0, ik).index_select(1, jj)
            sub = sub.index_select(2, ii)
        else:
            sub = None
        def coord(name):
            arr = torch.as_tensor(cds.variables[name][:], dtype=torch.float32)
            arr = arr.index_select(0, ik).index_select(1, jj)
            return arr.index_select(2, ii)
        x = coord("x")
        y = coord("y")
        z = coord("z")
        if axis == "x":
            v = sub[:, :, plane_pos] if sub is not None else torch.zeros(
                (v_shape[0], v_shape[1]), dtype=torch.float32
            )
            c1 = y[:, :, plane_pos]
            c2 = z[:, :, plane_pos]
        elif axis == "y":
            v = sub[:, plane_pos, :] if sub is not None else torch.zeros(
                (v_shape[0], v_shape[2]), dtype=torch.float32
            )
            c1 = x[:, plane_pos, :]
            c2 = z[:, plane_pos, :]
        else:
            v = sub[plane_pos, :, :] if sub is not None else torch.zeros(
                (v_shape[1], v_shape[2]), dtype=torch.float32
            )
            c1 = x[plane_pos, :, :]
            c2 = y[plane_pos, :, :]
    return v.contiguous(), c1.contiguous(), c2.contiguous(), t


def gather_pgvad(output_dir: str, varnm: str = "PGV", px: int = 0,
                 py: int = 0, pz: int = 0, physical_only: bool = True):
    """Read a 2-D PGV/PGA/PGD variable from ``PG_V_A_D_px*_py*_pz*.nc``.

    When ``physical_only`` is true the three ghost rows/columns on each side
    are removed using the global start/count attributes.
    """
    fname = os.path.join(
        output_dir, f"PG_V_A_D_px{int(px)}_py{int(py)}_pz{int(pz)}.nc"
    )
    with _open_check(fname, "gather_pgvad") as ds:
        if varnm not in ds.variables:
            raise ValueError(
                f"gather_pgvad: variable {varnm!r} not found in {fname}"
            )
        arr = torch.as_tensor(ds.variables[varnm][:], dtype=torch.float32)
        if not physical_only:
            return arr
        gstart = list(ds.getncattr("global_index_of_first_physical_points"))
        counts = list(ds.getncattr("count_index_of_physical_points"))
        ni, nj = int(counts[0]), int(counts[1])
        gi0, gj0 = int(gstart[0]), int(gstart[1])
        return arr[
            3 + gj0:3 + gj0 + nj, 3 + gi0:3 + gi0 + ni
        ].contiguous()


# ---------------------------------------------------------------------------
# Dynamic-fault output readers
# ---------------------------------------------------------------------------

_FAULT_TIME_VARS = (
    "Tn", "Ts1", "Ts2", "Vs", "Vs1", "Vs2",
    "Slip", "Slip1", "Slip2",
)
_FAULT_FINAL_VARS = ("Peak_vs", "Init_t0")


def _fault_roles(dims):
    roles = {}
    for pos, raw in enumerate(dims):
        name = str(raw).strip().lower()
        if name.startswith("time") or name == "nt":
            roles["time"] = pos
        elif name in ("k", "nk", "nz", "z"):
            roles["k"] = pos
        elif name in ("j", "nj", "ny", "y"):
            roles["j"] = pos
    return roles


def _fault_plane_array(var, varnm: str, fname: str):
    dims = tuple(str(d) for d in var.dimensions)
    roles = _fault_roles(dims)
    if "k" not in roles or "j" not in roles:
        raise ValueError(
            f"gather_fault: variable {varnm!r} in {fname} has dims {dims}; "
            "expected (k, j)"
        )
    raw = torch.as_tensor(var[:], dtype=torch.float32)
    if raw.ndim != 2:
        raise ValueError(
            f"gather_fault: variable {varnm!r} in {fname} must be 2-D, "
            f"got shape {tuple(raw.shape)}"
        )
    perm = (roles["k"], roles["j"])
    if perm != (0, 1):
        raw = raw.permute(*perm)
    return raw.contiguous()


def _fault_time_array(var, varnm: str, fname: str, ntime: int):
    dims = tuple(str(d) for d in var.dimensions)
    roles = _fault_roles(dims)
    if any(r not in roles for r in ("time", "k", "j")):
        raise ValueError(
            f"gather_fault: variable {varnm!r} in {fname} has dims {dims}; "
            "expected (time, k, j)"
        )
    raw = torch.as_tensor(var[:], dtype=torch.float32)
    if raw.ndim != 3 or int(raw.shape[roles["time"]]) != int(ntime):
        raise ValueError(
            f"gather_fault: variable {varnm!r} in {fname} has shape "
            f"{tuple(raw.shape)}, inconsistent with time length {ntime}"
        )
    perm = (roles["time"], roles["k"], roles["j"])
    if perm != (0, 1, 2):
        raw = raw.permute(*perm)
    return raw.contiguous()


def gather_fault(parfnm: str, output_dir: str, fault_id: int, varnm: str,
                 nlayer=None, subs=(1, 1, 1), subc=(-1, -1, -1),
                 subt=(1, 1, 1)):
    """Read a fault-plane output variable from ``fault_i<id>_px0_py0_pz0.nc``.

    Fault files have dimensions ``(time, k, j)`` (``k`` upward, ``j`` along
    strike) with one frame every ``fault.io_skip`` steps.  With
    ``nlayer=None`` the full time series is returned as ``(data, time)`` with
    ``data`` shaped ``(nt, k, j)`` and ``time`` shaped ``(nt,)``.  With an
    integer ``nlayer >= 1`` one 1-based frame is selected and returned as
    ``(data, t)`` with ``data`` shaped ``(k, j)`` and scalar ``t``.  All
    times are read from the file's ``time`` variable.

    ``Peak_vs`` and ``Init_t0`` are 2-D ``(k, j)`` variables; use
    :func:`gather_fault_final` for them.
    """
    del parfnm
    fault_id = int(fault_id)
    if fault_id < 1:
        raise ValueError(f"fault_id must be >= 1, got {fault_id}")
    fname = os.path.join(
        output_dir, f"fault_i{fault_id}_px0_py0_pz0.nc"
    )
    with _open_check(fname, "gather_fault") as ds:
        if varnm not in ds.variables:
            raise ValueError(
                f"gather_fault: variable {varnm!r} not found in {fname}; "
                "available: " + ", ".join(sorted(ds.variables))
            )
        if varnm in _FAULT_FINAL_VARS:
            raise ValueError(
                f"gather_fault: {varnm!r} is time-independent; use "
                "gather_fault_final()"
            )
        if "time" not in ds.variables:
            raise ValueError(f"gather_fault: {fname} has no 'time' variable")
        time = torch.as_tensor(ds.variables["time"][:], dtype=torch.float32)
        time = time.reshape(-1)
        var = ds.variables[varnm]
        dims = tuple(str(d) for d in var.dimensions)
        if len(dims) == 2:
            data = _fault_plane_array(var, varnm, fname)
            if nlayer is None:
                return data, time
            return data, float(time[nlayer - 1])
        data = _fault_time_array(var, varnm, fname, len(time))
    if nlayer is None:
        return data, time
    layer = int(nlayer)
    if layer < 1 or layer > int(time.numel()):
        raise ValueError(
            f"gather_fault: layer {layer} out of range 1..{time.numel()}"
        )
    # Apply spatial subsampling only after orientation to (time, k, j).
    sl_k, _ = axis_slice(data.shape[1], subs[2], subc[2], subt[2], "k/j")
    sl_j, _ = axis_slice(data.shape[2], subs[1], subc[1], subt[1], "k/j")
    if int(subs[0]) != 1 or int(subc[0]) != -1 or int(subt[0]) != 1:
        raise ValueError("gather_fault: i subsampling is not applicable")
    return (
        data[layer - 1, sl_k, sl_j].contiguous(),
        float(time[layer - 1]),
    )


def gather_fault_final(parfnm: str, output_dir: str, fault_id: int = 1,
                       subs=(1, 1, 1), subc=(-1, -1, -1),
                       subt=(1, 1, 1)):
    """Read final ``Peak_vs`` and ``Init_t0`` fields as ``(Peak_vs, Init_t0)``."""
    del parfnm
    fault_id = int(fault_id)
    if fault_id < 1:
        raise ValueError(f"fault_id must be >= 1, got {fault_id}")
    fname = os.path.join(
        output_dir, f"fault_i{fault_id}_px0_py0_pz0.nc"
    )
    out = []
    with _open_check(fname, "gather_fault_final") as ds:
        for name in _FAULT_FINAL_VARS:
            if name not in ds.variables:
                raise ValueError(
                    f"gather_fault_final: variable {name!r} not found in "
                    f"{fname}"
                )
            arr = _fault_plane_array(ds.variables[name], name, fname)
            sl_k, _ = axis_slice(arr.shape[0], subs[2], subc[2], subt[2],
                                 "k/j")
            sl_j, _ = axis_slice(arr.shape[1], subs[1], subc[1], subt[1],
                                 "k/j")
            if int(subs[0]) != 1 or int(subc[0]) != -1 or int(subt[0]) != 1:
                raise ValueError(
                    "gather_fault_final: i subsampling is not applicable"
                )
            out.append(arr[sl_k, sl_j].contiguous())
    return out[0], out[1]


def gather_fault_coord(parfnm: str, fault_id: int):
    """Read ``fault_coord_<id>.nc`` as a dict of plane arrays.

    Returns keys ``x``, ``y``, ``z``, ``jac`` with shape ``(nk, nj)`` and
    ``vec_n``, ``vec_m``, ``vec_l`` with shape ``(3, nk, nj)``.
    """
    cfg = load_config(parfnm)
    if cfg.fault is None:
        raise ValueError(
            f"gather_fault_coord: configuration {parfnm} has no fault section"
        )
    if not cfg.fault.geometry_directory:
        raise ValueError(
            "gather_fault_coord: fault.geometry_directory is empty"
        )
    fault_id = int(fault_id)
    if fault_id < 1:
        raise ValueError(f"fault_id must be >= 1, got {fault_id}")
    geom_dir = cfg.fault.geometry_directory
    fname = os.path.join(geom_dir, f"fault_coord_{fault_id}.nc")
    if not os.path.exists(fname):
        # Resolve paths written relative to the repository root when the
        # caller runs from another working directory.
        from pathlib import Path

        cfg_dir = Path(parfnm).resolve().parent
        for base in (cfg_dir, cfg_dir.parent):
            cand = base / geom_dir / f"fault_coord_{fault_id}.nc"
            if cand.exists():
                fname = str(cand)
                break
    gnj = int(cfg.grid.shape[1])
    gnk = int(cfg.grid.shape[2])
    from cgfd3d.io.fault import read_fault_geometry

    geo = read_fault_geometry(fname, gnj, gnk)
    missing = [
        name for name in (
            "x", "y", "z", "vec_n", "vec_m", "vec_l", "jac"
        ) if name not in geo
    ]
    if missing:
        raise ValueError(
            f"fault geometry {fname} missing variable(s): "
            + ", ".join(missing)
        )
    return {
        name: geo[name].contiguous()
        for name in ("x", "y", "z", "vec_n", "vec_m", "vec_l", "jac")
    }


def gather_fault_stations(parfnm: str, output_dir: str):
    """Read ``<event>.fault_stations.nc`` and return a dictionary of arrays.

    The returned dictionary contains ``time`` (nt,), ``station_name`` (list
    of names), ``x``, ``y``, ``z``, ``fault`` (nstation,) and every fault
    component ``Tn``, ``Ts1``, ``Ts2``, ``Vs``, ``Vs1``, ``Vs2``,
    ``Slip``, ``Slip1``, ``Slip2`` with shape ``(nt, nstation)``.
    """
    cfg = load_config(parfnm)
    if cfg.source_file:
        event = event_name(cfg.source_file)
    else:
        event = cfg.output.event or "fault"
    fname = os.path.join(output_dir, f"{event}.fault_stations.nc")
    with _open_check(fname, "gather_fault_stations") as ds:
        # Fault-station files use the event name in output.event only when a
        # source event is absent; if the configured name does not exist, try
        # any single *.fault_stations.nc in the directory as a fallback.
        if "time" not in ds.variables:
            raise ValueError(
                f"gather_fault_stations: {fname} has no 'time' variable"
            )
        names = []
        if "station_name" in ds.variables:
            raw_names = ds.variables["station_name"][:]
            names = [
                row.tobytes().decode("utf-8").rstrip("\x00 ")
                if hasattr(row, "tobytes")
                else bytes(row).decode("utf-8").rstrip("\x00 ")
                for row in raw_names
            ]
        out = {
            "time": torch.as_tensor(
                ds.variables["time"][:], dtype=torch.float32
            ).reshape(-1),
            "station_name": names,
        }
        for name in ("x", "y", "z", "fault"):
            if name in ds.variables:
                out[name] = torch.as_tensor(
                    ds.variables[name][:], dtype=torch.float32
                ).reshape(-1)
        for name in _FAULT_TIME_VARS:
            if name in ds.variables:
                raw = torch.as_tensor(
                    ds.variables[name][:], dtype=torch.float32
                )
                if raw.ndim == 2 and raw.shape[0] != out["time"].numel() \
                        and raw.shape[1] == out["time"].numel():
                    raw = raw.t()
                out[name] = raw.contiguous()
    return out


def gather_pgvad(output_dir: str, varnm: str = "PGV", px: int = 0,
                 py: int = 0, pz: int = 0, physical_only: bool = True,
                 return_coords: bool = False):
    """Read a 2-D PGV/PGA/PGD variable from ``PG_V_A_D_px*_py*_pz*.nc``.

    When ``physical_only`` is true the three ghost rows/columns on each side
    are removed using the global start/count attributes.  When
    ``return_coords`` is true, the free-surface ``x``, ``y`` coordinate
    arrays with shape ``(nj, ni)`` are also returned as ``(arr, x, y)``;
    these come from the top physical plane of ``coord_px0_py0_pz0.nc``.
    """
    fname = os.path.join(
        output_dir, f"PG_V_A_D_px{int(px)}_py{int(py)}_pz{int(pz)}.nc"
    )
    with _open_check(fname, "gather_pgvad") as ds:
        if varnm not in ds.variables:
            raise ValueError(
                f"gather_pgvad: variable {varnm!r} not found in {fname}"
            )
        arr = torch.as_tensor(ds.variables[varnm][:], dtype=torch.float32)
        if not physical_only:
            if return_coords:
                raise ValueError(
                    "gather_pgvad: return_coords requires physical_only=True"
                )
            return arr
        gstart = list(ds.getncattr("global_index_of_first_physical_points"))
        counts = list(ds.getncattr("count_index_of_physical_points"))
        ni, nj = int(counts[0]), int(counts[1])
        gi0, gj0 = int(gstart[0]), int(gstart[1])
        arr = arr[
            3 + gj0:3 + gj0 + nj, 3 + gi0:3 + gi0 + ni
        ].contiguous()
    if not return_coords:
        return arr
    coord_name = os.path.join(output_dir, "coord_px0_py0_pz0.nc")
    with _open_check(coord_name, "gather_pgvad") as cds:
        x = torch.as_tensor(cds.variables["x"][-1], dtype=torch.float32)
        y = torch.as_tensor(cds.variables["y"][-1], dtype=torch.float32)
    # Match the physical plane window described by the PGVAD attributes.
    x = x[gj0:gj0 + nj, gi0:gi0 + ni].contiguous()
    y = y[gj0:gj0 + nj, gi0:gi0 + ni].contiguous()
    return arr, x, y
