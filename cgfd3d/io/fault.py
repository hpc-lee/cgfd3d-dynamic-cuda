"""NetCDF readers for dynamic-fault geometry and initial-stress files."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
from netCDF4 import Dataset


def _read_ds(ds: Dataset) -> None:
    ds.set_auto_mask(False)


def _axis_is_k(dim_name: str) -> bool:
    name = str(dim_name).strip().lower()
    return name in ("k", "nk", "nz", "z")


def _axis_is_j(dim_name: str) -> bool:
    name = str(dim_name).strip().lower()
    return name in ("j", "nj", "ny", "y")


def _orient_2d(var, global_nk: int, global_nj: int, name: str,
               path: str) -> torch.Tensor:
    raw = torch.as_tensor(var[:], dtype=torch.float32)
    if raw.ndim != 2:
        raise ValueError(
            f"fault file {path}: variable {name!r} must be 2D, got shape "
            f"{tuple(raw.shape)}"
        )
    dims = tuple(str(d) for d in var.dimensions)
    if raw.shape == (global_nk, global_nj):
        out = raw
    elif raw.shape == (global_nj, global_nk):
        out = raw.t()
    elif len(dims) == 2 and _axis_is_k(dims[0]) and _axis_is_j(dims[1]):
        out = raw
    elif len(dims) == 2 and _axis_is_j(dims[0]) and _axis_is_k(dims[1]):
        out = raw.t()
    else:
        if len(dims) == 2:
            if raw.shape[0] == global_nk:
                out = raw
            elif raw.shape[0] == global_nj:
                out = raw.t()
            else:
                raise ValueError(
                    f"fault file {path}: variable {name!r} shape "
                    f"{tuple(raw.shape)} does not match (nk, nj)="
                    f"({global_nk}, {global_nj})"
                )
        else:
            raise ValueError(
                f"fault file {path}: variable {name!r} shape "
                f"{tuple(raw.shape)} does not match (nk, nj)="
                f"({global_nk}, {global_nj})"
            )
    if out.shape != (global_nk, global_nj):
        raise ValueError(
            f"fault file {path}: variable {name!r} shape "
            f"{tuple(out.shape)} does not match (nk, nj)="
            f"({global_nk}, {global_nj})"
        )
    return out.contiguous()


def _orient_3plane(var, global_nk: int, global_nj: int, name: str,
                   path: str) -> torch.Tensor:
    raw = torch.as_tensor(var[:], dtype=torch.float32)
    if raw.ndim != 3:
        raise ValueError(
            f"fault file {path}: variable {name!r} must be 3D, got shape "
            f"{tuple(raw.shape)}"
        )
    dims = tuple(str(d) for d in var.dimensions)
    # Stored as (3, k, j) or (k, j, 3).
    if raw.shape == (3, global_nk, global_nj):
        out = raw
    elif raw.shape == (global_nk, global_nj, 3):
        out = raw.permute(2, 0, 1)
    elif len(dims) == 3 and _axis_is_k(dims[0]) and _axis_is_j(dims[1]):
        if raw.shape[2] != 3:
            raise ValueError(
                f"fault file {path}: variable {name!r} last dimension "
                f"must be 3, got {raw.shape[2]}"
            )
        out = raw.permute(2, 0, 1)
    else:
        # Fallback by shape.
        if raw.shape[0] == 3:
            out = raw
        elif raw.shape[2] == 3:
            out = raw.permute(2, 0, 1)
        else:
            raise ValueError(
                f"fault file {path}: variable {name!r} shape "
                f"{tuple(raw.shape)} cannot be oriented as (3, nk, nj)"
            )
    if out.shape != (3, global_nk, global_nj):
        raise ValueError(
            f"fault file {path}: variable {name!r} shape "
            f"{tuple(out.shape)} does not match (3, nk, nj)="
            f"(3, {global_nk}, {global_nj})"
        )
    return out.contiguous()


def read_fault_geometry(path: str, global_nj: int,
                        global_nk: int) -> Dict[str, torch.Tensor]:
    """Read one ``fault_coord_<id>.nc`` file.

    Returns ``x``, ``y``, ``z`` with shape ``(nk, nj)`` and optional
    ``vec_n``/``vec_m``/``vec_l`` with shape ``(3, nk, nj)``.
    """
    out: Dict[str, torch.Tensor] = {}
    with Dataset(path, "r") as ds:
        _read_ds(ds)
        for name in ("x", "y", "z"):
            if name not in ds.variables:
                raise ValueError(
                    f"fault geometry file {path}: missing variable {name!r}"
                )
            out[name] = _orient_2d(
                ds.variables[name], global_nk, global_nj, name, path
            )
        for name in ("vec_n", "vec_m", "vec_l"):
            if name in ds.variables:
                out[name] = _orient_3plane(
                    ds.variables[name], global_nk, global_nj, name, path
                )
        if "jac" in ds.variables:
            out["jac"] = _orient_2d(
                ds.variables["jac"], global_nk, global_nj, "jac", path
            )
    return out


def read_initial_stress(path: str, global_nj: int,
                        global_nk: int) -> Dict[str, torch.Tensor]:
    """Read ``init_stress_<id>.nc`` with shape ``(nk, nj)`` arrays."""
    names = ("Tx", "Ty", "Tz", "mu_s", "mu_d", "Dc", "C0")
    out: Dict[str, torch.Tensor] = {}
    with Dataset(path, "r") as ds:
        _read_ds(ds)
        for name in names:
            if name not in ds.variables:
                raise ValueError(
                    f"fault initial-stress file {path}: missing variable "
                    f"{name!r}"
                )
            out[name] = _orient_2d(
                ds.variables[name], global_nk, global_nj, name, path
            )
    return out


def write_fault_geometry(path: str, x: torch.Tensor, y: torch.Tensor,
                         z: torch.Tensor,
                         vec_n: torch.Tensor = None,
                         vec_m: torch.Tensor = None,
                         vec_l: torch.Tensor = None,
                         jac: torch.Tensor = None) -> None:
    """Write a fault-coordinate file with ``(nk, nj)`` arrays."""
    x = torch.as_tensor(x, dtype=torch.float32).cpu()
    y = torch.as_tensor(y, dtype=torch.float32).cpu()
    z = torch.as_tensor(z, dtype=torch.float32).cpu()
    nk, nj = int(x.shape[0]), int(x.shape[1])
    with Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("nk", nk)
        ds.createDimension("nj", nj)
        ds.createDimension("dim", 3)
        for name, arr in (("x", x), ("y", y), ("z", z)):
            ds.createVariable(name, "f4", ("nk", "nj"))[:] = arr.__array__()
        for name, arr in (("vec_n", vec_n), ("vec_m", vec_m),
                          ("vec_l", vec_l)):
            if arr is not None:
                arr = torch.as_tensor(arr, dtype=torch.float32).cpu()
                ds.createVariable(
                    name, "f4", ("dim", "nk", "nj")
                )[:] = arr.__array__()
        if jac is not None:
            jac = torch.as_tensor(jac, dtype=torch.float32).cpu()
            ds.createVariable("jac", "f4", ("nk", "nj"))[:] = jac.__array__()


def write_initial_stress(path: str, fields: Dict[str, torch.Tensor],
                         x: torch.Tensor = None, y: torch.Tensor = None,
                         z: torch.Tensor = None) -> None:
    ref = torch.as_tensor(next(iter(fields.values())), dtype=torch.float32)
    nk, nj = int(ref.shape[0]), int(ref.shape[1])
    with Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("nk", nk)
        ds.createDimension("nj", nj)
        for name, arr in (("x", x), ("y", y), ("z", z)):
            if arr is not None:
                ds.createVariable(name, "f4", ("nk", "nj"))[:] = (
                    torch.as_tensor(arr, dtype=torch.float32).cpu().__array__()
                )
        for name in ("Tx", "Ty", "Tz", "mu_s", "mu_d", "Dc", "C0"):
            arr = torch.as_tensor(fields[name], dtype=torch.float32).cpu()
            if tuple(arr.shape) != (nk, nj):
                raise ValueError(
                    f"initial-stress field {name}: shape {tuple(arr.shape)} "
                    f"does not match {(nk, nj)}"
                )
            ds.createVariable(name, "f4", ("nk", "nj"))[:] = arr.__array__()
