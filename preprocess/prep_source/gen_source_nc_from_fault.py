"""Convert dynamic-rupture fault output into a discrete NetCDF source.

The generated file follows the discrete angle-mode moment-source schema read
by :mod:`cgfd3d.io.source` (``strike/dip/rake/mu/D/A``).  Each active
subfault becomes one point source whose slip-rate time history is sampled at
``stf_dt`` from the fault output and aligned to its rupture onset time
``Init_t0``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from netCDF4 import Dataset

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cgfd3d.io.fault import read_fault_geometry
from preprocess.prep_fault.fault_common import compute_plane_metric


def _resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else _ROOT / path


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _pick_var(ds: Dataset, *names: str) -> str:
    lookup = {name.lower(): name for name in ds.variables}
    for name in names:
        found = lookup.get(name.lower())
        if found is not None:
            return found
    raise ValueError(
        "missing NetCDF variable(s) "
        + ", ".join(names)
        + " in " + str(getattr(ds, "filepath", lambda: "")())
    )


def _axis_roles(dims: Sequence[str]):
    roles = {}
    for pos, raw in enumerate(dims):
        name = str(raw).strip().lower()
        if name.startswith("time") or name == "nt":
            roles["t"] = pos
        elif name in ("k", "nk", "nz", "z"):
            roles["k"] = pos
        elif name in ("j", "nj", "ny", "y"):
            roles["j"] = pos
    return roles


def _read_box(arr_var, t_slice, k_slice, j_slice, need_time: bool):
    dims = tuple(str(d) for d in arr_var.dimensions)
    roles = _axis_roles(dims)
    required = ("t", "k", "j") if need_time else ("k", "j")
    if any(r not in roles for r in required):
        raise ValueError(
            f"variable {arr_var.name!r} dims {dims} cannot be oriented as "
            + ("(time,k,j)" if need_time else "(k,j)")
        )
    idx = [slice(None)] * len(dims)
    if need_time:
        idx[roles["t"]] = t_slice
    idx[roles["k"]] = k_slice
    idx[roles["j"]] = j_slice
    arr = np.asarray(arr_var[tuple(idx)], dtype=np.float64)
    perm = tuple(roles[r] for r in required)
    if perm != tuple(range(len(perm))):
        arr = arr.transpose(perm)
    return arr


def _surface_area_per_node(geo: dict, attrs: dict) -> np.ndarray:
    x = geo["x"].numpy().astype(np.float64)
    y = geo["y"].numpy().astype(np.float64)
    z = geo["z"].numpy().astype(np.float64)
    if "jac" in geo:
        jac = geo["jac"].numpy().astype(np.float64)
        if ("fault_strike_spacing" in attrs
                and "fault_dip_spacing" in attrs):
            cell = (float(attrs["fault_strike_spacing"])
                    * float(attrs["fault_dip_spacing"]))
            return jac * cell
    r = np.stack([x, y, z], axis=-1)
    dj = np.gradient(r, axis=1)
    dk = np.gradient(r, axis=0)
    return np.linalg.norm(np.cross(dj, dk), axis=-1)


def _read_fault_output_centers(fault_path: Path, box, k_loc, j_loc):
    k1, k2 = box[2], box[3]
    j1, j2 = box[0], box[1]
    with Dataset(str(fault_path), "r") as ds:
        ds.set_auto_mask(False)
        var_vs1 = ds.variables[_pick_var(ds, "Vs1")]
        var_vs2 = ds.variables[_pick_var(ds, "Vs2")]
        var_t0 = ds.variables[_pick_var(ds, "Init_t0", "init_t0")]
        var_time = ds.variables[_pick_var(ds, "time")]
        raw_time = np.asarray(var_time[:], dtype=np.float64).reshape(-1)
        if raw_time.size < 2:
            raise ValueError(
                f"fault output {fault_path} needs at least two time frames"
            )
        if np.any(np.diff(raw_time) <= 0.0):
            raise ValueError(
                f"fault output {fault_path}: time must be increasing"
            )
        nt_raw = int(raw_time.size)
        nsrc = int(len(k_loc))
        role_dims = tuple(str(d) for d in var_vs1.dimensions)
        roles = _axis_roles(role_dims)
        t_len = int(var_vs1.shape[roles["t"]])
        if t_len != nt_raw:
            raise ValueError(
                f"fault output {fault_path}: Vs1 time length {t_len} "
                f"does not match time variable length {nt_raw}"
            )
        vs1 = np.empty((nsrc, nt_raw), dtype=np.float64)
        vs2 = np.empty((nsrc, nt_raw), dtype=np.float64)
        chunk = 64
        for t0 in range(0, nt_raw, chunk):
            t1 = min(nt_raw, t0 + chunk)
            c1 = _read_box(
                var_vs1, slice(t0, t1),
                slice(k1, k2 + 1), slice(j1, j2 + 1), True,
            )
            c2 = _read_box(
                var_vs2, slice(t0, t1),
                slice(k1, k2 + 1), slice(j1, j2 + 1), True,
            )
            vs1[:, t0:t1] = c1[:, k_loc, j_loc].T
            vs2[:, t0:t1] = c2[:, k_loc, j_loc].T
        t0_box = _read_box(
            var_t0, None, slice(k1, k2 + 1), slice(j1, j2 + 1), False
        )
        t0_centers = t0_box[k_loc, j_loc]
    return raw_time, vs1, vs2, t0_centers


def build_source_nc(
    cfg_path: Path,
    output_path: Path,
    fault_id: int = 1,
    fault_output: Optional[Path] = None,
    geometry_path: Optional[Path] = None,
    event: str = "",
    subfault_strike_points: int = 10,
    subfault_dip_points: int = 10,
    time_stride: int = 3,
    time_length: float = 5.0,
    coordinate_frame: str = "local",
    origin_x: Optional[float] = None,
    origin_y: Optional[float] = None,
    rho: Optional[float] = None,
    vs: Optional[float] = None,
) -> dict:
    cfg = _load_json(cfg_path)
    grid_shape = [int(v) for v in cfg["grid"]["shape"]]
    if len(grid_shape) != 3:
        raise ValueError("config.grid.shape must have three elements")
    _, gnj, gnk = grid_shape
    fault_cfg = cfg["fault"]
    boxes = fault_cfg["grid"]
    if fault_id < 1 or not boxes:
        raise ValueError("fault-id must be >= 1 and fault.grid non-empty")
    box = boxes[fault_id - 1] if fault_id - 1 < len(boxes) else boxes[0]
    j1, j2, k1, k2 = (int(v) for v in box)
    if not (0 <= j1 <= j2 < gnj and 0 <= k1 <= k2 < gnk):
        raise ValueError(
            f"fault box {box} outside grid plane ({gnk}, {gnj})"
        )

    if fault_output is None:
        out_dir = _resolve_path(cfg["output"]["directory"])
        fault_output = out_dir / f"fault_i{fault_id}_px0_py0_pz0.nc"
    else:
        fault_output = Path(fault_output)
    if geometry_path is None:
        geo_dir = _resolve_path(fault_cfg["geometry_directory"])
        geometry_path = geo_dir / f"fault_coord_{fault_id}.nc"
    else:
        geometry_path = Path(geometry_path)
    if not fault_output.exists():
        raise FileNotFoundError(f"fault output not found: {fault_output}")
    if not geometry_path.exists():
        raise FileNotFoundError(f"fault geometry not found: {geometry_path}")

    geo = read_fault_geometry(str(geometry_path), gnj, gnk)
    with Dataset(str(geometry_path), "r") as gds:
        attrs = {name: gds.getncattr(name) for name in gds.ncattrs()}
    if "vec_m" not in geo or "vec_l" not in geo:
        spacing = float(cfg["grid"].get("fault_interval", 0.0))
        if spacing <= 0.0:
            raise ValueError(
                "fault geometry lacks vec_m/vec_l and grid.fault_interval "
                "is unavailable"
            )
        metric = compute_plane_metric(
            geo["x"], geo["y"], geo["z"], spacing, spacing
        )
        geo["vec_m"] = metric["vec_m"]
        geo["vec_l"] = metric["vec_l"]
        if "jac" not in geo:
            geo["jac"] = metric["jac"]

    medium = cfg.get("medium", {})
    if rho is None:
        if str(medium.get("input")) != "homogeneous" or "rho" not in medium:
            raise ValueError(
                "medium rho unavailable; pass --rho for non-homogeneous media"
            )
        rho = float(medium["rho"])
    if vs is None:
        if str(medium.get("input")) != "homogeneous" or "vs" not in medium:
            raise ValueError(
                "medium vs unavailable; pass --vs for non-homogeneous media"
            )
        vs = float(medium["vs"])
    mu = float(rho) * float(vs) ** 2

    if subfault_strike_points < 1 or subfault_dip_points < 1:
        raise ValueError("subfault point counts must be >= 1")
    if time_stride < 1:
        raise ValueError("time-stride must be >= 1")
    if time_length <= 0.0:
        raise ValueError("time-length must be > 0")

    nj_box, nk_box = j2 - j1 + 1, k2 - k1 + 1
    sub_nj = nj_box // subfault_strike_points
    sub_nk = nk_box // subfault_dip_points
    if sub_nj < 1 or sub_nk < 1:
        raise ValueError("subfault size exceeds fault box dimensions")

    half_j = int(math.floor(subfault_strike_points / 2.0 + 0.5))
    half_k = int(math.floor(subfault_dip_points / 2.0 + 0.5))
    k_centers = []
    j_centers = []
    for kk in range(sub_nk):
        for jj in range(sub_nj):
            k_centers.append(
                kk * subfault_dip_points + half_k - 1
            )
            j_centers.append(
                jj * subfault_strike_points + half_j - 1
            )
    k_loc = np.asarray(k_centers, dtype=np.int64)
    j_loc = np.asarray(j_centers, dtype=np.int64)
    k_glob = k1 + k_loc
    j_glob = j1 + j_loc

    raw_time, vs1, vs2, t0_centers = _read_fault_output_centers(
        fault_output, (j1, j2, k1, k2), k_loc, j_loc
    )
    raw_dt = float(raw_time[1] - raw_time[0])
    stf_dt = raw_dt * float(time_stride)
    stf_nt = int(math.floor(float(time_length) / stf_dt))
    if stf_nt < 1:
        raise ValueError(
            f"time-length={time_length} is shorter than stf_dt={stf_dt}"
        )
    sample_offsets = np.arange(stf_nt, dtype=np.float64) * stf_dt

    active_mask = t0_centers > -0.01
    active_idx = np.flatnonzero(active_mask)
    if active_idx.size == 0:
        raise ValueError("no active subfaults found (Init_t0 > 0)")

    # Subfault area from the geometry area factor.
    area_node = _surface_area_per_node(geo, attrs)
    area_box = area_node[k1:k2 + 1, j1:j2 + 1]
    areas = np.empty(len(k_loc), dtype=np.float64)
    for idx, (kl, jl) in enumerate(zip(k_loc, j_loc)):
        ks = kl // subfault_dip_points * subfault_dip_points
        js = jl // subfault_strike_points * subfault_strike_points
        areas[idx] = area_box[
            ks:ks + subfault_dip_points,
            js:js + subfault_strike_points,
        ].sum()

    # Subfault strike/dip from geometry vectors.
    vec_m = geo["vec_m"].numpy().astype(np.float64)
    vec_l = geo["vec_l"].numpy().astype(np.float64)
    mx = vec_m[0, k_glob, j_glob]
    my = vec_m[1, k_glob, j_glob]
    lx = vec_l[0, k_glob, j_glob]
    ly = vec_l[1, k_glob, j_glob]
    lz = vec_l[2, k_glob, j_glob]
    stk_loc = 90.0 - np.degrees(np.arctan2(my, mx))
    dip_loc = np.degrees(np.arctan2(lz, np.hypot(lx, ly)))

    if coordinate_frame not in ("local", "utm"):
        raise ValueError("coordinate-frame must be 'local' or 'utm'")
    gx = geo["x"].numpy().astype(np.float64)[k_glob, j_glob]
    gy = geo["y"].numpy().astype(np.float64)[k_glob, j_glob]
    gz = geo["z"].numpy().astype(np.float64)[k_glob, j_glob]
    if coordinate_frame == "local":
        xs, ys, zs = gx, gy, gz
        strikes = stk_loc
    else:
        required = ("strike_estimate_deg", "ref_utmx0", "ref_utmy0")
        missing = [k for k in required if k not in attrs]
        if missing:
            raise ValueError(
                "geometry file lacks UTM metadata: " + ", ".join(missing)
            )
        strike_est = float(attrs["strike_estimate_deg"])
        rot = math.radians(-strike_est)
        cr, sr = math.cos(rot), math.sin(rot)
        rel_x = cr * gx - sr * gy
        rel_y = sr * gx + cr * gy
        ox = float(attrs["ref_utmx0"]) if origin_x is None else float(origin_x)
        oy = float(attrs["ref_utmy0"]) if origin_y is None else float(origin_y)
        utm_x = float(attrs["ref_utmx0"]) + rel_x
        utm_y = float(attrs["ref_utmy0"]) + rel_y
        xs = utm_x - ox
        ys = utm_y - oy
        zs = gz
        strikes = stk_loc + strike_est

    n_act = int(active_idx.size)
    x_arr = np.empty(n_act, dtype=np.float64)
    y_arr = np.empty(n_act, dtype=np.float64)
    z_arr = np.empty(n_act, dtype=np.float64)
    t0_arr = np.empty(n_act, dtype=np.float64)
    strike_arr = np.empty(n_act, dtype=np.float64)
    dip_arr = np.empty(n_act, dtype=np.float64)
    mu_arr = np.full(n_act, mu, dtype=np.float64)
    area_arr = np.empty(n_act, dtype=np.float64)
    rake_arr = np.zeros((n_act, stf_nt), dtype=np.float64)
    rate_arr = np.zeros((n_act, stf_nt), dtype=np.float64)

    for out_i, src_i in enumerate(active_idx):
        tstart = float(t0_centers[src_i])
        ts = tstart + sample_offsets
        v1 = np.interp(ts, raw_time, vs1[src_i], left=0.0, right=0.0)
        v2 = np.interp(ts, raw_time, vs2[src_i], left=0.0, right=0.0)
        rate = np.hypot(v1, v2)
        rake = np.degrees(np.arctan2(v2, v1))
        x_arr[out_i] = xs[src_i]
        y_arr[out_i] = ys[src_i]
        z_arr[out_i] = zs[src_i]
        t0_arr[out_i] = tstart
        strike_arr[out_i] = strikes[src_i]
        dip_arr[out_i] = dip_loc[src_i]
        area_arr[out_i] = areas[src_i]
        rake_arr[out_i] = rake
        rate_arr[out_i] = rate

    evt = event or str(cfg.get("output", {}).get("event", "") or "source")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(str(output_path), "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("number", n_act)
        ds.createDimension("time", stf_nt)
        ds.event = evt
        ds.coordinate_type = "physical"
        ds.mechanism = "moment"
        ds.stf_type = "discrete"
        ds.stf_dt = float(stf_dt)
        ds.stf_nt = int(stf_nt)
        ds.mechanism_type = 1
        ds.source_coordinate_frame = coordinate_frame
        ds.fault_file = str(fault_output)
        ds.geometry_file = str(geometry_path)

        def var1d(name, values):
            v = ds.createVariable(name, "f4", ("number",))
            v[:] = np.asarray(values, dtype=np.float32)

        var1d("x", x_arr)
        var1d("y", y_arr)
        var1d("z", z_arr)
        var1d("tstart", t0_arr)
        tv = ds.createVariable("time", "f4", ("time",))
        tv[:] = sample_offsets.astype(np.float32)
        for name, values in (
            ("strike", np.broadcast_to(strike_arr[:, None], rake_arr.shape)),
            ("dip", np.broadcast_to(dip_arr[:, None], rake_arr.shape)),
            ("rake", rake_arr),
            ("mu", np.broadcast_to(mu_arr[:, None], rake_arr.shape)),
            ("D", rate_arr),
            ("A", np.broadcast_to(area_arr[:, None], rake_arr.shape)),
        ):
            v = ds.createVariable(name, "f4", ("number", "time"))
            v[:] = np.asarray(values, dtype=np.float32)

    return {
        "event": evt,
        "number": n_act,
        "stf_nt": stf_nt,
        "stf_dt": stf_dt,
        "coordinate_frame": coordinate_frame,
        "x_range": [float(x_arr.min()), float(x_arr.max())],
        "z_range": [float(z_arr.min()), float(z_arr.max())],
        "area_range": [float(area_arr.min()), float(area_arr.max())],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="preprocess/config.json",
        help="simulation configuration JSON",
    )
    parser.add_argument(
        "--output", required=True,
        help="output source NetCDF path",
    )
    parser.add_argument("--fault-id", type=int, default=1)
    parser.add_argument("--fault-output", default="",
                        help="override fault_i*_px0_py0_pz0.nc path")
    parser.add_argument("--geometry", default="",
                        help="override fault_coord_<fault_id>.nc path")
    parser.add_argument("--event", default="")
    parser.add_argument("--subfault-strike-points", type=int, default=10)
    parser.add_argument("--subfault-dip-points", type=int, default=10)
    parser.add_argument("--time-stride", type=int, default=3)
    parser.add_argument("--time-length", type=float, default=5.0)
    parser.add_argument("--coordinate-frame", choices=("local", "utm"),
                        default="local")
    parser.add_argument("--origin-x", type=float, default=None)
    parser.add_argument("--origin-y", type=float, default=None)
    parser.add_argument("--rho", type=float, default=None)
    parser.add_argument("--vs", type=float, default=None)
    args = parser.parse_args(argv)
    out = Path(args.output)
    info = build_source_nc(
        _resolve_path(args.config),
        out if out.is_absolute() else _ROOT / out,
        fault_id=args.fault_id,
        fault_output=(
            _resolve_path(args.fault_output) if args.fault_output else None
        ),
        geometry_path=(
            _resolve_path(args.geometry) if args.geometry else None
        ),
        event=args.event,
        subfault_strike_points=args.subfault_strike_points,
        subfault_dip_points=args.subfault_dip_points,
        time_stride=args.time_stride,
        time_length=args.time_length,
        coordinate_frame=args.coordinate_frame,
        origin_x=args.origin_x,
        origin_y=args.origin_y,
        rho=args.rho,
        vs=args.vs,
    )
    print(
        f"wrote source NetCDF {out}: event={info['event']}, "
        f"number={info['number']}, stf_nt={info['stf_nt']}, "
        f"stf_dt={info['stf_dt']:g} s, "
        f"frame={info['coordinate_frame']}, "
        f"z=[{info['z_range'][0]:g},{info['z_range'][1]:g}] m, "
        f"area=[{info['area_range'][0]:g},{info['area_range'][1]:g}] m^2"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
