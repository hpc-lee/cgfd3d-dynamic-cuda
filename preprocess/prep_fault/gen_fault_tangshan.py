"""Generate Tangshan non-planar dynamic-fault inputs from surface data.

Reads a surface fault trace in latitude/longitude and a piecewise dip profile,
builds the UTM-projected, rotated fault surface, computes metric base vectors
and the initial-stress/friction fields, and writes ``fault_coord_1.nc``,
``init_stress_1.nc``, and the fault-station JSON file.

Convention: the input trace point order is the strike direction (first point
to last point = strike S).  The dip direction is S + 90 deg (the fault dips
to the right when looking along strike), and the dipping side is the hanging
wall.  ``grid.dip_direction_sign`` (+1 default, -1 optional) flips the dip
side; the generator prints strike, dip azimuth, hanging-wall side and local
coordinate origin, and records them in the fault-coordinate attributes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cgfd3d.coords import ll2utm, utm2local
from cgfd3d.io.fault import write_fault_geometry, write_initial_stress
from preprocess.prep_fault.fault_common import (
    compute_plane_metric,
    compute_stress_and_friction,
)

_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config_tangshan.json"


def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def preprocess_section(cfg: dict) -> dict:
    """Return the preprocessing section of a merged case configuration."""
    if isinstance(cfg, dict) and isinstance(cfg.get("preprocess"), dict):
        return cfg["preprocess"]
    return cfg


def _config_path_string(path: Path) -> str:
    path = Path(path)
    if path.is_absolute():
        try:
            return path.relative_to(_ROOT).as_posix()
        except ValueError:
            return str(path)
    return path.as_posix()


def _nearest_distance_index(arc: np.ndarray, target: float,
                            j_min: int, j_max: int):
    sub = arc[j_min:j_max + 1]
    j = j_min + int(np.argmin(np.abs(sub - target)))
    return int(j), float(arc[j])


def _resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else _ROOT / path


def utm_forward(lat: np.ndarray, lon: np.ndarray, zone: int,
                ellipsoid: str = "bessel1841"):
    """Backward-compatible wrapper around :func:`cgfd3d.coords.ll2utm`."""
    return ll2utm(lat, lon, zone, ellipsoid)

def _read_strike_trace(path: Path):
    lons, lats = [], []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 2:
                continue
            lons.append(float(parts[0]))
            lats.append(float(parts[1]))
    if len(lons) < 2:
        raise ValueError(f"surface fault trace {path} needs at least 2 points")
    return np.asarray(lons), np.asarray(lats)


def _read_dip_profile(path: Path):
    ang, length = [], []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 2:
                continue
            ang.append(float(parts[0]))
            length.append(float(parts[1]))
    if not ang:
        raise ValueError(f"dip profile {path} is empty")
    ang_a = np.asarray(ang, dtype=np.float64)
    len_a = np.asarray(length, dtype=np.float64)
    if np.any(ang_a <= 0.0) or np.any(ang_a >= 90.0):
        raise ValueError("dip angles must be in (0, 90) degrees")
    if np.any(len_a <= 0.0):
        raise ValueError("dip segment lengths must be positive")
    return ang_a, len_a


def _cubic_spline_eval(x, y, xq):
    """Not-a-knot cubic spline matching MATLAB ``spline`` interpolation."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xq = np.asarray(xq, dtype=np.float64)
    order = np.argsort(x)
    x, y = x[order], y[order]
    if len(x) < 2 or np.any(np.diff(x) <= 0.0):
        raise ValueError("spline interpolation requires increasing x values")
    n = len(x)
    if n == 2:
        return np.interp(xq, x, y)
    h = np.diff(x)
    a = np.zeros((n, n), dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    for i in range(1, n - 1):
        a[i, i - 1] = h[i - 1]
        a[i, i] = 2.0 * (h[i - 1] + h[i])
        a[i, i + 1] = h[i]
        b[i] = 6.0 * (
            (y[i + 1] - y[i]) / h[i]
            - (y[i] - y[i - 1]) / h[i - 1]
        )
    a[0, 0] = -h[1]
    a[0, 1] = h[0] + h[1]
    a[0, 2] = -h[0]
    a[n - 1, n - 3] = -h[n - 2]
    a[n - 1, n - 2] = h[n - 3] + h[n - 2]
    a[n - 1, n - 1] = -h[n - 3]
    m = np.linalg.solve(a, b)
    xq_clip = np.clip(xq, x[0], x[-1])
    idx = np.searchsorted(x, xq_clip, side="right") - 1
    idx = np.clip(idx, 0, n - 2)
    hi = h[idx]
    t = xq_clip - x[idx]
    y0 = y[idx]
    y1 = y[idx + 1]
    m0 = m[idx]
    m1 = m[idx + 1]
    return (
        m0 * (hi - t) ** 3 / (6.0 * hi)
        + m1 * t ** 3 / (6.0 * hi)
        + (y0 - m0 * hi * hi / 6.0) * (hi - t) / hi
        + (y1 - m1 * hi * hi / 6.0) * t / hi
    )


def _interp_strike(utmx: np.ndarray, utmy: np.ndarray, dl: float,
                   strike_estimate: float, method: str):
    """Resample the projected trace uniformly by arc length.

    Endpoints are always forced to the first and last input trace points;
    the returned segment lengths are within floating-point round-off of each
    other (rather than the coordinate-grid spacing of the old script).
    """
    del strike_estimate  # kept in the signature for MATLAB parity
    utmx = np.asarray(utmx, dtype=np.float64)
    utmy = np.asarray(utmy, dtype=np.float64)
    if utmx.size < 2:
        raise ValueError("strike trace produces fewer than two points")
    seg = np.hypot(np.diff(utmx), np.diff(utmy))
    s_orig = np.concatenate(([0.0], np.cumsum(seg)))
    length = float(s_orig[-1])
    if length <= 0.0:
        raise ValueError("strike trace has zero length")
    npt = int(round(length / dl)) + 1
    if npt < 2:
        raise ValueError("strike trace produces fewer than two points")
    if method == "linear":
        target = np.linspace(0.0, length, npt)
        xq = np.interp(target, s_orig, utmx)
        yq = np.interp(target, s_orig, utmy)
    elif method == "spline":
        # Parametric not-a-knot spline in cumulative chord length, then
        # resample that smooth curve uniformly by its true arc length.
        ns = max(1001, 16 * npt)
        sd = np.linspace(0.0, length, ns)
        xd = _cubic_spline_eval(s_orig, utmx, sd)
        yd = _cubic_spline_eval(s_orig, utmy, sd)
        xd[0], yd[0] = utmx[0], utmy[0]
        xd[-1], yd[-1] = utmx[-1], utmy[-1]
        arc = np.concatenate((
            [0.0], np.cumsum(np.hypot(np.diff(xd), np.diff(yd)))
        ))
        target = np.linspace(0.0, float(arc[-1]), npt)
        xq = np.interp(target, arc, xd)
        yq = np.interp(target, arc, yd)
    else:
        raise ValueError(
            f"unsupported strike interpolation {method!r}"
        )
    # Force exact trace endpoints for both branches.
    xq[0], yq[0] = utmx[0], utmy[0]
    xq[-1], yq[-1] = utmx[-1], utmy[-1]
    return xq, yq, npt

def build_tangshan_inputs(cfg: dict):
    cfg = preprocess_section(cfg)
    sf = cfg["surface"]
    gc = cfg["grid"]
    st = cfg["initial_stress"]
    fr = cfg["friction"]
    nu = cfg["nucleation"]

    lons, lats = _read_strike_trace(_resolve_path(sf["strike_file"]))
    dip_ang, dip_len = _read_dip_profile(_resolve_path(sf["dip_file"]))
    zone = int(math.floor((lons[0] + 180.0) / 6.0)) + 1
    ellipsoid = str(sf.get("utm_ellipsoid", "bessel1841"))
    utmx, utmy = ll2utm(lats, lons, zone, ellipsoid)
    strike_fit = math.degrees(
        math.atan2(utmx[-1] - utmx[0], utmy[-1] - utmy[0])
    )
    strike_fit %= 360.0
    strike_estimate = float(sf["strike_estimate_deg"])
    diff = (strike_fit - strike_estimate + 180.0) % 360.0 - 180.0
    tol = float(sf.get("strike_fit_tolerance_deg", 40.0))
    if abs(diff) > tol:
        raise ValueError(
            f"fitted strike {strike_fit:.3f} differs from "
            f"strike_estimate {strike_estimate:.3f} by {diff:.3f} deg "
            f"(tolerance {tol:.3f})"
        )

    dl = float(gc["strike_spacing"])
    dw = float(gc["dip_spacing"])
    pad_start = int(gc["pad_strike_start"])
    pad_end = int(gc["pad_strike_end"])
    pad_dip = int(gc["pad_dip"])
    interp = str(gc.get("strike_interpolation", "spline"))

    sx, sy, npt_stk = _interp_strike(
        utmx, utmy, dl, strike_estimate, interp
    )

    # Extend along strike by NPAD_LEN_START/END points.
    dx0 = sx[0] - sx[1]
    dy0 = sy[0] - sy[1]
    xvec1 = np.arange(pad_start, 0, -1) * dx0 + sx[0]
    yvec1 = np.arange(pad_start, 0, -1) * dy0 + sy[0]
    dx1 = sx[-1] - sx[-2]
    dy1 = sy[-1] - sy[-2]
    xvec2 = np.arange(1, pad_end + 1) * dx1 + sx[-1]
    yvec2 = np.arange(1, pad_end + 1) * dy1 + sy[-1]
    ft_top_x = np.concatenate([xvec1, sx, xvec2])
    ft_top_y = np.concatenate([yvec1, sy, yvec2])
    ny = len(ft_top_x)

    # Build the piecewise-dipping surface (top-to-bottom first).
    dip_dep = np.cumsum(dip_len * np.sin(np.radians(dip_ang)))
    npt_dip = int(math.ceil(dip_dep[-1] / dw)) + 1
    nz = npt_dip + pad_dip

    dip_sign_raw = gc.get("dip_direction_sign", 1)
    if isinstance(dip_sign_raw, bool) or int(dip_sign_raw) not in (-1, 1):
        raise ValueError(
            "grid.dip_direction_sign must be +1 or -1, got "
            f"{dip_sign_raw!r}"
        )
    dip_direction_sign = int(dip_sign_raw)

    offx = np.zeros(nz, dtype=np.float64)
    offy = np.zeros(nz, dtype=np.float64)
    dip_dir_x = dip_direction_sign * math.sin(
        math.radians(strike_estimate + 90.0)
    )
    dip_dir_y = dip_direction_sign * math.cos(
        math.radians(strike_estimate + 90.0)
    )
    for k in range(1, nz):
        dep = k * dw
        idx = int(np.searchsorted(dip_dep, dep, side="left"))
        idx = min(idx, len(dip_ang) - 1)
        step_xy = dw / math.tan(math.radians(dip_ang[idx]))
        offx[k] = offx[k - 1] + step_xy * dip_dir_x
        offy[k] = offy[k - 1] + step_xy * dip_dir_y

    depth = np.arange(nz, dtype=np.float64) * dw
    fault_x = ft_top_x[:, None] + offx[None, :]
    fault_y = ft_top_y[:, None] + offy[None, :]
    fault_z = -np.broadcast_to(depth[None, :], fault_x.shape)

    # Flip vertical order so k increases upward (bottom -> free surface).
    fault_x = np.flip(fault_x, axis=1).copy()
    fault_y = np.flip(fault_y, axis=1).copy()
    fault_z = np.flip(fault_z, axis=1).copy()

    ref_utmx0, ref_utmy0 = utmx[0], utmy[0]
    local_x, local_y = utm2local(
        fault_x, fault_y, ref_utmx0, ref_utmy0, strike_estimate
    )

    # Convert to solver layout (nk, nj) with k upward.
    x_phys = torch.as_tensor(local_x.T, dtype=torch.float32).contiguous()
    y_phys = torch.as_tensor(local_y.T, dtype=torch.float32).contiguous()
    z_phys = torch.as_tensor(fault_z.T, dtype=torch.float32).contiguous()

    metric = compute_plane_metric(x_phys, y_phys, z_phys, dl, dw)

    gx = x_phys.numpy().astype(np.float64)
    gy = y_phys.numpy().astype(np.float64)
    gz = z_phys.numpy().astype(np.float64)

    # Resolve physical nucleation/slip-region/station inputs to 0-based
    # global fault-geometry indices.  Along-strike distances are measured
    # on the top trace; depths are vertical distances below the free
    # surface; distances from the bottom/surface use the vertical dip
    # spacing.
    top_s = np.concatenate((
        [0.0], np.cumsum(np.hypot(np.diff(gx[-1]), np.diff(gy[-1])))
    ))
    origin_j = pad_start
    trace_end_j = pad_start + npt_stk - 1
    origin_arc = float(top_s[origin_j])
    along_arc = top_s - origin_arc
    trace_length = float(top_s[trace_end_j] - origin_arc)
    if trace_length <= 0.0:
        raise ValueError("surface fault trace has zero length")

    sr = fr["slip_region"]
    dist_start = float(sr["distance_from_pad_start_m"])
    dist_end = float(sr["distance_from_pad_end_m"])
    dist_bottom = float(sr["distance_from_bottom_m"])
    dist_surface = float(sr["distance_from_surface_m"])
    for label, val, upper in (
        ("distance_from_pad_start_m", dist_start, float(top_s[-1])),
        ("distance_from_pad_end_m", dist_end, float(top_s[-1])),
        ("distance_from_bottom_m", dist_bottom, (nz - 1) * dw),
        ("distance_from_surface_m", dist_surface, (nz - 1) * dw),
    ):
        if val < 0.0 or val > upper + 1.0e-6:
            raise ValueError(
                f"friction.slip_region.{label}={val} is outside [0, {upper}]"
            )
    j1, j1_dist = _nearest_distance_index(
        top_s - top_s[0], dist_start, 0, ny - 1
    )
    j2, j2_dist = _nearest_distance_index(
        top_s[-1] - top_s, dist_end, 0, ny - 1
    )
    k1 = int(round(dist_bottom / dw))
    k2 = (nz - 1) - int(round(dist_surface / dw))
    if j1 > j2:
        raise ValueError(
            f"friction.slip_region resolves to an empty strike range: "
            f"j1={j1}, j2={j2}"
        )
    if k1 < 0 or k2 >= nz or k1 > k2:
        raise ValueError(
            f"friction.slip_region resolves to an invalid depth range: "
            f"k1={k1}, k2={k2} (nk={nz})"
        )

    nu_center = nu["center"]
    dist_center = float(nu_center["along_strike_distance_m"])
    depth_center = float(nu_center["depth_m"])
    if dist_center < 0.0 or dist_center > trace_length + 1.0e-6:
        raise ValueError(
            f"nucleation.center.along_strike_distance_m={dist_center} is "
            f"outside the trace range [0, {trace_length:.3f}] m"
        )
    if depth_center < 0.0 or depth_center > (nz - 1) * dw + 1.0e-6:
        raise ValueError(
            f"nucleation.center.depth_m={depth_center} is outside "
            f"[0, {(nz - 1) * dw:.3f}] m"
        )
    cj, cj_dist = _nearest_distance_index(
        along_arc, dist_center, origin_j, trace_end_j
    )
    ck = (nz - 1) - int(round(depth_center / dw))
    if cj < j1 or cj > j2 or ck < k1 or ck > k2:
        raise ValueError(
            f"nucleation center (j={cj}, k={ck}) must be inside the "
            f"slip region [j={j1}..{j2}, k={k1}..{k2}]"
        )

    st = dict(st)
    st["strike_deg"] = strike_estimate
    fields = compute_stress_and_friction(
        z_phys,
        metric["vec_n"],
        torch.arange(ny, dtype=torch.float64),
        torch.arange(nz, dtype=torch.float64),
        dl,
        dw,
        st,
        fr,
        nu,
        cj,
        ck,
        (j1, j2, k1, k2),
        x_phys=x_phys,
        y_phys=y_phys,
    )

    # Actual 3D spacing ranges after resampling (for logging/diagnostics).
    sx_seg = np.hypot(np.diff(sx), np.diff(sy))
    seg_j = np.sqrt(
        np.diff(gx, axis=1) ** 2 + np.diff(gy, axis=1) ** 2
        + np.diff(gz, axis=1) ** 2
    )
    seg_k = np.sqrt(
        np.diff(gx, axis=0) ** 2 + np.diff(gy, axis=0) ** 2
        + np.diff(gz, axis=0) ** 2
    )
    actual_strike_range = [float(sx_seg.min()), float(sx_seg.max())]
    actual_dip_range = [float(seg_k.min()), float(seg_k.max())]
    actual_grid_strike_range = [
        float(seg_j.min()), float(seg_j.max())
    ]

    stations = []
    for item in cfg.get("stations", {}).get("fault", []):
        dist_st = float(item["along_strike_distance_m"])
        depth_st = float(item["depth_m"])
        if dist_st < 0.0 or dist_st > trace_length + 1.0e-6:
            raise ValueError(
                f"fault station {item.get('name')!r}: "
                f"along_strike_distance_m={dist_st} is outside the trace "
                f"range [0, {trace_length:.3f}] m"
            )
        if depth_st < 0.0 or depth_st > (nz - 1) * dw + 1.0e-6:
            raise ValueError(
                f"fault station {item.get('name')!r}: depth_m={depth_st} "
                f"is outside [0, {(nz - 1) * dw:.3f}] m"
            )
        yj, _ = _nearest_distance_index(
            along_arc, dist_st, origin_j, trace_end_j
        )
        zk = (nz - 1) - int(round(depth_st / dw))
        stations.append({
            "name": str(item["name"]),
            "fault": int(item.get("fault", 0)),
            "y": float(yj),
            "z": float(zk),
        })
    station_doc = {"coordinate_type": "index", "stations": stations}

    x_left = float(gc["x_left_distance_m"])
    x_right = float(gc["x_right_distance_m"])
    if x_left <= 0.0 or x_right < 0.0:
        raise ValueError(
            "grid.x_left_distance_m must be > 0 and "
            "grid.x_right_distance_m >= 0"
        )
    x_index = int(round(x_left / dl))
    x_right_cells = int(round(x_right / dl))
    if x_index < 1:
        raise ValueError(
            f"grid.x_left_distance_m={x_left} leaves no grid point on the "
            "left side of the fault"
        )
    nx = x_index + x_right_cells + 1
    grid_shape = [int(nx), int(ny), int(nz)]
    if x_index >= nx:
        raise ValueError("derived fault.x_index is outside grid.shape[0]")
    radius = float(nu["radius"])
    transition = float(
        nu.get("transition_distance",
               int(nu["transition_layers"]) * dw)
    )
    x_axis_azimuth = (strike_estimate + 90.0) % 360.0
    dip_azimuth = (strike_estimate + dip_direction_sign * 90.0) % 360.0
    trace_order = "along_strike"
    hanging_wall_side = "+x" if dip_direction_sign > 0 else "-x"
    meta = {
        "shape": [int(x_phys.shape[0]), int(x_phys.shape[1])],
        "strike_fit_deg": strike_fit,
        "strike_estimate_deg": strike_estimate,
        "strike_deg": strike_estimate,
        "x_axis_azimuth_deg": x_axis_azimuth,
        "dip_azimuth_deg": dip_azimuth,
        "hanging_wall_side": hanging_wall_side,
        "trace_order": trace_order,
        "utm_zone": zone,
        "ellipsoid": ellipsoid,
        "npt_strike": npt_stk,
        "npt_dip": npt_dip,
        "slip_region_global": [j1, j2, k1, k2],
        "nucleation_center_global": [cj, ck],
        "nucleation_radius_m": radius,
        "nucleation_transition_m": transition,
        "ref_lat0": float(lats[0]),
        "ref_lon0": float(lons[0]),
        "ref_utmx0": float(ref_utmx0),
        "ref_utmy0": float(ref_utmy0),
        "dip_direction_sign": dip_direction_sign,
        "strike_spacing_range_m": actual_strike_range,
        "dip_spacing_range_m": actual_dip_range,
        "grid_strike_spacing_range_m": actual_grid_strike_range,
        "grid_shape": grid_shape,
        "x_index": x_index,
        "fault_interval": float(dl),
        "fault_grid": [j1, j2, k1, k2],
        "physical_resolution": {
            "j1_distance_m": j1_dist,
            "j2_distance_m": j2_dist,
            "center_distance_m": cj_dist,
        },
    }
    return x_phys, y_phys, z_phys, fields, station_doc, meta, metric


def _effective_path_string(configured: str, actual: Path) -> str:
    if configured:
        configured_path = _resolve_path(str(configured))
        if _config_path_string(configured_path) == _config_path_string(actual):
            return str(configured)
    return _config_path_string(actual)


def write_derived_config(config_path: Path, raw: dict, meta: dict,
                         out: Path, station_path: Path) -> None:
    """Write generator-derived solver fields back to the case JSON."""
    cfg = preprocess_section(raw)
    out_cfg = cfg.get("output", {})
    grid = raw.setdefault("grid", {})
    grid["shape"] = list(meta["grid_shape"])
    grid["fault_interval"] = float(meta["fault_interval"])
    origin = grid.setdefault("origin", {})
    origin["utm_x"] = float(meta["ref_utmx0"])
    origin["utm_y"] = float(meta["ref_utmy0"])
    origin["azimuth"] = float(meta["strike_deg"])

    fault = raw.setdefault("fault", {})
    fault["x_index"] = [int(meta["x_index"])]
    fault["grid"] = [[int(v) for v in meta["fault_grid"]]]
    fault_dir = _effective_path_string(
        out_cfg.get("fault_directory", ""), out
    )
    fault["geometry_directory"] = fault_dir
    fault["initial_stress_directory"] = fault_dir
    fault["station_file"] = _effective_path_string(
        out_cfg.get("fault_station_file", ""), station_path
    )

    station_file = out_cfg.get(
        "surface_station_file", raw.get("stations", {}).get("file", "")
    )
    if station_file:
        raw.setdefault("stations", {})["file"] = str(station_file)

    if "preprocess" in raw:
        stress = raw["preprocess"].setdefault("initial_stress", {})
        stress["strike_deg"] = float(meta["strike_deg"])

    with open(config_path, "w", encoding="utf-8") as fh:
        json.dump(raw, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(_CONFIG_PATH),
        help=(
            "Tangshan case configuration JSON "
            "(default: preprocess/config_tangshan.json)"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="override fault output directory (default from config)",
    )
    parser.add_argument(
        "--fault-station",
        default="",
        help="override fault-station JSON path (default from config)",
    )
    args = parser.parse_args(argv)
    config_path = Path(args.config)
    raw = load_config(config_path)
    cfg = preprocess_section(raw)
    out_cfg = cfg.get("output", {})
    out = (
        Path(args.output_dir)
        if args.output_dir
        else _resolve_path(out_cfg["fault_directory"])
    )
    station_path = (
        Path(args.fault_station)
        if args.fault_station
        else _resolve_path(out_cfg["fault_station_file"])
    )
    out.mkdir(parents=True, exist_ok=True)
    station_path.parent.mkdir(parents=True, exist_ok=True)
    x, y, z, fields, stations, meta, metric = build_tangshan_inputs(raw)
    ratio_stats = fields.pop("_stress_ratio_stats", None)
    if ratio_stats is not None:
        meta["stress_ratio"] = ratio_stats
    write_fault_geometry(
        out / "fault_coord_1.nc", x, y, z,
        vec_n=metric["vec_n"], vec_m=metric["vec_m"],
        vec_l=metric["vec_l"], jac=metric["jac"],
        attrs={
            "coordinate_frame": "local",
            "strike_estimate_deg": meta["strike_estimate_deg"],
            "ref_lat0": meta["ref_lat0"],
            "ref_lon0": meta["ref_lon0"],
            "ref_utmx0": meta["ref_utmx0"],
            "ref_utmy0": meta["ref_utmy0"],
            "utm_zone": meta["utm_zone"],
            "utm_ellipsoid": meta["ellipsoid"],
            "strike_fit_deg": meta["strike_fit_deg"],
            "strike_deg": meta["strike_deg"],
            "dip_azimuth_deg": meta["dip_azimuth_deg"],
            "x_axis_azimuth_deg": meta["x_axis_azimuth_deg"],
            "hanging_wall_side": meta["hanging_wall_side"],
            "trace_order": meta["trace_order"],
            "fault_strike_spacing": float(cfg["grid"]["strike_spacing"]),
            "fault_dip_spacing": float(cfg["grid"]["dip_spacing"]),
            "fault_strike_spacing_min": meta["strike_spacing_range_m"][0],
            "fault_strike_spacing_max": meta["strike_spacing_range_m"][1],
            "dip_direction_sign": meta["dip_direction_sign"],
        },
    )
    write_initial_stress(out / "init_stress_1.nc", fields, x, y, z)
    with open(station_path, "w", encoding="utf-8") as fh:
        json.dump(stations, fh, indent=2)
        fh.write("\n")
    write_derived_config(config_path, raw, meta, out, station_path)
    hw_side = meta["hanging_wall_side"]
    print(
        f"fault coordinate convention: trace_order={meta['trace_order']} "
        f"(first point -> last point = strike)"
    )
    print(
        f"  走向 S={meta['strike_deg']:.1f} deg, "
        f"倾向方位={meta['dip_azimuth_deg']:.1f} deg "
        f"(S{'+' if meta['dip_direction_sign'] > 0 else '-'}90), "
        f"上盘所在侧={hw_side} 侧"
    )
    print(
        f"  local coordinate origin: lat0={meta['ref_lat0']:.6f} deg, "
        f"lon0={meta['ref_lon0']:.6f} deg, "
        f"UTM=({meta['ref_utmx0']:.3f}, {meta['ref_utmy0']:.3f}) m "
        f"(zone {meta['utm_zone']}, {meta['ellipsoid']})"
    )
    print(
        f"wrote Tangshan fault inputs to {out}: "
        f"grid={tuple(meta['shape'])}, npt_strike={meta['npt_strike']}, "
        f"npt_dip={meta['npt_dip']}, "
        f"strike_fit={meta['strike_fit_deg']:.3f} deg, "
        f"slip_region_global={meta['slip_region_global']}, "
        f"nucleation_center_global={meta['nucleation_center_global']}, "
        f"strike_spacing_m=[{meta['strike_spacing_range_m'][0]:.3f},"
        f"{meta['strike_spacing_range_m'][1]:.3f}], "
        f"dip_spacing_m=[{meta['dip_spacing_range_m'][0]:.3f},"
        f"{meta['dip_spacing_range_m'][1]:.3f}], "
        f"dip_direction_sign={meta['dip_direction_sign']}, "
        f"fault_stations={station_path}"
    )
    print(
        f"wrote derived solver fields to {config_path}: "
        f"grid.shape={meta['grid_shape']}, "
        f"fault.x_index=[{meta['x_index']}], "
        f"fault.grid={[meta['fault_grid']]}, "
        f"fault_interval={meta['fault_interval']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())


# ---------------------------------------------------------------------------
# MATLAB-named preparation helpers (translated from example/tangshanzw/prep_fault)
# ---------------------------------------------------------------------------

def dyn_par_set(config_path: Optional[Path] = None) -> dict:
    """Return the Tangshan preprocessing parameters (``dyn_par_set.m``)."""
    path = Path(config_path) if config_path is not None else _CONFIG_PATH
    return preprocess_section(load_config(path))


def coordtrans_ll2xy(lat, lon, ref_lat, ref_lon,
                     ellipsoid: str = "bessel1841"):
    """Port of ``coordtrans_ll2xy.m``: lat/lon to UTM using ref-point zone."""
    lat_a = np.atleast_1d(np.asarray(lat, dtype=np.float64))
    lon_a = np.atleast_1d(np.asarray(lon, dtype=np.float64))
    ref_lon = float(np.asarray(ref_lon).reshape(-1)[0])
    zone = int(math.floor((ref_lon + 180.0) / 6.0)) + 1
    x, y = ll2utm(lat_a, lon_a, zone, ellipsoid)
    if np.ndim(lat) == 0:
        return float(x[0]), float(y[0])
    return x, y


def _extend_symm_legacy(a: np.ndarray) -> np.ndarray:
    a = np.array(a, dtype=np.float64, copy=True)
    m, n = a.shape
    for i in range(1, 4):
        a[i - 1, :] = 2.0 * a[3, :] - a[7 - i, :]
        a[:, i - 1] = 2.0 * a[:, 3] - a[:, 7 - i]
        a[m - i, :] = 2.0 * a[m - 4, :] - a[2 * (m - 3) - (m - i + 1) - 1, :]
        a[:, n - i] = 2.0 * a[:, n - 4] - a[:, 2 * (n - 3) - (n - i + 1) - 1]
    return a


def cal_metric(x, y, z, dh: float) -> dict:
    """Port of ``cal_metric.m`` (MATLAB layout ``(nj, nk)``).

    Returns the same metric keys as the MATLAB function, including the
    legacy area factor ``jac = y_et*z_zt - y_zt*z_et``.  The solver pipeline
    uses :func:`fault_common.compute_plane_metric` with the dimensionless jac.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    nj, nk = x.shape
    ny, nz = nj + 6, nk + 6
    x_g = np.zeros((ny, nz), dtype=np.float64)
    y_g = np.zeros((ny, nz), dtype=np.float64)
    z_g = np.zeros((ny, nz), dtype=np.float64)
    x_g[3:3 + nj, 3:3 + nk] = x
    y_g[3:3 + nj, 3:3 + nk] = y
    z_g[3:3 + nj, 3:3 + nk] = z
    x_g = _extend_symm_legacy(x_g)
    y_g = _extend_symm_legacy(y_g)
    z_g = _extend_symm_legacy(z_g)
    c1, c2, c3 = -1.0 / 60.0, 3.0 / 20.0, -3.0 / 4.0
    c5, c6, c7 = 3.0 / 4.0, -3.0 / 20.0, 1.0 / 60.0

    def d_et(g):
        return (
            c1 * g[0:nj, 3:3 + nk] + c2 * g[1:nj + 1, 3:3 + nk]
            + c3 * g[2:nj + 2, 3:3 + nk] + c5 * g[4:nj + 4, 3:3 + nk]
            + c6 * g[5:nj + 5, 3:3 + nk] + c7 * g[6:nj + 6, 3:3 + nk]
        )

    def d_zt(g):
        return (
            c1 * g[3:3 + nj, 0:nk] + c2 * g[3:3 + nj, 1:nk + 1]
            + c3 * g[3:3 + nj, 2:nk + 2] + c5 * g[3:3 + nj, 4:nk + 4]
            + c6 * g[3:3 + nj, 5:nk + 5] + c7 * g[3:3 + nj, 6:nk + 6]
        )

    x_et, y_et, z_et = d_et(x_g), d_et(y_g), d_et(z_g)
    x_zt, y_zt, z_zt = d_zt(x_g), d_zt(y_g), d_zt(z_g)
    x_xi = np.full((nj, nk), float(dh), dtype=np.float64)
    y_xi = np.zeros((nj, nk), dtype=np.float64)
    z_xi = np.zeros((nj, nk), dtype=np.float64)
    jac = y_et * z_zt - y_zt * z_et
    xix = np.zeros((nj, nk)); xiy = np.zeros((nj, nk)); xiz = np.zeros((nj, nk))
    etx = np.zeros((nj, nk)); ety = np.zeros((nj, nk)); etz = np.zeros((nj, nk))
    ztx = np.zeros((nj, nk)); zty = np.zeros((nj, nk)); ztz = np.zeros((nj, nk))
    for k in range(nk):
        for j in range(nj):
            M = np.array([
                [x_xi[j, k], x_et[j, k], x_zt[j, k]],
                [y_xi[j, k], y_et[j, k], y_zt[j, k]],
                [z_xi[j, k], z_et[j, k], z_zt[j, k]],
            ], dtype=np.float64)
            N = np.linalg.inv(M)
            xix[j, k], xiy[j, k], xiz[j, k] = N[0, 0], N[0, 1], N[0, 2]
            etx[j, k], ety[j, k], etz[j, k] = N[1, 0], N[1, 1], N[1, 2]
            ztx[j, k], zty[j, k], ztz[j, k] = N[2, 0], N[2, 1], N[2, 2]
    return {
        "x_xi": x_xi, "y_xi": y_xi, "z_xi": z_xi,
        "x_et": x_et, "y_et": y_et, "z_et": z_et,
        "x_zt": x_zt, "y_zt": y_zt, "z_zt": z_zt,
        "jac": jac,
        "xix": xix, "xiy": xiy, "xiz": xiz,
        "etx": etx, "ety": ety, "etz": etz,
        "ztx": ztx, "zty": zty, "ztz": ztz,
    }


def cal_basevectors(metric: dict):
    """Port of ``cal_basevectors.m``: return n, m, l with shape (3, nj, nk)."""
    n = np.stack([metric["xix"], metric["xiy"], metric["xiz"]], axis=0)
    m = np.stack([metric["x_et"], metric["y_et"], metric["z_et"]], axis=0)
    n = n / np.linalg.norm(n, axis=0, keepdims=True)
    m = m / np.linalg.norm(m, axis=0, keepdims=True)
    l = np.cross(n, m, axis=0)
    return n, m, l


def conf_fault_grid(cfg: Optional[dict] = None) -> dict:
    """Port of ``conf_fault_grid.m`` using the Python generator pipeline."""
    cfg = dyn_par_set() if cfg is None else cfg
    x, y, z, fields, stations, meta, metric = build_tangshan_inputs(cfg)
    return {
        "x": x, "y": y, "z": z, "fields": fields,
        "stations": stations, "meta": meta, "metric": metric,
    }


def conf_fault_stress(cfg: Optional[dict] = None) -> dict:
    """Port of ``conf_fault_stress.m``: return initial-stress/friction fields."""
    cfg = dyn_par_set() if cfg is None else cfg
    x, y, z, fields, stations, meta, metric = build_tangshan_inputs(cfg)
    return fields
