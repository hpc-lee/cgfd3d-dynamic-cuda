"""Generate Tangshan non-planar dynamic-fault inputs from surface data.

Reads a surface fault trace in latitude/longitude and a piecewise dip profile,
builds the UTM-projected, rotated fault surface, computes metric base vectors
and the initial-stress/friction fields, and writes ``fault_coord_1.nc``,
``init_stress_1.nc``, and the fault-station JSON file.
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

from cgfd3d.io.fault import write_fault_geometry, write_initial_stress
from preprocess.prep_fault.fault_common import (
    _plane_to_global,
    compute_plane_metric,
    compute_stress_and_friction,
)

_CONFIG_PATH = Path(__file__).resolve().with_name("tangshan_config.json")

_ELLIPSOIDS = {
    "bessel1841": (6377397.155, 1.0 / 299.1528128),
    "wgs84": (6378137.0, 1.0 / 298.257223563),
    "grs80": (6378137.0, 1.0 / 298.257222101),
    "clarke1866": (6378206.4, 1.0 / 294.9786982),
}


def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else _ROOT / path


def utm_forward(lat: np.ndarray, lon: np.ndarray, zone: int,
                ellipsoid: str = "bessel1841"):
    """Forward UTM projection (northern hemisphere) for arrays of lat/lon."""
    if ellipsoid not in _ELLIPSOIDS:
        raise ValueError(
            f"unknown ellipsoid {ellipsoid!r}; expected one of "
            + ", ".join(sorted(_ELLIPSOIDS))
        )
    a, f = _ELLIPSOIDS[ellipsoid]
    e2 = f * (2.0 - f)
    k0 = 0.9996
    lat_r = np.radians(np.asarray(lat, dtype=np.float64))
    lon_r = np.radians(np.asarray(lon, dtype=np.float64))
    lon0 = np.radians((zone - 1) * 6 - 180 + 3)
    sin_lat = np.sin(lat_r)
    cos_lat = np.cos(lat_r)
    tan_lat = np.tan(lat_r)
    n = a / np.sqrt(1.0 - e2 * sin_lat ** 2)
    t = tan_lat ** 2
    c = e2 / (1.0 - e2) * cos_lat ** 2
    aa = cos_lat * (lon_r - lon0)
    e4, e6 = e2 * e2, e2 * e2 * e2
    m = a * (
        (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * lat_r
        - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0)
        * np.sin(2.0 * lat_r)
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * np.sin(4.0 * lat_r)
        - (35.0 * e6 / 3072.0) * np.sin(6.0 * lat_r)
    )
    x = k0 * n * (
        aa + (1.0 - t + c) * aa ** 3 / 6.0
        + (5.0 - 18.0 * t + t * t + 72.0 * c - 58.0 * e2) * aa ** 5 / 120.0
    ) + 500000.0
    y = k0 * (
        m + n * tan_lat * (
            aa ** 2 / 2.0
            + (5.0 - t + 9.0 * c + 4.0 * c * c) * aa ** 4 / 24.0
            + (61.0 - 58.0 * t + t * t + 600.0 * c - 330.0 * e2)
            * aa ** 6 / 720.0
        )
    )
    return x, y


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
    dx = dl * math.cos(math.radians(90.0 - strike_estimate))
    dy = dl * math.sin(math.radians(90.0 - strike_estimate))
    if method == "spline":
        if abs(dx) > abs(dy):
            npt = int(round((utmx[-1] - utmx[0]) / dx))
            xq = np.arange(npt, dtype=np.float64) * dx + utmx[0]
            yq = _cubic_spline_eval(utmx, utmy, xq)
        else:
            npt = int(round((utmy[-1] - utmy[0]) / dy))
            yq = np.arange(npt, dtype=np.float64) * dy + utmy[0]
            xq = _cubic_spline_eval(utmy, utmx, yq)
        xq, yq = np.asarray(xq), np.asarray(yq)
    elif method == "linear":
        xs, ys = [], []
        for i in range(len(utmx) - 1):
            seg_len = math.hypot(
                utmx[i + 1] - utmx[i], utmy[i + 1] - utmy[i]
            )
            seg_npt = int(round(seg_len / dl)) + 1
            xs.append(np.linspace(utmx[i], utmx[i + 1], seg_npt)[:-1])
            ys.append(np.linspace(utmy[i], utmy[i + 1], seg_npt)[:-1])
        xq = np.concatenate(xs)
        yq = np.concatenate(ys)
        npt = len(xq)
    else:
        raise ValueError(
            f"unsupported strike interpolation {method!r}"
        )
    if npt < 2:
        raise ValueError("strike trace produces fewer than two points")
    return xq, yq, npt


def build_tangshan_inputs(cfg: dict):
    sf = cfg["surface"]
    gc = cfg["grid"]
    st = cfg["initial_stress"]
    fr = cfg["friction"]
    nu = cfg["nucleation"]

    lons, lats = _read_strike_trace(_resolve_path(sf["strike_file"]))
    dip_ang, dip_len = _read_dip_profile(_resolve_path(sf["dip_file"]))
    zone = int(math.floor((lons[0] + 180.0) / 6.0)) + 1
    ellipsoid = str(sf.get("utm_ellipsoid", "bessel1841"))
    utmx, utmy = utm_forward(lats, lons, zone, ellipsoid)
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

    offx = np.zeros(nz, dtype=np.float64)
    offy = np.zeros(nz, dtype=np.float64)
    dip_dir_x = math.sin(math.radians(strike_estimate + 90.0))
    dip_dir_y = math.cos(math.radians(strike_estimate + 90.0))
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
    rot = math.radians(-strike_estimate)
    cr, sr = math.cos(rot), math.sin(rot)
    relx = fault_x - ref_utmx0
    rely = fault_y - ref_utmy0
    local_x = cr * relx + sr * rely
    local_y = -sr * relx + cr * rely

    # Convert to solver layout (nk, nj) with k upward.
    x_phys = torch.as_tensor(local_x.T, dtype=torch.float32).contiguous()
    y_phys = torch.as_tensor(local_y.T, dtype=torch.float32).contiguous()
    z_phys = torch.as_tensor(fault_z.T, dtype=torch.float32).contiguous()

    metric = compute_plane_metric(x_phys, y_phys, z_phys, dl, dw)

    base_c = int(nu["center"].get("index_base", 1))
    cj = _plane_to_global(nu["center"]["j"], base_c, 0)
    ck = _plane_to_global(nu["center"]["k"], base_c, 0)
    base_f = int(fr["slip_region"].get("index_base", 1))
    j1 = _plane_to_global(fr["slip_region"]["j1"], base_f, 0)
    j2 = _plane_to_global(fr["slip_region"]["j2"], base_f, 0)
    k1 = _plane_to_global(fr["slip_region"]["k1"], base_f, 0)
    k2 = _plane_to_global(fr["slip_region"]["k2"], base_f, 0)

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
    )

    base_s = int(cfg.get("station_index_base", 1))
    stations = []
    for item in cfg.get("fault_stations", []):
        stations.append({
            "name": str(item["name"]),
            "fault": int(item.get("fault", 0)),
            "y": float(_plane_to_global(item["y"], base_s, 0)),
            "z": float(_plane_to_global(item["z"], base_s, 0)),
        })
    station_doc = {"coordinate_type": "index", "stations": stations}
    radius = float(nu["radius"])
    transition = float(
        nu.get("transition_distance",
               int(nu["transition_layers"]) * dw)
    )
    meta = {
        "shape": [int(x_phys.shape[0]), int(x_phys.shape[1])],
        "strike_fit_deg": strike_fit,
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
        "strike_estimate_deg": strike_estimate,
    }
    return x_phys, y_phys, z_phys, fields, station_doc, meta, metric


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(_CONFIG_PATH),
        help=(
            "Tangshan fault configuration JSON "
            "(default: preprocess/prep_fault/tangshan_config.json)"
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
    cfg = load_config(Path(args.config))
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
    x, y, z, fields, stations, meta, metric = build_tangshan_inputs(cfg)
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
            "fault_strike_spacing": float(cfg["grid"]["strike_spacing"]),
            "fault_dip_spacing": float(cfg["grid"]["dip_spacing"]),
        },
    )
    write_initial_stress(out / "init_stress_1.nc", fields, x, y, z)
    with open(station_path, "w", encoding="utf-8") as fh:
        json.dump(stations, fh, indent=2)
        fh.write("\n")
    print(
        f"wrote Tangshan fault inputs to {out}: "
        f"grid={tuple(meta['shape'])}, npt_strike={meta['npt_strike']}, "
        f"npt_dip={meta['npt_dip']}, "
        f"strike_fit={meta['strike_fit_deg']:.3f} deg, "
        f"slip_region_global={meta['slip_region_global']}, "
        f"nucleation_center_global={meta['nucleation_center_global']}, "
        f"fault_stations={station_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
