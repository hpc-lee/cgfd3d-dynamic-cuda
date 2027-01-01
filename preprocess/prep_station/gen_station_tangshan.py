"""Generate the surface-station JSON for the Tangshan fault example.

Station target positions are defined in the ``preprocess`` section of
``preprocess/config_tangshan.json`` by an along-strike position (local
strike coordinate in m) and a signed normal offset from the surface trace
at that position.  Positive offsets lie on the
left side of the trace (looking along increasing strike); negative offsets lie
on the right side.  The script prints each station's distance to the fault
trace and its side.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cgfd3d.coords import ll2utm, utm2local
from preprocess.prep_fault.gen_fault_tangshan import (
    _read_strike_trace,
    _resolve_path,
    load_config,
    preprocess_section,
)

_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "preprocess" / "config_tangshan.json"
)

_DEFAULT_TARGETS = (
    {"name": "recv0_x_y_z", "along_strike_y_m": 19400.6, "offset_m": 1200.0},
    {"name": "recv1_x_y_z", "along_strike_y_m": 19400.6, "offset_m": -2100.0},
)


def _trace_local_coords(cfg: dict):
    sf = cfg["surface"]
    lons, lats = _read_strike_trace(_resolve_path(sf["strike_file"]))
    zone = int(math.floor((lons[0] + 180.0) / 6.0)) + 1
    ellipsoid = str(sf.get("utm_ellipsoid", "bessel1841"))
    utmx, utmy = ll2utm(lats, lons, zone, ellipsoid)
    strike_estimate = float(sf["strike_estimate_deg"])
    refx, refy = float(utmx[0]), float(utmy[0])
    local_x, local_y = utm2local(utmx, utmy, refx, refy, strike_estimate)
    return local_x, local_y, lons, lats, utmx, utmy, zone, ellipsoid


def _nearest_distance(px: float, py: float, lx: np.ndarray,
                      ly: np.ndarray):
    segx = np.diff(lx)
    segy = np.diff(ly)
    denom = segx * segx + segy * segy
    denom = np.where(denom > 0.0, denom, 1.0)
    t = ((px - lx[:-1]) * segx + (py - ly[:-1]) * segy) / denom
    t = np.clip(t, 0.0, 1.0)
    qx = lx[:-1] + t * segx
    qy = ly[:-1] + t * segy
    d = np.hypot(px - qx, py - qy)
    idx = int(np.argmin(d))
    cross = segx[idx] * (py - qy[idx]) - segy[idx] * (px - qx[idx])
    return float(d[idx]), ("left" if cross > 0 else "right"), idx


def _locate_on_trace(lx: np.ndarray, ly: np.ndarray, target_y: float,
                     offset_m: float):
    # Local trace y is monotone increasing for the supplied Tangshan trace.
    order = np.argsort(ly)
    lys = ly[order]
    lxs = lx[order]
    if target_y < lys[0] or target_y > lys[-1]:
        raise ValueError(
            f"along-Strike position {target_y} outside trace "
            f"range [{lys[0]:.1f}, {lys[-1]:.1f}] m"
        )
    idx = int(np.searchsorted(lys, target_y, side="right")) - 1
    idx = max(0, min(idx, len(lys) - 2))
    y0, y1 = float(lys[idx]), float(lys[idx + 1])
    x0, x1 = float(lxs[idx]), float(lxs[idx + 1])
    frac = (target_y - y0) / (y1 - y0) if y1 > y0 else 0.0
    tx = x0 + frac * (x1 - x0)
    ty = target_y
    dx, dy = x1 - x0, y1 - y0
    norm = math.hypot(dx, dy)
    if norm <= 0.0:
        raise ValueError("degenerate fault trace segment")
    # Left normal of the strike direction (positive offset = left side).
    nx_left = -dy / norm
    ny_left = dx / norm
    px = tx + float(offset_m) * nx_left
    py = ty + float(offset_m) * ny_left
    return px, py


def build_stations(config: Optional[Path] = None, verbose: bool = True):
    cfg_path = Path(config) if config is not None else _CONFIG_PATH
    cfg = preprocess_section(load_config(cfg_path))
    targets = cfg.get("stations", {}).get(
        "surface", cfg.get("surface_stations", list(_DEFAULT_TARGETS))
    )
    lx, ly, lons, lats, utmx, utmy, zone, ellipsoid = \
        _trace_local_coords(cfg)
    stations = []
    for item in targets:
        name = str(item["name"])
        along_y = float(item["along_strike_y_m"])
        offset = float(item["offset_m"])
        px, py = _locate_on_trace(lx, ly, along_y, offset)
        dist, actual_side, seg_idx = _nearest_distance(px, py, lx, ly)
        side = "left" if offset > 0 else ("right" if offset < 0 else "on-fault")
        if verbose:
            print(
                f"{name}: x={px:.2f} m, y={py:.2f} m, "
                f"distance_to_trace={dist:.2f} m, side={side} "
                f"(signed_offset={offset:+.1f} m, trace segment {seg_idx})"
            )
        stations.append({"name": name, "x": px, "y": py, "z": 0.0})
    return {"coordinate_type": "physical", "stations": stations}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(_CONFIG_PATH),
        help="Tangshan case configuration JSON",
    )
    parser.add_argument(
        "--output",
        default="",
        help="override output station JSON path (default from config)",
    )
    args = parser.parse_args(argv)
    cfg_path = Path(args.config)
    raw = load_config(cfg_path)
    cfg = preprocess_section(raw)
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = _resolve_path(
            cfg.get("output", {}).get(
                "surface_station_file", "preprocess/station_tangshan.json"
            )
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = build_stations(cfg_path)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")
    print(f"wrote {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
