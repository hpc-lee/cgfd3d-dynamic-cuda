"""Generate planar dynamic-fault inputs from ``prep_fault/config.json``.

Writes ``fault_coord_1.nc`` and ``init_stress_1.nc`` in the NetCDF formats
read by ``cgfd3d`` for a single vertical planar fault, together with the
fault-station JSON file.  All geometric, friction, initial-stress, nucleation,
and fault-station parameters are read from the configuration file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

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

_CONFIG_PATH = Path(__file__).resolve().with_name("config.json")


def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else _ROOT / path


def build_inputs(cfg: dict):
    """Return grid-sized fault geometry, initial-stress fields, and stations."""
    fp = cfg["fault_plane"]
    wf = cfg["wavefield"]
    fr = cfg["friction"]
    st = cfg["initial_stress"]
    nu = cfg["nucleation"]

    nj_plane = int(fp["nj"])
    nk_plane = int(fp["nk"])
    dy = float(fp["dy"])
    dz = float(fp["dz"])
    nj = int(wf["ny"])
    nk = int(wf["nk"])
    j_off = int(wf["j_offset"])
    k_off = int(wf["k_offset"])
    if nj != nj_plane + 2 * j_off:
        raise ValueError(
            f"wavefield.ny={nj} must equal nj+j_offset*2={nj_plane + 2 * j_off}"
        )
    if nk != nk_plane + k_off:
        raise ValueError(
            f"wavefield.nk={nk} must equal nk+k_offset={nk_plane + k_off}"
        )
    if int(wf["x_fault_index"]) < 0 or int(wf["x_fault_index"]) >= int(wf["nx"]):
        raise ValueError("wavefield.x_fault_index is outside wavefield.nx")

    jj = torch.arange(nj, dtype=torch.float64)[None, :]
    kk = torch.arange(nk, dtype=torch.float64)[:, None]
    y_phys = float(fp["y_origin"]) + (jj - j_off) * dy
    z_phys = float(fp["z_top"]) - ((nk - 1) - kk) * dz
    y_phys = y_phys.expand(nk, nj).to(torch.float32).contiguous()
    z_phys = z_phys.expand(nk, nj).to(torch.float32).contiguous()
    x_phys = torch.full((nk, nj), float(fp["x"]), dtype=torch.float32)

    metric = compute_plane_metric(x_phys, y_phys, z_phys, dy, dz)
    base_n = int(nu["center"]["index_base"])
    cj = _plane_to_global(nu["center"]["j"], base_n, j_off)
    ck = _plane_to_global(nu["center"]["k"], base_n, k_off)
    base_f = int(fr["slip_region"]["index_base"])
    j1 = _plane_to_global(fr["slip_region"]["j1"], base_f, j_off)
    j2 = _plane_to_global(fr["slip_region"]["j2"], base_f, j_off)
    k1 = _plane_to_global(fr["slip_region"]["k1"], base_f, k_off)
    k2 = _plane_to_global(fr["slip_region"]["k2"], base_f, k_off)
    fields = compute_stress_and_friction(
        z_phys,
        metric["vec_n"],
        torch.arange(nj, dtype=torch.float64),
        torch.arange(nk, dtype=torch.float64),
        dy,
        dz,
        st,
        fr,
        nu,
        cj,
        ck,
        (j1, j2, k1, k2),
        x_phys=x_phys,
        y_phys=y_phys,
    )
    radius = float(nu["radius"])
    transition = float(
        nu.get("transition_distance",
               int(nu["transition_layers"]) * dz)
    )

    base_s = int(fp.get("station_index_base", 1))
    stations = []
    for item in cfg.get("fault_stations", []):
        stations.append({
            "name": str(item["name"]),
            "fault": int(item.get("fault", 0)),
            "y": float(_plane_to_global(item["y"], base_s, j_off)),
            "z": float(_plane_to_global(item["z"], base_s, k_off)),
        })
    station_doc = {"coordinate_type": "index", "stations": stations}
    meta = {
        "strike_spacing_range_m": [dy, dy],
        "dip_spacing_range_m": [dz, dz],
        "slip_region_global": [j1, j2, k1, k2],
        "nucleation_center_global": [cj, ck],
        "nucleation_radius_m": radius,
        "nucleation_transition_m": transition,
    }
    return x_phys, y_phys, z_phys, fields, station_doc, meta, metric


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(_CONFIG_PATH),
        help="fault configuration JSON (default: preprocess/prep_fault/config.json)",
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
    x, y, z, fields, stations, meta, metric = build_inputs(cfg)
    ratio_stats = fields.pop("_stress_ratio_stats", None)
    if ratio_stats is not None:
        meta["stress_ratio"] = ratio_stats
    strike_deg = float(cfg["fault_plane"]["strike_deg"])
    x_axis_az = (strike_deg + 90.0) % 360.0
    write_fault_geometry(
        out / "fault_coord_1.nc", x, y, z,
        vec_n=metric["vec_n"], vec_m=metric["vec_m"],
        vec_l=metric["vec_l"], jac=metric["jac"],
        attrs={
            "coordinate_frame": "local",
            "strike_estimate_deg": strike_deg,
            "x_axis_azimuth_deg": x_axis_az,
            "dip_azimuth_deg": x_axis_az,
            "trace_order": "start_to_end",
        },
    )
    write_initial_stress(out / "init_stress_1.nc", fields, x, y, z)
    with open(station_path, "w", encoding="utf-8") as fh:
        json.dump(stations, fh, indent=2)
        fh.write("\n")
    print(
        f"wrote dynamic fault inputs to {out}: "
        f"grid=(nk={x.shape[0]}, nj={x.shape[1]}), "
        f"slip_region_global={meta['slip_region_global']}, "
        f"nucleation_center_global={meta['nucleation_center_global']}, "
        f"strike_spacing_m=[{meta['strike_spacing_range_m'][0]:.3f},"
        f"{meta['strike_spacing_range_m'][1]:.3f}], "
        f"dip_spacing_m=[{meta['dip_spacing_range_m'][0]:.3f},"
        f"{meta['dip_spacing_range_m'][1]:.3f}], "
        f"fault_stations={station_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
