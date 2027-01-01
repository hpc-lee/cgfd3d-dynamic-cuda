"""Generate planar dynamic-fault inputs from ``prep_fault/config.json``.

Writes ``fault_coord_1.nc`` and ``init_stress_1.nc`` in the NetCDF formats
read by ``cgfd3d`` for a single vertical planar fault, together with the
fault-station JSON file.  All geometric, friction, initial-stress, nucleation,
and fault-station parameters are read from the configuration file.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional, Sequence

import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cgfd3d.io.fault import write_fault_geometry, write_initial_stress

_CONFIG_PATH = Path(__file__).resolve().with_name("config.json")


def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _plane_to_global(value: float, index_base: int, offset: int) -> int:
    return int(round(float(value))) - int(index_base) + int(offset)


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

    # Initial stress from the three principal stresses and fault strike.
    Sv = float(st["Sv"])
    SH = float(st["SH_over_Sv"]) * Sv
    Sh = float(st["Sh_over_Sv"]) * Sv
    stress_pri = torch.zeros((3, 3), dtype=torch.float64)
    stress_pri[0, 0] = -SH
    stress_pri[1, 1] = -Sv
    stress_pri[2, 2] = -Sh
    angle_x = 90.0 + float(st["strike_deg"])
    theta = math.radians(float(st["SH_azimuth_deg"]) - angle_x)
    ct, sn = math.cos(theta), math.sin(theta)
    trans = torch.tensor(
        [[ct, sn, 0.0], [-sn, ct, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
    )
    stress = trans @ stress_pri @ trans.t()
    vec_n = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)

    depth = (-z_phys.to(torch.float64))
    limit = float(st["depth_scale_limit"])
    min_frac = float(st["depth_scale_min_fraction"])
    scale = torch.ones_like(depth)
    shallow = depth < limit
    scale[shallow] = torch.clamp(
        depth[shallow] / limit, min=min_frac
    )

    # T0 = stress * n, scaled near the free surface.
    temp = (stress @ vec_n).reshape(1, 1, 3).expand(nk, nj, 3).clone()
    temp = temp * scale[..., None]
    tn = (temp * vec_n).sum(dim=-1)
    ts_vec = temp - tn[..., None] * vec_n
    ts = torch.sqrt((ts_vec * ts_vec).sum(dim=-1))
    ts_safe = torch.clamp(ts, min=1.0)

    # Circular nucleation patch with cosine transition on the fault plane.
    base_n = int(nu["center"]["index_base"])
    cj = _plane_to_global(nu["center"]["j"], base_n, j_off)
    ck = _plane_to_global(nu["center"]["k"], base_n, k_off)
    radius = float(nu["radius"])
    trans_layers = int(nu["transition_layers"])
    r2 = radius + trans_layers * dz
    dist = torch.sqrt(
        ((jj - cj) * dy) ** 2 + ((kk - ck) * dz) ** 2
    ).expand(nk, nj)
    asp = torch.zeros((nk, nj), dtype=torch.float64)
    asp[dist <= radius] = 1.0
    trans_mask = (dist > radius) & (dist <= r2)
    asp[trans_mask] = 0.5 * (
        torch.cos(
            (dist[trans_mask] - radius)
            / (r2 - radius)
            * math.pi
        )
        + 1.0
    )
    mu_s_val = float(fr["mu_s"])
    c0_val = float(fr["c0"])
    target = (
        -float(nu["overstress_factor"]) * mu_s_val * tn + c0_val
    )
    new_ts = asp * (target - ts) + ts
    temp_new = tn[..., None] * vec_n + (
        new_ts / ts_safe
    )[..., None] * ts_vec

    Tx = temp_new[..., 0].to(torch.float32).contiguous()
    Ty = temp_new[..., 1].to(torch.float32).contiguous()
    Tz = temp_new[..., 2].to(torch.float32).contiguous()

    base_f = int(fr["slip_region"]["index_base"])
    j1 = _plane_to_global(fr["slip_region"]["j1"], base_f, j_off)
    j2 = _plane_to_global(fr["slip_region"]["j2"], base_f, j_off)
    k1 = _plane_to_global(fr["slip_region"]["k1"], base_f, k_off)
    k2 = _plane_to_global(fr["slip_region"]["k2"], base_f, k_off)
    if not (0 <= j1 <= j2 < nj and 0 <= k1 <= k2 < nk):
        raise ValueError(
            "friction.slip_region falls outside the wavefield grid: "
            f"j=[{j1},{j2}], k=[{k1},{k2}]"
        )
    mu_s = torch.full(
        (nk, nj), float(fr["locked_mu_s"]), dtype=torch.float32
    )
    mu_s[k1:k2 + 1, j1:j2 + 1] = torch.tensor(
        mu_s_val, dtype=torch.float32
    )
    mu_d = torch.full((nk, nj), float(fr["mu_d"]), dtype=torch.float32)
    Dc = torch.full((nk, nj), float(fr["dc"]), dtype=torch.float32)
    C0 = torch.full((nk, nj), c0_val, dtype=torch.float32)

    fields = {
        "Tx": Tx, "Ty": Ty, "Tz": Tz,
        "mu_s": mu_s, "mu_d": mu_d, "Dc": Dc, "C0": C0,
    }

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
        "slip_region_global": [j1, j2, k1, k2],
        "nucleation_center_global": [cj, ck],
        "nucleation_radius_m": radius,
        "nucleation_transition_m": r2 - radius,
    }
    return x_phys, y_phys, z_phys, fields, station_doc, meta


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
    x, y, z, fields, stations, meta = build_inputs(cfg)
    write_fault_geometry(out / "fault_coord_1.nc", x, y, z)
    write_initial_stress(out / "init_stress_1.nc", fields, x, y, z)
    with open(station_path, "w", encoding="utf-8") as fh:
        json.dump(stations, fh, indent=2)
        fh.write("\n")
    print(
        f"wrote dynamic fault inputs to {out}: "
        f"grid=(nk={x.shape[0]}, nj={x.shape[1]}), "
        f"slip_region_global={meta['slip_region_global']}, "
        f"nucleation_center_global={meta['nucleation_center_global']}, "
        f"fault_stations={station_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
