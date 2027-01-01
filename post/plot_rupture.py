#!/usr/bin/env python3
"""Generate the standard dynamic-rupture figure set for one simulation.

Usage:
    python3 post/plot_rupture.py preprocess/config.json
    python3 post/plot_rupture.py --config preprocess/config_tangshan.json

All figures are written to ``<output.directory>/figures/``: final slip with
rupture-time contours, rupture time, peak slip rate, slip-rate animation,
fault-station time histories, moment-rate curve and the free-surface PGV map.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cgfd3d.config import load_config
from post import (
    draw_fault,
    draw_fault_stations,
    draw_pgvad,
    moment_rate,
)


def _resolve_config_path(text: str) -> Path:
    path = Path(text)
    if path.is_absolute() or path.exists():
        return path
    for base in (Path.cwd(), REPO_ROOT):
        cand = base / path
        if cand.exists():
            return cand
    return path


def _resolve_output_dir(cfg_path: Path, cfg) -> Path:
    out = Path(cfg.output.directory)
    if out.is_absolute():
        return out
    if out.exists():
        return out
    for base in (Path.cwd(), cfg_path.resolve().parent,
                 cfg_path.resolve().parent.parent, REPO_ROOT):
        cand = base / out
        if cand.exists():
            return cand
    # No existing output yet: resolve relative to the repository/config root.
    for base in (cfg_path.resolve().parent, cfg_path.resolve().parent.parent,
                 Path.cwd(), REPO_ROOT):
        cand = base / out
        if (base / "preprocess").exists() or base == Path.cwd():
            return cand
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config_pos", nargs="?", default=None,
        help="simulation configuration JSON path",
    )
    parser.add_argument(
        "--config", default=None,
        help="simulation configuration JSON path",
    )
    parser.add_argument("--fault-id", type=int, default=1)
    args = parser.parse_args(argv)
    cfg_text = args.config_pos or args.config or "preprocess/config.json"
    cfg_path = _resolve_config_path(cfg_text)
    if not cfg_path.exists():
        parser.error(f"configuration file not found: {cfg_text}")
    cfg = load_config(str(cfg_path))
    out_dir = _resolve_output_dir(cfg_path, cfg)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_s = str(out_dir)
    cfg_s = str(cfg_path)
    fid = int(args.fault_id)
    written = []

    draw_fault(
        cfg_s, out_s, fault_id=fid, varnm="Slip", flag_print=1,
        save_dir=str(fig_dir), output_path=str(fig_dir / "final_slip.png"),
        overlay_init_t0=True, clrmp="viridis",
    )
    written.append(fig_dir / "final_slip.png")
    plt.close("all")

    draw_fault(
        cfg_s, out_s, fault_id=fid, varnm="Init_t0", flag_print=1,
        save_dir=str(fig_dir), output_path=str(fig_dir / "rupture_time.png"),
        clrmp="plasma",
    )
    written.append(fig_dir / "rupture_time.png")
    plt.close("all")

    draw_fault(
        cfg_s, out_s, fault_id=fid, varnm="Peak_vs", flag_print=1,
        save_dir=str(fig_dir), output_path=str(fig_dir / "peak_slip_rate.png"),
        clrmp="magma",
    )
    written.append(fig_dir / "peak_slip_rate.png")
    plt.close("all")

    draw_fault(
        cfg_s, out_s, fault_id=fid, varnm="Vs", savegif=1,
        save_dir=str(fig_dir), output_path=str(fig_dir / "slip_rate.gif"),
        clrmp="inferno", taut=0.2,
    )
    written.append(fig_dir / "slip_rate.gif")
    plt.close("all")

    try:
        draw_fault_stations(
            cfg_s, out_s, varnm="all", combined=True, flag_print=1,
            out_dir=str(fig_dir),
            output_path=str(fig_dir / "fault_stations.png"),
        )
        written.append(fig_dir / "fault_stations.png")
    except FileNotFoundError as exc:
        print(f"warning: skipped fault stations: {exc}", file=sys.stderr)
    plt.close("all")

    mr = moment_rate(
        cfg_s, out_s, fault_id=fid, plot=True, flag_print=1,
        save_dir=str(fig_dir), output_path=str(fig_dir / "moment_rate.png"),
    )
    written.append(fig_dir / "moment_rate.png")
    plt.close("all")
    print(
        f"moment: M0={mr['M0']:.6e} N m, Mw={mr['Mw']:.3f}"
    )

    pgv_file = out_dir / "PG_V_A_D_px0_py0_pz0.nc"
    if pgv_file.exists():
        draw_pgvad(
            out_s, "PGV", flag_print=1, save_dir=str(fig_dir),
            output_path=str(fig_dir / "pgv.png"),
        )
        written.append(fig_dir / "pgv.png")
        plt.close("all")
    else:
        print(
            f"warning: skipped PGV map: {pgv_file} does not exist",
            file=sys.stderr,
        )

    for item in written:
        print(f"wrote {item}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
