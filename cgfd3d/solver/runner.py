"""High-level orchestration of the 3D elastic isotropic solver."""

from __future__ import annotations

import gc
import math
import os
import time
import warnings
from dataclasses import replace
from typing import Any, Dict, Optional, Tuple

import torch

from .. import _cuda as _core
from .. import fd as fd_mod
from .. import source as source_mod
from ..boundary import prepare_boundary, top_free_flag
from ..config.models import SimulationConfig
from ..fault import fault_station_params, prepare_fault
from ..io import source as source_io
from ..io.station import (
    merge_station_claims,
    parse_station_file,
    receiver_line_params,
)
from ..locate import resolve_stations
from ..numeric import f32
from ..parallel import (
    ParallelContext,
    feasible_process_grids,
    local_boundary_dict,
    make_partition,
    mpi_launched,
)
from .allocation import allocate_device_buffers
from .contract import solver_ncmp, validate_metadata
from .distributed import (
    HaloExchange,
    complete_parallel_metadata,
    gather_chunk_outputs,
)
from .inputs import SolverInputs
from .interface import ABI_VERSION
from .outputs import (
    OutputWriters,
    estimate_snapshot_bytes,
    write_pgvad_file,
)
from .progress import (
    log_detail,
    log_diagnostic,
    log_info,
    set_log_enabled,
)
from .setup import prepare_grid, prepare_medium, prepare_metric
from .state import WaveLevels
from .time import resolve_time


STAGE_FIRST = 0
STAGE_MIDDLE = 1
STAGE_FINAL = 2


def _check_core_abi() -> None:
    core_abi = getattr(_core, "ABI_VERSION", None)
    if core_abi != ABI_VERSION:
        raise RuntimeError(
            "cgfd3d._cuda ABI mismatch (extension ABI "
            + repr(core_abi) + ", Python ABI " + str(ABI_VERSION)
            + "); rebuild the extension with "
            "`python3 setup.py build_ext --inplace`"
        )


def _stage_kind(istage: int, nstages: int) -> int:
    if istage == 0:
        return STAGE_FIRST
    if istage == nstages - 1:
        return STAGE_FINAL
    return STAGE_MIDDLE


def run_rk_stage(sim, fd_tables, dt: float, it: int, istage: int,
                 levels: WaveLevels, halo=None) -> None:
    """Run one RK stage in the reference operator/halo order."""
    nstages = int(fd_tables.num_rk_stages)
    stage_kind = _stage_kind(istage, nstages)
    dt32 = f32(float(dt))
    coef_b = f32(float(dt32) * float(fd_tables.rk_b[istage]))
    if stage_kind in (STAGE_FIRST, STAGE_MIDDLE):
        coef_a = f32(float(dt32) * float(fd_tables.rk_a[istage]))
    else:
        coef_a = 0.0
    if halo is not None:
        halo.begin()
    sim.onestage(it, istage, float(coef_a), float(coef_b), stage_kind)
    if stage_kind == STAGE_MIDDLE:
        levels.swap_tmp_rhs()
    elif stage_kind == STAGE_FINAL:
        if hasattr(sim, "apply_ablexp"):
            sim.apply_ablexp()
        else:
            levels.apply_ablexp()
    if halo is not None:
        halo.send(stage_kind)
        halo.finish(stage_kind)


def run_time_step(sim, fd_tables, dt: float, it: int,
                  levels: WaveLevels, halo=None) -> None:
    """Advance one time step using the Python orchestration loop."""
    for istage in range(int(fd_tables.num_rk_stages)):
        run_rk_stage(sim, fd_tables, dt, it, istage, levels, halo=halo)
    sim.sample_step(it)
    levels.rotate_levels()
    if levels.aux is not None:
        sim.set_levels(
            levels.pre, levels.tmp, levels.rhs, levels.end,
            levels.aux_pre, levels.aux_tmp, levels.aux_rhs,
            levels.aux_end,
        )
    else:
        sim.set_levels(levels.pre, levels.tmp, levels.rhs, levels.end)


def _empty_source_data():
    empty_i = torch.empty(0, dtype=torch.int32)
    empty_f = torch.empty(0, dtype=torch.float32)
    return source_mod.SourceData(
        total_number=0, max_nt=0, max_stage=0, max_ext=0,
        force_actived=0, moment_actived=0,
        it_begin=empty_i, it_end=empty_i,
        ext_num=empty_i, ext_indx=empty_i, ext_coef=empty_f,
        Fx=empty_f, Fy=empty_f, Fz=empty_f,
        Mxx=empty_f, Myy=empty_f, Mzz=empty_f,
        Mxy=empty_f, Mxz=empty_f, Myz=empty_f,
    )


def _load_input_records(cfg: SimulationConfig):
    if cfg.source_file:
        src_cfg = source_io.parse_source_file(cfg.source_file)
    else:
        class _EmptySourceCfg:
            evtnm = cfg.output.event or "fault"
            in_num_source = 0
            stf_given = 0
            stf_dt = 0.0
            stf_length = 0.0
            stf_nt = 0
            cmp_type = 2
            is_coord = 1
            mechanism_type = 0
            sources = []

        src_cfg = _EmptySourceCfg()
    stations = (
        parse_station_file(cfg.station_file) if cfg.station_file else []
    )
    return src_cfg, stations


def _source_chunk_steps() -> int:
    raw = os.environ.get("CGFD3D_SOURCE_CHUNK_STEPS", "200")
    text = raw.strip().lower()
    if text in ("", "0", "off", "false", "no", "none"):
        return 0
    try:
        value = int(text)
    except ValueError as exc:
        raise ValueError(
            "CGFD3D_SOURCE_CHUNK_STEPS must be a non-negative integer"
        ) from exc
    if value < 0:
        raise ValueError(
            "CGFD3D_SOURCE_CHUNK_STEPS must be a non-negative integer"
        )
    return value


def _localize_sources(gd, src_cfg, ni: int, nj: int, nk: int, parallel,
                      t0: float, dt: float, fd_tables, md=None,
                      source_chunk_steps: int = 0):
    if int(src_cfg.is_coord) == 0:
        src_locs = source_mod.localize_sources_index(
            src_cfg, (ni, nj, nk)
        )
    else:
        local_claims = source_mod.localize_sources_local(gd, src_cfg)
        parts = (
            parallel.allgather(local_claims)
            if parallel is not None else [local_claims]
        )
        src_locs = source_mod.gather_source_claims(
            parts, len(src_cfg.sources)
        )
    mu3d = None
    if md is not None and "mu" in md.component_names():
        mu3d = md.raw_component("mu")
    stf_window_nt = (
        int(source_chunk_steps) if int(source_chunk_steps) > 0 else None
    )
    src_data = source_mod.build_local_source_data(
        gd, (ni, nj, nk), src_locs, src_cfg, float(t0), float(dt),
        fd_tables.rk_rhs_time, mu3d=mu3d,
        stf_window_nt=stf_window_nt,
    )
    skipped_sources = [
        idx for idx, inside in enumerate(src_locs["inside"])
        if inside != 1
    ]
    located_indices = [
        idx for idx, inside in enumerate(src_locs["inside"])
        if inside == 1
    ]
    return {
        "data": src_data,
        "skipped": skipped_sources,
        "located_indices": located_indices,
        "si": [src_locs["si"][idx] for idx in located_indices],
        "sj": [src_locs["sj"][idx] for idx in located_indices],
        "sk": [src_locs["sk"][idx] for idx in located_indices],
        "sx_inc": [src_locs["sx_inc"][idx] for idx in located_indices],
        "sy_inc": [src_locs["sy_inc"][idx] for idx in located_indices],
        "sz_inc": [src_locs["sz_inc"][idx] for idx in located_indices],
        "it": [
            source_mod.source_time_range_at(
                src_cfg, idx, float(t0), float(dt), src_data.max_nt
            )
            for idx in located_indices
        ],
        "reload": {
            "grid": gd,
            "src_cfg": src_cfg,
            "t0": float(t0),
            "dt": float(dt),
            "rk_rhs_time": fd_tables.rk_rhs_time,
            "mu3d": mu3d,
        },
    }


def _log_source_localization(cfg: SimulationConfig, src_cfg,
                             source_info, verbose: int) -> None:
    skipped_sources = source_info["skipped"]
    located_indices = source_info["located_indices"]
    if skipped_sources:
        warnings.warn(
            "source(s) outside calculation area skipped: "
            + ", ".join(str(idx) for idx in skipped_sources),
            RuntimeWarning,
            stacklevel=2,
        )
    log_detail(
        f"source: file={cfg.source_file}, event={src_cfg.evtnm}, "
        f"requested={src_cfg.in_num_source}, located={len(located_indices)}, "
        f"skipped={len(skipped_sources)}, stf_given={src_cfg.stf_given}",
        verbose,
    )
    log_detail("src located results:", verbose)
    for idx in range(len(located_indices)):
        extra = (
            f", it=[{source_info['it'][idx][0]},"
            f"{source_info['it'][idx][1]}]"
        )
        log_detail(
            f"-- {idx}: indx=({source_info['si'][idx]},"
            f"{source_info['sj'][idx]},{source_info['sk'][idx]}), "
            f"inc=({source_info['sx_inc'][idx]:.6f},"
            f"{source_info['sy_inc'][idx]:.6f},"
            f"{source_info['sz_inc'][idx]:.6f}){extra}",
            verbose,
        )


def _claim_stations(gd, stations, ni: int, nj: int, nk: int, parallel):
    local_st = resolve_stations(
        gd, stations, local_claim=True, global_shape=(ni, nj, nk)
    )
    station_parts = (
        parallel.allgather(local_st["stations"])
        if parallel is not None else [local_st["stations"]]
    )
    return merge_station_claims(station_parts, stations)


def _warn_receiver_lines(cfg: SimulationConfig, ni: int, nj: int,
                         nk: int) -> None:
    for line in cfg.receiver_lines:
        outside = 0
        for ipt in range(line.count):
            gi = line.start[0] + ipt * line.increment[0]
            gj = line.start[1] + ipt * line.increment[1]
            gk = line.start[2] + ipt * line.increment[2]
            if (gi < 0 or gi >= ni or gj < 0 or gj >= nj or
                    gk < 0 or gk >= nk):
                outside += 1
        if outside == 0 and line.count > 0:
            continue
        if outside == line.count:
            warnings.warn(
                f"receiver line {line.name!r} has no points inside "
                "calculation area; skipped",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            warnings.warn(
                f"receiver line {line.name!r}: {outside} of {line.count} "
                "points outside calculation area skipped",
                RuntimeWarning,
                stacklevel=2,
            )


def _prepare_boundary_data(cfg: SimulationConfig, inputs, md, dt: float,
                           parallel):
    boundary_params = (
        local_boundary_dict(cfg.boundaries, parallel.physical)
        if parallel is not None else cfg.boundaries.to_dict()
    )
    boundary_data = prepare_boundary(
        boundary_params, inputs, md, float(dt), parallel=parallel
    )
    return boundary_params, boundary_data


_SOURCE_FORCE_KEYS = ("Fx", "Fy", "Fz")
_SOURCE_MOMENT_KEYS = ("Mxx", "Myy", "Mzz", "Mxy", "Mxz", "Myz")


class _SourceWindowLoader:
    """Streams STF windows from host memory into persistent GPU buffers."""

    def __init__(self, source_data, reload_info, device_buffers):
        self.data = source_data
        self.info = reload_info
        self.device_buffers = device_buffers
        self.window_nt = int(source_data.stf_window_nt)
        if self.window_nt <= 0:
            raise RuntimeError("invalid source STF window length")
        self.num_here = int(source_data.total_number)
        self.max_stage = int(source_data.max_stage)
        self.row_width = self.window_nt * self.max_stage
        self.current_start = 0
        self.device = device_buffers["wave"].device
        self._pinned_warned = False
        self.active_keys = []
        if int(source_data.force_actived) == 1:
            self.active_keys.extend(_SOURCE_FORCE_KEYS)
        if int(source_data.moment_actived) == 1:
            self.active_keys.extend(_SOURCE_MOMENT_KEYS)

    def _build(self, it: int):
        return source_mod.build_source_stf_window(
            self.info["src_cfg"], self.data, self.info["grid"],
            self.info["t0"], self.info["dt"],
            self.info["rk_rhs_time"], int(it),
            mu3d=self.info["mu3d"],
            pin_memory=bool(torch.cuda.is_available()),
        )

    def _pin_arrays(self, arrays):
        if arrays is None:
            return None
        rows = arrays.get("active_rows") or []
        if not rows:
            return arrays
        out = {"active_rows": rows}
        for key in self.active_keys:
            if key not in arrays:
                continue
            src = arrays[key]
            if not torch.cuda.is_available():
                out[key] = src
                continue
            if bool(src.is_pinned()):
                out[key] = src
                continue
            try:
                pinned = torch.empty(
                    int(src.numel()), dtype=src.dtype, pin_memory=True
                )
                pinned.copy_(src)
                out[key] = pinned
            except RuntimeError:
                if not self._pinned_warned:
                    warnings.warn(
                        "could not allocate pinned source staging "
                        "memory; falling back to pageable host memory",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    self._pinned_warned = True
                out[key] = src
        return out

    def _build_pinned(self, it: int):
        return self._pin_arrays(self._build(int(it)))

    def _upload(self, arrays) -> None:
        if arrays is None:
            return
        rows = arrays.get("active_rows") or []
        if not rows:
            return
        nrows = len(rows)
        rows_t = torch.tensor(
            rows, dtype=torch.long, device=self.device
        )
        torch.cuda.synchronize(self.device)
        for key in self.active_keys:
            dst = self.device_buffers.get(f"source_{key}")
            if dst is None or int(dst.numel()) == 0:
                continue
            expected = self.num_here * self.row_width
            if int(dst.numel()) != expected:
                raise RuntimeError(
                    f"source STF buffer size mismatch for {key}: "
                    f"{int(dst.numel())} != {expected}"
                )
            src = arrays[key]
            if int(src.numel()) != nrows * self.row_width:
                raise RuntimeError(
                    f"source STF window size mismatch for {key}: "
                    f"{int(src.numel())} != {nrows * self.row_width}"
                )
            src_t = src.to(
                device=dst.device, dtype=dst.dtype, non_blocking=True
            ).view(nrows, self.row_width)
            dst.view(self.num_here, self.row_width).index_copy_(
                0, rows_t, src_t
            )
        torch.cuda.synchronize(self.device)

    def activate(self, sim) -> None:
        arrays = self._build_pinned(0)
        self._upload(arrays)
        arrays = None
        self.current_start = 0
        sim.set_source_window(0, True)

    def maybe_reload(self, sim, it: int) -> None:
        if not self.data.stf_windowed:
            return
        if it == self.current_start:
            return
        if it <= 0 or it % self.window_nt != 0:
            return
        arrays = self._build_pinned(int(it))
        self._upload(arrays)
        arrays = None
        self.current_start = int(it)
        sim.set_source_window(int(it), True)


def _gather_fault_final(local_tensor, parallel, meta):
    """Assemble the per-rank final fault fields into one global tensor."""
    from mpi4py import MPI

    comm = parallel.comm
    is_root = parallel.rank == 0
    gd = meta.get("_grid")
    local_payload = None
    if local_tensor is not None:
        arr = torch.as_tensor(local_tensor, dtype=torch.float32).cpu().numpy()
        local_payload = (
            arr,
            int(getattr(gd, "gk0", 0)),
            int(getattr(gd, "gj0", 0)),
            int(getattr(gd, "nk", arr.shape[-2])),
            int(getattr(gd, "nj", arr.shape[-1])),
        )
    parts = comm.gather(local_payload, root=0)
    if not is_root:
        return None
    nfault = None
    gnk = 0
    gnj = 0
    for part in parts:
        if part is None:
            continue
        arr, _, _, nk, nj = part
        if nfault is None:
            nfault = int(arr.shape[0])
        gnk = max(gnk, nk)
        gnj = max(gnj, nj)
    for part in parts:
        if part is None:
            continue
        arr, gk0, gj0, nk, nj = part
        gnk = max(gnk, gk0 + nk)
        gnj = max(gnj, gj0 + nj)
    if nfault is None:
        return None
    out = torch.zeros((nfault, 2, gnk, gnj), dtype=torch.float32)
    for part in parts:
        if part is None:
            continue
        arr, gk0, gj0, nk, nj = part
        out[:, :, gk0:gk0 + nk, gj0:gj0 + nj] = torch.from_numpy(arr)
    return out


def _run_solver_chunks(sim, cfg: SimulationConfig, fd_tables, dt: float,
                       steps: int, writers, parallel, meta,
                       levels: WaveLevels, source_loader=None,
                       collect_outputs: bool = True) -> None:
    try:
        chunk_steps = int(cfg.output.chunk_steps)
        halo = HaloExchange(sim, parallel)
        if not halo.active:
            halo = None
        for start in range(0, int(steps), chunk_steps):
            n = min(chunk_steps, int(steps) - start)
            for it in range(start, start + n):
                if source_loader is not None:
                    source_loader.maybe_reload(sim, it)
                run_time_step(sim, fd_tables, float(dt), it, levels,
                              halo=halo)
            local_chunk = sim.finish_chunk()
            if collect_outputs:
                local_chunk["fault_station_slots"] = list(
                    meta.get("_fault_station_slots", [])
                )
                chunk = gather_chunk_outputs(local_chunk, parallel, meta)
                if writers is not None and chunk is not None:
                    writers.write(chunk)
        if collect_outputs and hasattr(sim, "fault_final"):
            final_fault = sim.fault_final()
            if parallel is not None and parallel.size > 1:
                final_fault = _gather_fault_final(
                    final_fault, parallel, meta
                )
            if final_fault is not None and writers is not None:
                writers.write_fault_final(final_fault)
    finally:
        if writers is not None:
            writers.close()


def _run_simulation(cfg: SimulationConfig, verbose: int,
                    parallel: Optional[ParallelContext],
                    trial_steps: Optional[int] = None,
                    quiet: bool = False) -> Dict[str, Any]:
    t_start = time.perf_counter()
    is_root = parallel is None or parallel.rank == 0
    if quiet:
        set_log_enabled(False)
    else:
        set_log_enabled(is_root)
    log_info(f"running: {cfg.summary()}", verbose)
    if parallel is not None and not is_root:
        warnings.simplefilter("ignore")
    ni, nj, nk = cfg.grid.shape

    src_cfg, stations = _load_input_records(cfg)

    gd = prepare_grid(cfg, verbose=verbose, parallel=parallel)
    fd_tables = fd_mod.build_fd_tables(
        siz_iy=gd.nx, siz_iz=gd.nx * gd.ny
    )
    prepare_metric(cfg, gd, fd_tables=fd_tables, verbose=verbose,
                   parallel=parallel)
    inputs = SolverInputs.from_grid_and_fd(gd, fd_tables)
    md = prepare_medium(cfg, inputs, verbose=verbose, parallel=parallel)
    top_free_global = int(top_free_flag(cfg))
    fault_data = (
        prepare_fault(cfg, gd, md, top_free=top_free_global)
        if cfg.fault is not None else None
    )
    inputs.fault = fault_data

    dt, t0, steps = resolve_time(
        cfg, inputs, md, verbose=verbose, parallel=parallel
    )

    if cfg.source_file:
        source_info = _localize_sources(
            gd, src_cfg, ni, nj, nk, parallel, t0, dt, fd_tables, md=md,
            source_chunk_steps=_source_chunk_steps(),
        )
        inputs.source = source_info["data"].to_dict()
        _log_source_localization(cfg, src_cfg, source_info, verbose)
    else:
        src_data = _empty_source_data()
        source_info = {
            "data": src_data, "skipped": [], "located_indices": [],
            "reload": None,
        }
        inputs.source = src_data.to_dict()
    station_res = _claim_stations(gd, stations, ni, nj, nk, parallel)

    skipped_stations = list(station_res["skipped"])
    if skipped_stations:
        warnings.warn(
            "station(s) outside calculation area skipped: "
            + ", ".join(skipped_stations),
            RuntimeWarning,
            stacklevel=2,
        )
    _warn_receiver_lines(cfg, ni, nj, nk)

    log_detail(
        f"outputs: station_file={cfg.station_file or '<none>'}, "
        f"stations={len(stations)}, located={len(station_res['stations'])}, "
        f"skipped={len(skipped_stations)}, lines={len(cfg.receiver_lines)}, "
        f"snapshots={len(cfg.snapshots)}",
        verbose,
    )
    boundary_params, boundary_data = _prepare_boundary_data(
        cfg, inputs, md, float(dt), parallel
    )
    params = {
        "dt": float(dt),
        "steps": int(steps),
        "t0": float(t0),
        "boundary": boundary_params,
        "boundary_data": boundary_data,
        "stations": station_res["stations"],
        "lines": receiver_line_params(gd, cfg.receiver_lines),
        "snapshots": [snap.to_dict() for snap in cfg.snapshots],
        "chunk_steps": int(cfg.output.chunk_steps),
        "fault_stations": (
            fault_station_params(fault_data, gd, parallel)
            if fault_data is not None else []
        ),
        "top_free_global": int(top_free_global),
    }
    fault_stations_global = (
        fault_station_params(fault_data, gd, parallel, all_stations=True)
        if fault_data is not None else []
    )

    snapshot_bytes = estimate_snapshot_bytes(cfg, int(steps))
    log_info(
        f"estimated snapshot storage: "
        f"{snapshot_bytes / (1024.0 * 1024.0):.2f} MiB",
        verbose,
    )
    log_info("start solver ...", verbose)
    md.rho_to_slow()
    device_buffers = allocate_device_buffers(inputs, md, params)
    _check_core_abi()
    sim = _core.Simulation(inputs, md, params, device_buffers, ABI_VERSION)
    meta = sim.metadata()
    levels = WaveLevels.from_buffers(
        device_buffers, boundary_data, boundary_params,
        meta["ncmp"], int(inputs.nx), int(inputs.ny), int(inputs.nz),
        bounds=(gd.ni1, gd.ni2, gd.nj1, gd.nj2, gd.nk1, gd.nk2),
        ablexp_enabled=bool(boundary_data.get("is_enable_ablexp", 0)),
    )
    if levels.aux is not None:
        sim.set_levels(
            levels.pre, levels.tmp, levels.rhs, levels.end,
            levels.aux_pre, levels.aux_tmp, levels.aux_rhs,
            levels.aux_end,
        )
    else:
        sim.set_levels(levels.pre, levels.tmp, levels.rhs, levels.end)
    validate_metadata(meta)
    meta["_grid"] = gd
    meta["_fault_stations_global"] = fault_stations_global
    meta["_fault_station_slots"] = [
        int(st["slot"]) for st in params["fault_stations"]
    ]
    meta["_fault_station_coords"] = [
        (int(st["slot"]), float(st.get("x", 0.0)),
         float(st.get("y", 0.0)), float(st.get("z", 0.0)))
        for st in params["fault_stations"]
    ]
    meta = complete_parallel_metadata(meta, parallel)
    result = dict(meta)
    result["active_snapshots"] = len(meta["snapshots"])
    writers = (
        OutputWriters(cfg, meta, src_cfg)
        if is_root and trial_steps is None else None
    )
    src_data = source_info["data"]
    source_loader = None
    if src_data.stf_windowed:
        source_loader = _SourceWindowLoader(
            src_data, source_info["reload"], device_buffers
        )
        source_loader.activate(sim)
        log_detail(
            f"source STF window: total_steps={src_data.max_nt}, "
            f"window_steps={src_data.stf_window_nt}",
            verbose,
        )
    if trial_steps is not None:
        tune_steps = min(int(trial_steps), int(steps))
        torch.cuda.synchronize()
        if parallel is not None and parallel.size > 1:
            parallel.comm.Barrier()
        t_trial = time.perf_counter()
        _run_solver_chunks(
            sim, cfg, fd_tables, dt, tune_steps, None, parallel, meta,
            levels, source_loader=source_loader, collect_outputs=False,
        )
        torch.cuda.synchronize()
        local_elapsed = time.perf_counter() - t_trial
        if parallel is not None and parallel.size > 1:
            elapsed = parallel.allreduce_max(local_elapsed)
        else:
            elapsed = local_elapsed
        t_pre = time.perf_counter() - t_start
        return {
            "timings": {
                "preprocess": t_pre,
                "solve": elapsed,
                "total": t_pre + elapsed,
            }
        }
    t_preprocess = time.perf_counter() - t_start
    t_solve = time.perf_counter()
    _run_solver_chunks(
        sim, cfg, fd_tables, dt, steps, writers, parallel, meta, levels,
        source_loader=source_loader,
    )
    t_solve = time.perf_counter() - t_solve
    pg = sim.pgvad() if hasattr(sim, "pgvad") else None
    if parallel is None or parallel.size <= 1:
        if is_root and pg is not None and int(pg.numel()) > 0:
            write_pgvad_file(
                cfg.output.directory, pg,
                int(inputs.nx), int(inputs.ny), ni, nj,
                global_start=(int(gd.gi0), int(gd.gj0)),
            )
    else:
        local_pg = None
        if pg is not None and int(pg.numel()) > 0:
            local_pg = pg.detach().cpu().numpy()
        parts = parallel.comm.allgather((
            local_pg, int(inputs.ni), int(inputs.nj),
            int(gd.gi0), int(gd.gj0),
        ))
        if is_root and any(part[0] is not None for part in parts):
            gn_i, gn_j, _ = cfg.grid.shape
            full = torch.zeros(
                (15, gn_j + 6, gn_i + 6), dtype=torch.float32
            )
            for arr, lni, lnj, gi0, gj0 in parts:
                if arr is None:
                    continue
                t = torch.from_numpy(arr).reshape(15, lnj + 6, lni + 6)
                full[
                    :, gj0 + 3:gj0 + 3 + lnj, gi0 + 3:gi0 + 3 + lni
                ] = t[:, 3:3 + lnj, 3:3 + lni]
            write_pgvad_file(
                cfg.output.directory, full,
                gn_i + 6, gn_j + 6, gn_i, gn_j,
                global_start=(0, 0),
            )
    result["timings"] = {
        "preprocess": t_preprocess,
        "solve": t_solve,
        "total": t_preprocess + t_solve,
    }
    if is_root:
        log_info(
            f"timing: preprocess={t_preprocess:.4f}s, solve={t_solve:.4f}s, "
            f"total={t_preprocess + t_solve:.4f}s",
            verbose,
        )
        log_detail(
            f"result: receivers={len(result.get('receivers', []))}, "
            f"lines={len(result.get('lines', []))}, "
            f"snapshots={len(result.get('snapshots', []))}, "
            f"steps={result.get('steps')}, ncmp={result.get('ncmp')}",
            verbose,
        )
        log_diagnostic(
            f"output directory: {cfg.output.directory}, "
            f"medium_type={result.get('medium_type')}, "
            f"visco_type={result.get('visco_type')}, "
            f"active_snapshots={result.get('active_snapshots')}",
            verbose,
        )
    return result


def _auto_tune_steps(cfg: SimulationConfig) -> int:
    if cfg.parallel is None:
        return 20
    return int(cfg.parallel.auto_tune_steps)


def _trial_config(cfg: SimulationConfig) -> SimulationConfig:
    output = replace(
        cfg.output,
        export_grid=False,
        export_metric=False,
        export_medium=False,
    )
    return replace(cfg, output=output)


def _release_gpu_memory() -> None:
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass


def _run_trial_candidate(cfg: SimulationConfig, verbose: int, parallel,
                         tune_steps: int) -> float:
    trial_cfg = _trial_config(cfg)
    try:
        result = _run_simulation(
            trial_cfg, verbose, parallel,
            trial_steps=tune_steps, quiet=True,
        )
    finally:
        _release_gpu_memory()
    return float(result["timings"]["solve"])


def _select_auto_process_grid(cfg: SimulationConfig, size: int,
                              verbose: int, comm) -> Tuple[int, int, int]:
    tune_steps = _auto_tune_steps(cfg)
    if tune_steps <= 0:
        raise ValueError(
            "parallel.auto_tune_steps: must be > 0, got "
            f"{tune_steps}"
        )
    feasible, skipped = feasible_process_grids(
        cfg.grid.shape, size, cfg.boundaries
    )
    if not feasible:
        raise ValueError(
            "parallel.process_grid 'auto': no feasible [1, npy, npz] split "
            f"for grid {cfg.grid.shape} with {size} processes"
        )
    root = int(comm.Get_rank()) == 0
    set_log_enabled(root)
    timings = []
    for process_grid in feasible:
        parallel = ParallelContext.create(cfg, process_grid=process_grid)
        try:
            elapsed = _run_trial_candidate(
                cfg, verbose, parallel, tune_steps
            )
        finally:
            set_log_enabled(root)
        timings.append((process_grid, elapsed))
        if root:
            log_info(
                f"auto process grid: candidate {list(process_grid)} "
                f"time={elapsed:.6f} s",
                verbose,
            )
    best_grid, _ = min(timings, key=lambda item: item[1])
    payload = list(best_grid) if root else None
    selected = tuple(int(v) for v in comm.bcast(payload, root=0))
    partition = make_partition(
        cfg.grid.shape, size, cfg.boundaries,
        process_grid=selected,
    )
    lines = [f"auto_tune_steps: {tune_steps}"]
    for process_grid, elapsed in timings:
        lines.append(
            f"candidate {list(process_grid)}: time_s={elapsed:.6f}"
        )
    for process_grid, reason in skipped:
        lines.append(f"skipped {list(process_grid)}: {reason}")
    lines.append(f"selected_process_grid: {list(selected)}")
    lines.append(f"process_count: {partition.nprocs}")
    rank_lines = []
    for rank in range(partition.nprocs):
        ix, iy, iz = partition.coords(rank)
        gi0, gj0, gk0, ni, nj, nk = partition.block(ix, iy, iz)
        rank_lines.append(
            f"rank {rank}: coords=({ix}, {iy}, {iz}) "
            f"start=({gi0}, {gj0}, {gk0}) shape=({ni}, {nj}, {nk}) "
            f"points={ni * nj * nk}"
        )
    lines.extend(rank_lines)
    if root:
        for process_grid, reason in skipped:
            log_info(
                f"auto process grid: skipped {list(process_grid)}: {reason}",
                verbose,
            )
        log_info(
            f"auto process grid: selected {list(selected)}", verbose
        )
        for line in rank_lines:
            log_info(f"auto process grid: {line}", verbose)
        os.makedirs(cfg.output.directory, exist_ok=True)
        path = os.path.join(cfg.output.directory, "process_grid.txt")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    comm.Barrier()
    return selected


def run_simulation(cfg: SimulationConfig, verbose: int = 1) -> Dict[str, Any]:
    manual = None if cfg.parallel is None else cfg.parallel.process_grid
    if manual is not None:
        parallel = ParallelContext.create(cfg)
        return _run_simulation(cfg, verbose, parallel)
    if not mpi_launched():
        return _run_simulation(cfg, verbose, None)
    from mpi4py import MPI

    world = MPI.COMM_WORLD
    size = int(world.Get_size())
    if size <= 1:
        parallel = ParallelContext.create(cfg, process_grid=(1, 1, 1))
        return _run_simulation(cfg, verbose, parallel)
    selected = _select_auto_process_grid(cfg, size, verbose, world)
    parallel = ParallelContext.create(cfg, process_grid=selected)
    return _run_simulation(cfg, verbose, parallel)
