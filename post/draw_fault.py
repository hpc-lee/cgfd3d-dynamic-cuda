"""Plot dynamic-fault plane fields, fault-station traces, moment rate and PGV.

Fault maps use the actual fault-plane coordinates: the horizontal axis is
along-strike arc length and the vertical axis is depth (positive down).  Slip
variables are cumulative slip in m, velocity variables are slip rate in m/s,
and traction variables are shown in MPa.
"""

from __future__ import annotations

import io
import os

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from cgfd3d.config import load_config
from ._shared import to_plot_array
from .netcdf_io import (
    gather_fault,
    gather_fault_coord,
    gather_fault_final,
    gather_fault_stations,
    gather_pgvad,
)

_FAULT_TIME_VARS = (
    "Tn", "Ts1", "Ts2", "Vs", "Vs1", "Vs2",
    "Slip", "Slip1", "Slip2",
)
_FAULT_ALL_VARS = _FAULT_TIME_VARS + ("Peak_vs", "Init_t0")

_UNITS = {
    "Tn": ("MPa", 1.0e-6),
    "Ts1": ("MPa", 1.0e-6),
    "Ts2": ("MPa", 1.0e-6),
    "Vs": ("m/s", 1.0),
    "Vs1": ("m/s", 1.0),
    "Vs2": ("m/s", 1.0),
    "Slip": ("m", 1.0),
    "Slip1": ("m", 1.0),
    "Slip2": ("m", 1.0),
    "Peak_vs": ("m/s", 1.0),
    "Init_t0": ("s", 1.0),
}

_LABELS = {
    "Tn": "Normal traction",
    "Ts1": "Strike-slip traction",
    "Ts2": "Dip-slip traction",
    "Vs": "Slip rate",
    "Vs1": "Strike-slip rate",
    "Vs2": "Dip-slip rate",
    "Slip": "Slip",
    "Slip1": "Strike-slip",
    "Slip2": "Dip-slip",
    "Peak_vs": "Peak slip rate",
    "Init_t0": "Rupture time",
}


def _scaled(name: str, value):
    unit, scale = _UNITS.get(name, ("", 1.0))
    return value * scale, unit


def _fault_axes_km(parfnm: str, fault_id: int = 1):
    """Return along-strike arc distance and depth (positive down) in km."""
    geo = gather_fault_coord(parfnm, fault_id)
    x = to_plot_array(geo["x"]).astype(np.float64)
    y = to_plot_array(geo["y"]).astype(np.float64)
    z = to_plot_array(geo["z"]).astype(np.float64)
    dx = np.diff(x, axis=1)
    dy = np.diff(y, axis=1)
    seg = np.hypot(dx, dy)
    along = np.zeros_like(x)
    along[:, 1:] = np.cumsum(seg, axis=1)
    depth = -z
    return along / 1.0e3, depth / 1.0e3


def draw_fault(parfnm: str, output_dir: str, fault_id: int = 1,
               varnm: str = "Slip", nlayer: int | None = None,
               flag_print: int = 0, save_dir: str = ".",
               output_path: str | None = None, flag_km: int = 1,
               clrmp: str = "viridis", scl_caxis=None,
               overlay_init_t0: bool = False, init_t0_levels=None,
               flag_title: int = 1, savegif: int = 0, taut: float = 0.2,
               show: bool = False):
    """Plot one fault-plane variable against along-strike distance/depth.

    ``nlayer=None`` selects the final stored frame for time-dependent
    variables.  ``varnm`` may be any of ``Slip/Slip1/Slip2``,
    ``Vs/Vs1/Vs2``, ``Tn/Ts1/Ts2``, ``Peak_vs`` or ``Init_t0``.  Setting
    ``overlay_init_t0=True`` draws rupture-time contours on the map (normally
    used with ``varnm="Slip"``).  With ``savegif=1`` an animated GIF over all
    time frames is written as ``fault_i<id>_<varnm>.gif`` in ``save_dir``.
    Returns ``(fig, ax, frames)``.
    """
    fault_id = int(fault_id)
    varnm = str(varnm)
    if varnm not in _FAULT_ALL_VARS:
        raise ValueError(
            f"draw_fault: unsupported variable {varnm!r}; expected one of "
            + ", ".join(_FAULT_ALL_VARS)
        )
    if flag_km:
        unit_len = "km"
    else:
        unit_len = "m"
    s_km, depth_km = _fault_axes_km(parfnm, fault_id)
    # Keep coordinate arrays in the requested length unit.
    if flag_km:
        s_plot = s_km
        d_plot = depth_km
    else:
        s_plot = s_km * 1.0e3
        d_plot = depth_km * 1.0e3

    if varnm in ("Peak_vs", "Init_t0"):
        peak_vs, init_t0 = gather_fault_final(parfnm, output_dir, fault_id)
        data_2d = peak_vs if varnm == "Peak_vs" else init_t0
        time_series = None
        times = None
        data = data_2d
        time_val = None
    else:
        data, times = gather_fault(parfnm, output_dir, fault_id, varnm)
        time_series = data
        if nlayer is None:
            layer = int(times.numel()) - 1
        else:
            layer = int(nlayer) - 1
            if layer < 0 or layer >= int(times.numel()):
                raise ValueError(
                    f"draw_fault: nlayer out of range 1..{times.numel()}"
                )
        data = data_series = data[layer]
        time_val = float(times[layer])

    if overlay_init_t0 and varnm != "Init_t0":
        _, init_t0 = gather_fault_final(parfnm, output_dir, fault_id)
    else:
        init_t0 = None

    if savegif or flag_print:
        os.makedirs(save_dir, exist_ok=True)
    if varnm in _FAULT_TIME_VARS and savegif:
        nt = int(time_series.shape[0])
        layers = list(range(nt))
    else:
        layers = [None]

    fig, ax = plt.subplots()
    fig.patch.set_facecolor("white")
    cbar = None
    frames = []
    last_mesh = None
    unit, scale = _UNITS[varnm]
    for li, layer_idx in enumerate(layers):
        if layer_idx is None:
            frame = data
            title_t = time_val
        else:
            frame = time_series[layer_idx]
            title_t = float(times[layer_idx])
        ax.clear()
        arr = to_plot_array(frame).astype(np.float64) * scale
        if varnm == "Init_t0":
            arr = np.where(arr > 0.0, arr, np.nan)
        if scl_caxis is not None:
            mesh = ax.pcolormesh(
                s_plot, d_plot, arr, shading="auto", cmap=clrmap_for(clrmp),
                vmin=float(scl_caxis[0] * scale),
                vmax=float(scl_caxis[1] * scale),
            )
        else:
            mesh = ax.pcolormesh(
                s_plot, d_plot, arr, shading="auto", cmap=clrmap_for(clrmp)
            )
        last_mesh = mesh
        if init_t0 is not None:
            it = to_plot_array(init_t0)
            masked = np.ma.masked_where(it <= 0.0, it)
            if np.ma.count(masked) > 0:
                if init_t0_levels is None:
                    lo = float(np.ma.min(masked))
                    hi = float(np.ma.max(masked))
                    if hi > lo:
                        levels = np.linspace(lo, hi, 6)
                    else:
                        levels = [lo]
                else:
                    levels = init_t0_levels
                cs = ax.contour(
                    s_plot, d_plot, masked, levels=levels,
                    colors="k", linewidths=0.7,
                )
                ax.clabel(cs, fmt="%.2f", fontsize=7)
        ax.set_xlabel(f"Along-strike distance ({unit_len})")
        ax.set_ylabel(f"Depth ({unit_len})")
        ax.invert_yaxis()
        if flag_title:
            if title_t is None:
                ax.set_title(f"{varnm} ({unit})")
            else:
                ax.set_title(f"{varnm} ({unit}) at t = {title_t:.3f} s")
        if cbar is None:
            cbar = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label(f"{varnm} ({unit})")
        else:
            cbar.update_normal(mesh)
        fig.canvas.draw()
        if savegif:
            buf = io.BytesIO()
            fig.savefig(buf, format="png")
            buf.seek(0)
            frames.append(
                Image.open(buf).convert("P", palette=Image.ADAPTIVE)
            )
        is_last = (layer_idx is None) or (li == len(layers) - 1)
        if flag_print and is_last:
            out_path = output_path or os.path.join(
                save_dir, f"fault_i{fault_id}_{varnm}.png"
            )
            fig.savefig(out_path, dpi=120, bbox_inches="tight")
    if savegif and frames:
        out_gif = output_path or os.path.join(
            save_dir, f"fault_i{fault_id}_{varnm}.gif"
        )
        frames[0].save(
            out_gif, save_all=True, append_images=frames[1:],
            duration=int(taut * 1000), loop=0,
        )
    if show:
        plt.show()
    return fig, ax, frames


def clrmap_for(name: str):
    from ._shared import colormap
    return colormap(name)


def _component_list(varnm, available):
    if isinstance(varnm, (list, tuple)):
        comps = [str(v) for v in varnm]
    else:
        text = str(varnm).strip()
        if text.lower() == "all" or text == "":
            comps = [name for name in available]
        else:
            comps = [p.strip() for p in text.replace(",", " ").split() if p.strip()]
    bad = [c for c in comps if c not in available]
    if bad:
        raise ValueError(
            "unknown fault-station component(s): " + ", ".join(bad)
            + "; available: " + ", ".join(available)
        )
    if not comps:
        raise ValueError("at least one component is required")
    return comps


def draw_fault_stations(parfnm: str, output_dir: str, varnm="all",
                        startid: int = 1, endid: int | None = None,
                        flag_print: int = 0, out_dir: str = ".",
                        output_path: str | None = None,
                        combined: bool = False, show: bool = False,
                        normalize: bool = False):
    """Plot multi-component fault-station time histories.

    Traces are plotted in physical units (no normalization unless
    ``normalize=True``); tractions use MPa and slip uses m.  With
    ``combined=False`` one figure per station is produced (component traces
    stacked vertically) and returned as a list.  With ``combined=True`` a
    single figure has components as rows and stations as columns; if
    ``flag_print`` is set it is saved to ``output_path`` or
    ``<out_dir>/fault_stations.png``.  Traces are returned unchanged in
    physical units by :func:`gather_fault_stations`.
    """
    data = gather_fault_stations(parfnm, output_dir)
    time = to_plot_array(data["time"])
    names = list(data.get("station_name") or [])
    nsta = int(next(
        (to_plot_array(data[k]).shape[1]
         for k in _FAULT_TIME_VARS if k in data),
        len(names) or 1,
    ))
    if not names:
        names = [f"fault_station_{i + 1}" for i in range(nsta)]
    available = [k for k in _FAULT_TIME_VARS if k in data]
    comps = _component_list(varnm, available)
    if endid is None:
        endid = nsta
    if startid < 1 or endid > nsta or startid > endid:
        raise ValueError(
            f"fault station output has {nsta} stations, need range "
            f"{startid}..{endid}"
        )
    ids = list(range(startid - 1, endid))

    def plot_station(ax, idx, comp):
        y = to_plot_array(data[comp])[:, idx]
        y_scaled, unit = _scaled(comp, y)
        if normalize:
            maxabs = float(np.max(np.abs(y_scaled))) if y_scaled.size else 0.0
            if maxabs > 0.0:
                y_scaled = y_scaled / maxabs
        ax.plot(time, y_scaled, linewidth=1.0)
        ax.set_ylabel(f"{_LABELS.get(comp, comp)}\n({unit})")
        ax.grid(True, alpha=0.25)

    figs = []
    if combined:
        nrow, ncol = len(comps), len(ids)
        fig, axes = plt.subplots(
            nrow, ncol, figsize=(4.0 * ncol, 2.2 * nrow),
            sharex=True, squeeze=False,
        )
        fig.patch.set_facecolor("white")
        for ic, comp in enumerate(comps):
            for js, idx in enumerate(ids):
                ax = axes[ic, js]
                plot_station(ax, idx, comp)
                if ic == 0:
                    ax.set_title(names[idx])
                if ic == nrow - 1:
                    ax.set_xlabel("Time (s)")
        fig.tight_layout()
        if flag_print:
            os.makedirs(out_dir, exist_ok=True)
            path = output_path or os.path.join(
                out_dir, "fault_stations.png"
            )
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            fig.savefig(path, dpi=110, bbox_inches="tight")
        figs.append(fig)
    else:
        for idx in ids:
            fig, axes = plt.subplots(
                len(comps), 1, figsize=(8.0, 1.8 * len(comps)),
                sharex=True, squeeze=False,
            )
            fig.patch.set_facecolor("white")
            for ic, comp in enumerate(comps):
                ax = axes[ic, 0]
                plot_station(ax, idx, comp)
                if ic == 0:
                    ax.set_title(
                        f"Fault station {names[idx]} "
                        f"({idx - (startid - 1) + startid})"
                    )
                if ic == len(comps) - 1:
                    ax.set_xlabel("Time (s)")
            fig.tight_layout()
            if flag_print:
                os.makedirs(out_dir, exist_ok=True)
                fig.savefig(
                    os.path.join(out_dir, f"fault_station_{names[idx]}.png"),
                    dpi=110, bbox_inches="tight",
                )
            figs.append(fig)
    if show:
        plt.show()
    return figs


def moment_rate(parfnm: str, output_dir: str, fault_id: int = 1,
                varnm: str = "Vs", rho: float | None = None,
                vs: float | None = None, plot: bool = False,
                flag_print: int = 0, save_dir: str = ".",
                output_path: str | None = None, show: bool = False):
    """Compute moment rate ``M(t)=sum(mu*jac*dh^2*Vs(t))`` and M0/Mw.

    Returns a dictionary with ``time``, ``moment_rate`` (N m/s),
    ``cumulative_moment`` (N m), ``M0`` (N m), ``Mw`` and ``figure``
    (matplotlib figure when ``plot`` or ``flag_print`` is true, else None).
    ``M0`` is computed from the final cumulative slip field when available
    (otherwise from the time integral of the moment rate).
    """
    cfg = load_config(parfnm)
    if cfg.fault is None:
        raise ValueError("moment_rate: configuration has no fault section")
    fault_id = int(fault_id)
    data_vs, times = gather_fault(
        parfnm, output_dir, fault_id, varnm
    )
    _, init_t0 = gather_fault_final(parfnm, output_dir, fault_id)
    geo = gather_fault_coord(parfnm, fault_id)
    jac = to_plot_array(geo["jac"]).astype(np.float64)
    vs_arr = to_plot_array(data_vs).astype(np.float64)
    if varnm == "Vs":
        slip_arr = None
        try:
            slip_arr, _ = gather_fault(
                parfnm, output_dir, fault_id, "Slip"
            )
            slip_arr = to_plot_array(slip_arr).astype(np.float64)
        except (FileNotFoundError, ValueError):
            pass
    else:
        slip_arr = None
    dh = float(cfg.grid.fault_interval)
    if dh <= 0.0:
        raise ValueError(
            "moment_rate: grid.fault_interval must be positive for "
            "fault plane cell area"
        )
    if rho is None or vs is None:
        hom = cfg.medium.homogeneous or {}
        if rho is None:
            if "rho" not in hom:
                raise ValueError(
                    "moment_rate: medium rho unavailable; pass rho"
                )
            rho = float(hom["rho"])
        if vs is None:
            if "vs" not in hom:
                raise ValueError(
                    "moment_rate: medium vs unavailable; pass vs"
                )
            vs = float(hom["vs"])
    mu = float(rho) * float(vs) ** 2
    weight = mu * jac * (dh * dh)
    mt = np.array(
        [float(np.sum(weight * vs_arr[i])) for i in range(vs_arr.shape[0])],
        dtype=np.float64,
    )
    t = to_plot_array(times).astype(np.float64)
    cum = np.zeros_like(mt)
    if len(t) > 1:
        cum[1:] = np.cumsum(0.5 * (mt[1:] + mt[:-1]) * np.diff(t))
    if slip_arr is not None and slip_arr.shape[0] > 0:
        M0 = float(np.sum(weight * slip_arr[-1]))
    else:
        M0 = float(cum[-1]) if len(cum) else 0.0
    Mw = (
        float((2.0 / 3.0) * (np.log10(M0) - 9.1))
        if M0 > 0.0 else float("-inf")
    )
    fig = None
    if plot or flag_print:
        fig, ax1 = plt.subplots()
        fig.patch.set_facecolor("white")
        ax1.plot(t, mt / 1.0e6, color="tab:blue", linewidth=1.2)
        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("Moment rate (MN m/s)")
        ax1.grid(True, alpha=0.25)
        ax2 = ax1.twinx()
        ax2.plot(t, cum / 1.0e18, color="tab:red", linestyle="--",
                 linewidth=1.0)
        ax2.set_ylabel("Cumulative moment (10$^{18}$ N m)")
        ax1.set_title(f"Moment rate and cumulative moment (Mw={Mw:.2f})")
        if flag_print:
            os.makedirs(save_dir, exist_ok=True)
            path = output_path or os.path.join(save_dir, "moment_rate.png")
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            fig.savefig(path, dpi=110, bbox_inches="tight")
        if show:
            plt.show()
    return {
        "time": t,
        "moment_rate": mt,
        "cumulative_moment": cum,
        "M0": M0,
        "Mw": Mw,
        "figure": fig,
    }


def draw_pgvad(output_dir: str, varnm: str = "PGV", px: int = 0,
               py: int = 0, pz: int = 0, flag_km: int = 1,
               flag_print: int = 0, save_dir: str = ".",
               output_path: str | None = None, clrmp: str = "jet",
               scl_caxis=None, flag_title: int = 1, show: bool = False):
    """Plot a free-surface PGV/PGA/PGD variable using physical x/y coords."""
    arr, x, y = gather_pgvad(
        output_dir, varnm, px=px, py=py, pz=pz,
        physical_only=True, return_coords=True,
    )
    xp, yp = to_plot_array(x), to_plot_array(y)
    av = to_plot_array(arr)
    if flag_km:
        xp = xp / 1.0e3
        yp = yp / 1.0e3
        unit = "km"
    else:
        unit = "m"
    if varnm.startswith("PGD"):
        v_unit = "m"
    elif varnm.startswith("PGA"):
        v_unit = "m/s$^2$"
    else:
        v_unit = "m/s"
    fig, ax = plt.subplots()
    fig.patch.set_facecolor("white")
    if scl_caxis is not None:
        mesh = ax.pcolormesh(
            xp, yp, av, shading="auto", cmap=clrmap_for(clrmp),
            vmin=scl_caxis[0], vmax=scl_caxis[1],
        )
    else:
        mesh = ax.pcolormesh(
            xp, yp, av, shading="auto", cmap=clrmap_for(clrmp)
        )
    ax.set_xlabel(f"X ({unit})")
    ax.set_ylabel(f"Y ({unit})")
    if flag_title:
        ax.set_title(f"Free-surface {varnm}")
    fig.colorbar(mesh, ax=ax, label=f"{varnm} ({v_unit})")
    if flag_print:
        os.makedirs(save_dir, exist_ok=True)
        path = output_path or os.path.join(save_dir, f"{varnm}.png")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fig.savefig(path, dpi=120, bbox_inches="tight")
    if show:
        plt.show()
    return fig, ax
