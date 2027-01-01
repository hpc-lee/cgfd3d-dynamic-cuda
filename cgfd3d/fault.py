"""Dynamic fault preparation: coefficients, initial stress, and stations."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

from .boundary import top_free_flag
from .io.fault import read_initial_stress, read_fault_geometry
from .numeric import f32

FAULT_OUTPUT_NAMES = (
    "Tn", "Ts1", "Ts2", "Vs", "Vs1", "Vs2",
    "Slip", "Slip1", "Slip2", "Peak_vs", "Init_t0",
)

# Coefficient arrays stored per fault in the CUDA compatibility structs.
FAULT_PLANE_MATRICES = (
    "D21_1", "D22_1", "D23_1", "D31_1", "D32_1", "D33_1",
    "D21_2", "D22_2", "D23_2", "D31_2", "D32_2", "D33_2",
    "matPlus2Min1", "matPlus2Min2", "matPlus2Min3",
    "matPlus2Min4", "matPlus2Min5",
    "matMin2Plus1", "matMin2Plus2", "matMin2Plus3",
    "matMin2Plus4", "matMin2Plus5",
    "matT1toVx_Min", "matVytoVx_Min", "matVztoVx_Min",
    "matT1toVx_Plus", "matVytoVx_Plus", "matVztoVx_Plus",
)
FAULT_FACE_MATRICES = (
    "matVx2Vz1", "matVy2Vz1", "matVx2Vz2", "matVy2Vz2",
    "matPlus2Min1f", "matPlus2Min2f", "matPlus2Min3f",
    "matMin2Plus1f", "matMin2Plus2f", "matMin2Plus3f",
    "matT1toVxf_Min", "matVytoVxf_Min",
    "matT1toVxf_Plus", "matVytoVxf_Plus",
)
FAULT_VECTOR_ARRAYS = ("vec_n", "vec_s1", "vec_s2")
FAULT_STATE_FLOATS = ("T0x", "T0y", "T0z", "mu_s", "mu_d", "Dc", "C0")
FAULT_TEMP_FLOATS = ("tTn", "tTs1", "tTs2")
FAULT_MASK_INTS = (
    "united", "faultgrid", "rup_index_y", "rup_index_z",
    "flag_rup", "init_t0_flag",
)

HAVE_GEOMETRY = "geometry"


@dataclass
class FaultRuntime:
    number_fault: int
    x_indices: List[int]
    method: int
    is_free: int
    io_skip: int
    ny: int
    nz: int
    nj: int
    nk: int
    nj1: int
    nk1: int
    tensors: Dict[str, torch.Tensor] = field(default_factory=dict)
    stations: List[Dict[str, Any]] = field(default_factory=list)
    source_tags: Optional[Tuple[str, ...]] = None


def _f32(x):
    return torch.as_tensor(x, dtype=torch.float32)


def _stack(v):
    return torch.stack(v, dim=-1)


def _inv3x3(m: torch.Tensor) -> torch.Tensor:
    """Batched 3x3 inverse matching the reference double-precision determinant."""
    md = m.to(torch.float64)
    a00 = md[..., 1, 1] * md[..., 2, 2] - md[..., 2, 1] * md[..., 1, 2]
    a01 = md[..., 2, 1] * md[..., 0, 2] - md[..., 0, 1] * md[..., 2, 2]
    a02 = md[..., 0, 1] * md[..., 1, 2] - md[..., 0, 2] * md[..., 1, 1]
    a10 = md[..., 1, 2] * md[..., 2, 0] - md[..., 1, 0] * md[..., 2, 2]
    a11 = md[..., 0, 0] * md[..., 2, 2] - md[..., 2, 0] * md[..., 0, 2]
    a12 = md[..., 1, 0] * md[..., 0, 2] - md[..., 0, 0] * md[..., 1, 2]
    a20 = md[..., 1, 0] * md[..., 2, 1] - md[..., 1, 1] * md[..., 2, 0]
    a21 = md[..., 2, 0] * md[..., 0, 1] - md[..., 0, 0] * md[..., 2, 1]
    a22 = md[..., 0, 0] * md[..., 1, 1] - md[..., 0, 1] * md[..., 1, 0]
    det = a00 * md[..., 0, 0] + a01 * md[..., 1, 0] + a02 * md[..., 2, 0]
    inv_det = 1.0 / det
    out = torch.stack([
        torch.stack([a00, a01, a02], dim=-1),
        torch.stack([a10, a11, a12], dim=-1),
        torch.stack([a20, a21, a22], dim=-1),
    ], dim=-2)
    return (out * inv_det[..., None, None]).to(torch.float32)


def _matmul3(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # Explicit term order approximates the reference scalar accumulation.
    out = []
    for i in range(3):
        row = []
        for j in range(3):
            val = a[..., i, 0] * b[..., 0, j]
            val = val + a[..., i, 1] * b[..., 1, j]
            val = val + a[..., i, 2] * b[..., 2, j]
            row.append(val)
        out.append(torch.stack(row, dim=-1))
    return torch.stack(out, dim=-2)


def _norm3(v: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(v[..., 0] * v[..., 0]
                      + v[..., 1] * v[..., 1]
                      + v[..., 2] * v[..., 2])


def _cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.stack([
        a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
        a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
        a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
    ], dim=-1)


def _isotropic_D(e_m: torch.Tensor, e_n: torch.Tensor,
                 lam: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    # e_m/e_n: (..., 3) metric vectors, i = physical component index.
    outer_mn = e_m[..., :, None] * e_n[..., None, :]
    outer_nm = e_m[..., None, :] * e_n[..., :, None]
    dot = (e_m * e_n).sum(dim=-1)
    eye = torch.eye(3, dtype=torch.float32)
    return lam[..., None, None] * outer_mn + mu[..., None, None] * (
        dot[..., None, None] * eye + outer_nm
    )


def _compute_coefficients(gd, md, fault_cfg, top_free: bool):
    """Compute per-fault coefficient tensors on the local CPU grid."""
    F = len(fault_cfg.x_index)
    nj, nk = int(gd.nj), int(gd.nk)
    ny, nz = int(gd.ny), int(gd.nz)
    nj1, nk1 = int(gd.nj1), int(gd.nk1)
    gnj, gnk = int(gd.global_nj), int(gd.global_nk)
    gj0, gk0 = int(gd.gj0), int(gd.gk0)

    out: Dict[str, torch.Tensor] = {}
    for key in FAULT_PLANE_MATRICES:
        out[key] = torch.zeros((F, nz, ny, 9), dtype=torch.float32)
    for key in FAULT_FACE_MATRICES:
        out[key] = torch.zeros((F, ny, 9), dtype=torch.float32)
    for key in FAULT_VECTOR_ARRAYS:
        out[key] = torch.zeros((F, nz, ny, 3), dtype=torch.float32)
    for key in ("x_et", "y_et", "z_et"):
        out[key] = torch.zeros((F, nz, ny), dtype=torch.float32)
    for key in ("rho_f", "lam_f", "mu_f"):
        out[key] = torch.zeros((F, 2, nz, ny), dtype=torch.float32)

    metric_xy = {
        name: getattr(gd, name)
        for name in (
            "jac", "xi_x", "xi_y", "xi_z",
            "eta_x", "eta_y", "eta_z",
            "zeta_x", "zeta_y", "zeta_z",
        )
    }
    md_rho = md.raw_component("rho")
    md_lam = md.raw_component("lambda")
    md_mu = md.raw_component("mu")

    boxes = fault_cfg.grid
    x_indices = list(fault_cfg.x_index)
    ghost_x = int(getattr(gd, "ni1", 3))
    ghost_z = int(getattr(gd, "nk1", 3))
    if ghost_x <= 0 or ghost_z <= 0:
        raise ValueError(
            f"invalid grid ghost counts: ghost_x={ghost_x}, ghost_z={ghost_z}"
        )
    for fid, x_index in enumerate(x_indices):
        i_arr = x_index + ghost_x
        if i_arr < 0 or i_arr >= int(gd.nx):
            raise ValueError(
                f"fault x index {x_index} is outside local grid block"
            )
        jac = metric_xy["jac"][:, :, i_arr]
        e1 = _stack([
            metric_xy["xi_x"][:, :, i_arr],
            metric_xy["xi_y"][:, :, i_arr],
            metric_xy["xi_z"][:, :, i_arr],
        ])
        e2 = _stack([
            metric_xy["eta_x"][:, :, i_arr],
            metric_xy["eta_y"][:, :, i_arr],
            metric_xy["eta_z"][:, :, i_arr],
        ])
        e3 = _stack([
            metric_xy["zeta_x"][:, :, i_arr],
            metric_xy["zeta_y"][:, :, i_arr],
            metric_xy["zeta_z"][:, :, i_arr],
        ])
        rho = md_rho[:, :, i_arr].clone()
        lam = md_lam[:, :, i_arr].clone()
        mu = md_mu[:, :, i_arr].clone()
        for side in (0, 1):
            out["rho_f"][fid, side] = rho
            out["lam_f"][fid, side] = lam
            out["mu_f"][fid, side] = mu

        D = {}
        for m_idx, em in enumerate((e1, e2, e3), start=1):
            for n_idx, en in enumerate((e1, e2, e3), start=1):
                D[(m_idx, n_idx)] = (
                    _isotropic_D(em, en, lam, mu)
                    * jac[..., None, None]
                )

        D11_1, D12_1, D13_1 = D[(1, 1)], D[(1, 2)], D[(1, 3)]
        D21_1, D22_1, D23_1 = D[(2, 1)], D[(2, 2)], D[(2, 3)]
        D31_1, D32_1, D33_1 = D[(3, 1)], D[(3, 2)], D[(3, 3)]
        D11_2, D12_2, D13_2 = D11_1, D12_1, D13_1
        D21_2, D22_2, D23_2 = D21_1, D22_1, D23_1
        D31_2, D32_2, D33_2 = D31_1, D32_1, D33_1

        for key, mat in (
            ("D21_1", D21_1), ("D22_1", D22_1), ("D23_1", D23_1),
            ("D31_1", D31_1), ("D32_1", D32_1), ("D33_1", D33_1),
            ("D21_2", D21_2), ("D22_2", D22_2), ("D23_2", D23_2),
            ("D31_2", D31_2), ("D32_2", D32_2), ("D33_2", D33_2),
        ):
            out[key][fid] = mat.reshape(nz, ny, 9)

        invD11_1 = _inv3x3(D11_1)
        invD11_2 = _inv3x3(D11_2)
        mats = {
            "matMin2Plus1": _matmul3(invD11_2, D11_1),
            "matMin2Plus2": _matmul3(invD11_2, D12_1),
            "matMin2Plus3": _matmul3(invD11_2, D13_1),
            "matMin2Plus4": _matmul3(invD11_2, D12_2),
            "matMin2Plus5": _matmul3(invD11_2, D13_2),
            "matPlus2Min1": _matmul3(invD11_1, D11_2),
            "matPlus2Min2": _matmul3(invD11_1, D12_2),
            "matPlus2Min3": _matmul3(invD11_1, D13_2),
            "matPlus2Min4": _matmul3(invD11_1, D12_1),
            "matPlus2Min5": _matmul3(invD11_1, D13_1),
            "matT1toVx_Min": invD11_1,
            "matVytoVx_Min": _matmul3(invD11_1, D12_1),
            "matVztoVx_Min": _matmul3(invD11_1, D13_1),
            "matT1toVx_Plus": invD11_2,
            "matVytoVx_Plus": _matmul3(invD11_2, D12_2),
            "matVztoVx_Plus": _matmul3(invD11_2, D13_2),
        }
        for key, mat in mats.items():
            out[key][fid] = mat.reshape(nz, ny, 9)

        metric_mat = torch.stack([e1, e2, e3], dim=-2)
        m_inv = _inv3x3(metric_mat)
        x_et = m_inv[..., 0, 1]
        y_et = m_inv[..., 1, 1]
        z_et = m_inv[..., 2, 1]
        out["x_et"][fid] = x_et
        out["y_et"][fid] = y_et
        out["z_et"][fid] = z_et
        vec_s1 = torch.stack([x_et, y_et, z_et], dim=-1)
        s1_norm = _norm3(vec_s1)[..., None]
        vec_s1 = vec_s1 / s1_norm
        vec_n = e1 / _norm3(e1)[..., None]
        vec_s2 = _cross(vec_n, vec_s1)
        out["vec_n"][fid] = vec_n
        out["vec_s1"][fid] = vec_s1
        out["vec_s2"][fid] = vec_s2

        # Free-surface conversion matrices at the global top face.
        k_top = ghost_z + (gnk - 1 - gk0)
        if 0 <= k_top < nz:
            sl = slice(k_top, k_top + 1)
            D11_1_t = D11_1[sl]
            D12_1_t = D12_1[sl]
            D13_1_t = D13_1[sl]
            D11_2_t = D11_2[sl]
            D12_2_t = D12_2[sl]
            D13_2_t = D13_2[sl]
            D31_1_t = D31_1[sl]
            D32_1_t = D32_1[sl]
            D33_1_t = D33_1[sl]
            D31_2_t = D31_2[sl]
            D32_2_t = D32_2[sl]
            D33_2_t = D33_2[sl]
            mu_t = mu[sl]
            e1_t, e2_t, e3_t = e1[sl], e2[sl], e3[sl]
            x_et_t, y_et_t, z_et_t = x_et[sl], y_et[sl], z_et[sl]

            matVx2Vz1 = _matmul3(_inv3x3(D33_1_t), -D31_1_t)
            matVy2Vz1 = _matmul3(_inv3x3(D33_1_t), -D32_1_t)
            matVx2Vz2 = _matmul3(_inv3x3(D33_2_t), -D31_2_t)
            matVy2Vz2 = _matmul3(_inv3x3(D33_2_t), -D32_2_t)

            vec_n_t = e1_t
            vec_s1_t = torch.stack([x_et_t, y_et_t, z_et_t], dim=-1)
            vec_s2_t = _cross(vec_n_t, vec_s1_t)
            vec_s2_t = vec_s2_t / _norm3(vec_s2_t)[..., None]
            h1 = (vec_s2_t[..., 0] * e1_t[..., 0]
                  + vec_s2_t[..., 1] * e1_t[..., 1]
                  + vec_s2_t[..., 2] * e1_t[..., 2])
            h2 = (vec_s2_t[..., 0] * e2_t[..., 0]
                  + vec_s2_t[..., 1] * e2_t[..., 1]
                  + vec_s2_t[..., 2] * e2_t[..., 2])
            h3 = (vec_s2_t[..., 0] * e3_t[..., 0]
                  + vec_s2_t[..., 1] * e3_t[..., 1]
                  + vec_s2_t[..., 2] * e3_t[..., 2])
            norm_n = _norm3(vec_n_t)
            h1 = h1 / norm_n
            h2 = h2 / norm_n
            h3 = h3 / norm_n
            tov = vec_s2_t[..., :, None] * vec_n_t[..., None, :]
            D11_13 = mu_t[..., None, None] * h1[..., None, None] * tov
            D12_13 = mu_t[..., None, None] * h2[..., None, None] * tov
            D13_13 = mu_t[..., None, None] * h3[..., None, None] * tov
            D11_1f = D11_1_t + D11_13
            D12_1f = D12_1_t + D12_13
            D13_1f = D13_1_t + D13_13
            D11_2f = D11_2_t + D11_13
            D12_2f = D12_2_t + D12_13
            D13_2f = D13_2_t + D13_13

            matVx1_free = D11_1f + _matmul3(D13_1f, matVx2Vz1)
            matVy1_free = D12_1f + _matmul3(D13_1f, matVy2Vz1)
            matVx2_free = D11_2f + _matmul3(D13_2f, matVx2Vz2)
            matVy2_free = D12_2f + _matmul3(D13_2f, matVy2Vz2)

            inv1 = _inv3x3(matVx1_free)
            inv2 = _inv3x3(matVx2_free)
            matPlus2Min1f = _matmul3(inv1, matVx2_free)
            matPlus2Min2f = _matmul3(inv1, matVy2_free)
            matPlus2Min3f = _matmul3(inv1, matVy1_free)
            matMin2Plus1f = _matmul3(inv2, matVx1_free)
            matMin2Plus2f = _matmul3(inv2, matVy1_free)
            matMin2Plus3f = _matmul3(inv2, matVy2_free)

            for key, mat in (
                ("matVx2Vz1", matVx2Vz1), ("matVy2Vz1", matVy2Vz1),
                ("matVx2Vz2", matVx2Vz2), ("matVy2Vz2", matVy2Vz2),
                ("matPlus2Min1f", matPlus2Min1f),
                ("matPlus2Min2f", matPlus2Min2f),
                ("matPlus2Min3f", matPlus2Min3f),
                ("matMin2Plus1f", matMin2Plus1f),
                ("matMin2Plus2f", matMin2Plus2f),
                ("matMin2Plus3f", matMin2Plus3f),
                ("matT1toVxf_Min", inv1),
                ("matVytoVxf_Min", matPlus2Min3f),
                ("matT1toVxf_Plus", inv2),
                ("matVytoVxf_Plus", matMin2Plus3f),
            ):
                out[key][fid] = mat[0].reshape(ny, 9)
    return out


def _read_fault_stations(path: str, nfault: int) -> List[Dict[str, Any]]:
    if not path:
        return []
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            raise ValueError("fault station file must contain a JSON object")
        ctype = str(raw.get("coordinate_type", "index"))
        if ctype not in ("index",):
            raise ValueError(
                "fault station coordinate_type must be 'index' "
                "(fractional zero-based fault-plane j,k indices)"
            )
        items = raw.get("stations")
        if not isinstance(items, list):
            raise ValueError("fault station file: stations must be a list")
        out = []
        for idx, st in enumerate(items):
            if not isinstance(st, dict):
                raise ValueError(f"fault station[{idx}] must be an object")
            name = str(st.get("name", f"fault_recv{idx + 1}"))
            fid = int(st.get("fault", 0))
            if fid < 0 or fid >= nfault:
                raise ValueError(
                    f"fault station {name!r}: fault index {fid} outside "
                    f"[0, {nfault})"
                )
            y = float(st.get("y", st.get("y_index", 0.0)))
            z = float(st.get("z", st.get("z_index", 0.0)))
            if y < 0.0 or z < 0.0:
                raise ValueError(
                    f"fault station {name!r}: indices must be >= 0"
                )
            out.append({"name": name, "fault": fid, "y": y, "z": z})
        return out
    # Legacy text format: first non-comment line is count, then
    # ``name fault_id y z`` with 1-based fault id and grid indices.
    lines = []
    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            text = raw_line.strip()
            if not text or text.startswith("#"):
                continue
            lines.append(text)
    if not lines:
        return []
    count = int(lines[0].split()[0])
    out = []
    for idx in range(min(count, len(lines) - 1)):
        parts = lines[idx + 1].split()
        if len(parts) < 4:
            raise ValueError(
                f"fault station file {path}: malformed line {idx + 1}"
            )
        name = parts[0]
        fid = int(parts[1]) - 1
        y = float(parts[2]) - 1.0
        z = float(parts[3]) - 1.0
        if fid < 0 or fid >= nfault:
            raise ValueError(
                f"fault station {name!r}: fault index {fid + 1} outside "
                f"[1, {nfault}]"
            )
        out.append({"name": name, "fault": fid, "y": y, "z": z})
    return out


def prepare_fault(cfg, gd, md, top_free=None) -> Optional[FaultRuntime]:
    fault_cfg = cfg.fault
    if fault_cfg is None:
        return None
    F = len(fault_cfg.x_index)
    if F > 5:
        raise ValueError(
            f"fault: at most 5 fault planes are supported, got {F}"
        )
    nj, nk = int(gd.nj), int(gd.nk)
    ny, nz = int(gd.ny), int(gd.nz)
    nj1, nk1 = int(gd.nj1), int(gd.nk1)
    if int(gd.gi0) != 0 or int(gd.ni) != int(gd.global_ni):
        raise ValueError(
            "dynamic fault simulations require one process in x"
        )
    if top_free is None:
        top_free = int(top_free_flag(cfg))
    else:
        top_free = int(bool(top_free))
    ghost = int(gd.nj1)
    if ghost <= 0 or not (
        int(gd.ni1) == ghost and int(gd.nk1) == ghost
        and int(gd.nx - 1 - gd.ni2) == ghost
        and int(gd.ny - 1 - gd.nj2) == ghost
        and int(gd.nz - 1 - gd.nk2) == ghost
    ):
        raise ValueError(
            "fault requires the same positive ghost count on all sides; "
            f"got ni1={gd.ni1}, nj1={gd.nj1}, nk1={gd.nk1}"
        )
    pml_layers = []
    for side_name in (
        "x_left", "x_right", "y_front", "y_back", "z_bottom", "z_top"
    ):
        side = getattr(cfg.boundaries, side_name)
        if str(side.type).lower() in ("cfspml", "ablexp"):
            pml_layers.append(int(side.number_of_layers))
    if any(n <= 0 for n in pml_layers):
        raise ValueError(
            "cfspml/ablexp boundary layers must be positive: "
            f"{pml_layers}"
        )
    max_pml = max(pml_layers) if pml_layers else 0
    # Non-rupturing boundary width derived from PML layers plus one ghost
    # buffer, replacing the old hard-coded 40.
    boundary_width = max_pml + ghost
    gnj, gnk = int(gd.global_nj), int(gd.global_nk)
    if gnj <= 2 * boundary_width or gnk <= boundary_width + ghost:
        raise ValueError(
            "grid too small for derived fault boundary width "
            f"{boundary_width} (nj={gnj}, nk={gnk}, max_pml={max_pml}, "
            f"ghost={ghost})"
        )
    out = _compute_coefficients(gd, md, fault_cfg, bool(top_free))

    # Initial stress and fault-plane state on the local physical block.
    for key in FAULT_STATE_FLOATS:
        out[key] = torch.zeros((F, nz, ny), dtype=torch.float32)
    for key in FAULT_TEMP_FLOATS:
        out[key] = torch.zeros((F, nz, ny), dtype=torch.float32)
    for key in FAULT_MASK_INTS:
        out[key] = torch.zeros((F, nz, ny), dtype=torch.int32)
    out["output"] = torch.zeros((F, 11, nz, ny), dtype=torch.float32)
    out["output"][:, 10] = f32(-9999.9)

    gj0, gk0 = int(gd.gj0), int(gd.gk0)
    gnj, gnk = int(gd.global_nj), int(gd.global_nk)
    gj_arr = torch.arange(gj0, gj0 + nj, dtype=torch.int64)
    gk_arr = torch.arange(gk0, gk0 + nk, dtype=torch.int64)
    for fid in range(F):
        stress_path = os.path.join(
            fault_cfg.initial_stress_directory,
            f"init_stress_{fid + 1}.nc",
        )
        stress = read_initial_stress(stress_path, gnj, gnk)
        # Copy physical local window into array indices [3:3+nk, 3:3+nj].
        sl = (slice(nk1, nk1 + nk), slice(nj1, nj1 + nj))
        for key, src in (
            ("T0x", "Tx"), ("T0y", "Ty"), ("T0z", "Tz"),
            ("mu_s", "mu_s"), ("mu_d", "mu_d"),
            ("Dc", "Dc"), ("C0", "C0"),
        ):
            out[key][fid][sl] = stress[src][gk0:gk0 + nk, gj0:gj0 + nj]

        # Initial local traction outputs.
        j1, j2, k1, k2 = fault_cfg.grid[fid]
        gy = gj_arr[None, :]   # (1, nj) global physical j index
        gz = gk_arr[:, None]   # (nk, 1) global physical k index
        rup_y = (~((gy <= j1 + ghost) | (gy >= j2 - ghost))).to(torch.int32)
        rup_z = (~((gz <= k1 + ghost) | (gz >= k2 - ghost))).to(torch.int32)
        faultgrid = (
            ((gy >= j1 + ghost) & (gy <= j2 - ghost))
            & ((gz >= k1 + ghost) & (gz <= k2 - ghost))
        ).to(torch.int32)
        if top_free == 1:
            # united == 0 only in the interior away from absorbing borders;
            # with a free top there is no upper z threshold.
            united = (~(
                ((gy >= boundary_width) & (gy < gnj - boundary_width))
                & (gz >= boundary_width)
            )).to(torch.int32)
        else:
            united = (~(
                ((gy >= boundary_width) & (gy < gnj - boundary_width))
                & ((gz >= boundary_width) & (gz < gnk - boundary_width))
            )).to(torch.int32)
        out["rup_index_y"][fid][sl] = rup_y.expand(nk, nj)
        out["rup_index_z"][fid][sl] = rup_z.expand(nk, nj)
        out["faultgrid"][fid][sl] = faultgrid
        out["united"][fid][sl] = united

        vec_n = out["vec_n"][fid][sl]
        vec_s1 = out["vec_s1"][fid][sl]
        vec_s2 = out["vec_s2"][fid][sl]
        T0x = out["T0x"][fid][sl]
        T0y = out["T0y"][fid][sl]
        T0z = out["T0z"][fid][sl]
        out["output"][fid, 0][sl] = (
            T0x * vec_n[..., 0] + T0y * vec_n[..., 1] + T0z * vec_n[..., 2]
        )
        out["output"][fid, 1][sl] = (
            T0x * vec_s1[..., 0] + T0y * vec_s1[..., 1]
            + T0z * vec_s1[..., 2]
        )
        out["output"][fid, 2][sl] = (
            T0x * vec_s2[..., 0] + T0y * vec_s2[..., 1]
            + T0z * vec_s2[..., 2]
        )
        # Physical arrays outside the used physical region remain zero except
        # Init_t0, which the reference initializes to -9999.9 everywhere used.
        out["flag_rup"][fid][sl] = 0
        out["init_t0_flag"][fid][sl] = 0

    # Persistent fault wavefield and integration scratch buffers.
    out["wave"] = torch.zeros(
        (4, F, 9, 2, nz, ny), dtype=torch.float32
    )
    for key in ("T1x", "T1y", "T1z"):
        out[key] = torch.zeros((F, 7, nz, ny), dtype=torch.float32)
    for key in ("hT1x", "hT1y", "hT1z", "mT1x", "mT1y", "mT1z"):
        out[key] = torch.zeros((F, nz, ny), dtype=torch.float32)
    out["index"] = torch.tensor(
        [int(x) for x in fault_cfg.x_index], dtype=torch.int32
    )

    stations = _read_fault_stations(fault_cfg.station_file, F)
    return FaultRuntime(
        number_fault=F,
        x_indices=[int(v) for v in fault_cfg.x_index],
        method=int(fault_cfg.method),
        is_free=int(top_free),
        io_skip=int(fault_cfg.io_skip),
        ny=ny,
        nz=nz,
        nj=nj,
        nk=nk,
        nj1=nj1,
        nk1=nk1,
        tensors=out,
        stations=stations,
    )


def fault_station_params(fault: Optional[FaultRuntime], gd,
                         parallel=None, all_stations: bool = False):
    """Resolve fault-station entries to local fractional plane indices.

    Each returned entry carries its global ``slot`` so distributed output can
    reassemble station columns in configured order.
    """
    del parallel
    if fault is None or not fault.stations:
        return []
    out = []
    gj0, gk0 = int(gd.gj0), int(gd.gk0)
    nj, nk = int(gd.nj), int(gd.nk)
    gnj = int(getattr(gd, "global_nj", nj))
    gnk = int(getattr(gd, "global_nk", nk))
    for slot, st in enumerate(fault.stations):
        fid = int(st["fault"])
        y_glob = float(st["y"])
        z_glob = float(st["z"])
        jf = int(torch.floor(torch.tensor(y_glob)).item())
        kf = int(torch.floor(torch.tensor(z_glob)).item())
        dj = y_glob - float(jf)
        dk = z_glob - float(kf)
        if not all_stations:
            if not (gj0 <= jf < gj0 + nj and gk0 <= kf < gk0 + nk):
                continue
        elif not (0 <= jf < max(gnj, 1) and 0 <= kf < max(gnk, 1)):
            # Stations outside the global physical grid are dropped.
            continue
        jl = jf - gj0
        kl = kf - gk0
        out_j, out_k = (jf, kf) if all_stations else (jl, kl)
        fi = int(fault.x_indices[fid]) + int(gd.ni1)
        if all_stations and not (
            gj0 <= jf < gj0 + nj and gk0 <= kf < gk0 + nk
        ):
            out.append({
                "name": str(st["name"]), "slot": slot, "fault": fid,
                "j": out_j, "k": out_k, "dj": dj, "dk": dk,
            })
            continue
        # Local padded coordinate arrays include ghost layers, which hold the
        # correct global neighbor coordinate at partition boundaries.
        jlo = int(gd.nj1 + jl)
        klo = int(gd.nk1 + kl)
        jhi = min(int(gd.nj1 + jl + 1), int(gd.ny) - 1)
        khi = min(int(gd.nk1 + kl + 1), int(gd.nz) - 1)
        w00 = (1.0 - dj) * (1.0 - dk)
        w10 = dj * (1.0 - dk)
        w01 = (1.0 - dj) * dk
        w11 = dj * dk

        def _interp(attr):
            arr = getattr(gd, attr)
            return float(
                arr[klo, jlo, fi] * w00 + arr[klo, jhi, fi] * w10
                + arr[khi, jlo, fi] * w01 + arr[khi, jhi, fi] * w11
            )

        out.append({
            "name": str(st["name"]),
            "slot": slot,
            "fault": fid,
            "j": out_j,
            "k": out_k,
            "dj": dj,
            "dk": dk,
            "x": _interp("x") if hasattr(gd, "x") else 0.0,
            "y": _interp("y") if hasattr(gd, "y") else 0.0,
            "z": _interp("z") if hasattr(gd, "z") else 0.0,
        })
    return out
