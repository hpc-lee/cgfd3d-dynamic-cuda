"""Shared fault-geometry metric, initial-stress, and friction helpers."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch


def _plane_to_global(value: float, index_base: int, offset: int) -> int:
    return int(round(float(value))) - int(index_base) + int(offset)


def _take_axis(a: torch.Tensor, axis: int, index: int) -> torch.Tensor:
    return torch.select(a, axis, index).unsqueeze(axis)


def _pad_symm_axis(a: torch.Tensor, axis: int, pad: int = 3) -> torch.Tensor:
    """Symmetric coordinate extension ``2*edge - mirror`` on one axis."""
    n = int(a.shape[axis])
    if n <= pad + 1:
        raise ValueError("coordinate axis too short for symmetric ghost layers")
    before = [
        2.0 * _take_axis(a, axis, 0) - _take_axis(a, axis, d)
        for d in range(pad, 0, -1)
    ]
    after = [
        2.0 * _take_axis(a, axis, -1) - _take_axis(a, axis, -1 - d)
        for d in range(1, pad + 1)
    ]
    return torch.cat(before + [a] + after, dim=axis)


def _centered_6th_derivative(a_pad: torch.Tensor, nk: int,
                             nj: int, axis: int) -> torch.Tensor:
    c1, c2, c3 = -1.0 / 60.0, 3.0 / 20.0, -3.0 / 4.0
    c5, c6, c7 = 3.0 / 4.0, -3.0 / 20.0, 1.0 / 60.0
    if axis == 0:
        vals = (
            c1 * a_pad[0:nk, 3:3 + nj]
            + c2 * a_pad[1:nk + 1, 3:3 + nj]
            + c3 * a_pad[2:nk + 2, 3:3 + nj]
            + c5 * a_pad[4:nk + 4, 3:3 + nj]
            + c6 * a_pad[5:nk + 5, 3:3 + nj]
            + c7 * a_pad[6:nk + 6, 3:3 + nj]
        )
    else:
        vals = (
            c1 * a_pad[3:3 + nk, 0:nj]
            + c2 * a_pad[3:3 + nk, 1:nj + 1]
            + c3 * a_pad[3:3 + nk, 2:nj + 2]
            + c5 * a_pad[3:3 + nk, 4:nj + 4]
            + c6 * a_pad[3:3 + nk, 5:nj + 5]
            + c7 * a_pad[3:3 + nk, 6:nj + 6]
        )
    return vals


def compute_plane_metric(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor,
                         dh_j: float, dh_k: float = None) -> Dict[str, torch.Tensor]:
    """Compute unit normal/strike/dip vectors and surface-area factor.

    Arrays use the solver layout ``(nk, nj)`` with ``k`` upward and ``j``
    along strike.  ``jac`` is the dimensionless fault-plane area factor such
    that one grid cell has area ``jac * dh_j * dh_k``.
    """
    x = torch.as_tensor(x, dtype=torch.float64)
    y = torch.as_tensor(y, dtype=torch.float64)
    z = torch.as_tensor(z, dtype=torch.float64)
    nk, nj = int(x.shape[0]), int(x.shape[1])
    dh_j = float(dh_j)
    dh_k = dh_j if dh_k is None else float(dh_k)
    if dh_j <= 0.0 or dh_k <= 0.0:
        raise ValueError("fault plane spacings must be positive")

    xp = _pad_symm_axis(_pad_symm_axis(x, 0), 1)
    yp = _pad_symm_axis(_pad_symm_axis(y, 0), 1)
    zp = _pad_symm_axis(_pad_symm_axis(z, 0), 1)

    x_xi = torch.ones((nk, nj), dtype=torch.float64)
    y_xi = torch.zeros_like(x_xi)
    z_xi = torch.zeros_like(x_xi)
    x_et = _centered_6th_derivative(xp, nk, nj, 1) / dh_j
    y_et = _centered_6th_derivative(yp, nk, nj, 1) / dh_j
    z_et = _centered_6th_derivative(zp, nk, nj, 1) / dh_j
    x_zt = _centered_6th_derivative(xp, nk, nj, 0) / dh_k
    y_zt = _centered_6th_derivative(yp, nk, nj, 0) / dh_k
    z_zt = _centered_6th_derivative(zp, nk, nj, 0) / dh_k

    jacobian = torch.stack([
        torch.stack([x_xi, x_et, x_zt], dim=-1),
        torch.stack([y_xi, y_et, y_zt], dim=-1),
        torch.stack([z_xi, z_et, z_zt], dim=-1),
    ], dim=-2)
    inv_jac = torch.linalg.inv(jacobian)
    vec_n = inv_jac[..., 0, :]
    vec_n = vec_n / torch.linalg.norm(vec_n, dim=-1, keepdim=True)

    vec_m = torch.stack([x_et, y_et, z_et], dim=-1)
    vec_m = vec_m / torch.linalg.norm(vec_m, dim=-1, keepdim=True)

    vec_l = torch.cross(vec_n, vec_m, dim=-1)

    tangent_j = torch.stack([x_et, y_et, z_et], dim=-1)
    tangent_k = torch.stack([x_zt, y_zt, z_zt], dim=-1)
    jac = torch.linalg.norm(torch.cross(tangent_j, tangent_k, dim=-1), dim=-1)

    return {
        "vec_n": vec_n.permute(2, 0, 1).contiguous(),
        "vec_m": vec_m.permute(2, 0, 1).contiguous(),
        "vec_l": vec_l.permute(2, 0, 1).contiguous(),
        "jac": jac.contiguous(),
    }


def build_stress_tensor(st: dict) -> torch.Tensor:
    sv = float(st["Sv"])
    sh_max = float(st["SH_over_Sv"]) * sv
    sh_min = float(st["Sh_over_Sv"]) * sv
    order = str(st.get("stress_axis_order", "physical")).strip().lower()
    if order == "physical":
        # x=SH, y=Sh, z=Sv (Sv is vertical) before rotation about z.
        diag = [-sh_max, -sh_min, -sv]
    elif order == "legacy":
        # Previous ordering x=SH, y=Sv, z=Sh retained for reproduction.
        diag = [-sh_max, -sv, -sh_min]
    else:
        raise ValueError(
            "initial_stress.stress_axis_order must be 'physical' or "
            f"'legacy', got {order!r}"
        )
    stress_pri = torch.diag(torch.tensor(diag, dtype=torch.float64))
    angle_x = 90.0 + float(st["strike_deg"])
    theta = math.radians(float(st["SH_azimuth_deg"]) - angle_x)
    ct, sn = math.cos(theta), math.sin(theta)
    trans = torch.tensor(
        [[ct, sn, 0.0], [-sn, ct, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
    )
    return trans @ stress_pri @ trans.t()


def compute_stress_and_friction(
    z_phys: torch.Tensor,
    vec_n: torch.Tensor,
    j_coords: torch.Tensor,
    k_coords: torch.Tensor,
    dy: float,
    dz: float,
    st: dict,
    fr: dict,
    nu: dict,
    center_j: float,
    center_k: float,
    box: Tuple[int, int, int, int],
    x_phys: torch.Tensor = None,
    y_phys: torch.Tensor = None,
) -> Dict[str, torch.Tensor]:
    """Build initial stress and friction fields on the full fault plane.

    ``vec_n`` has shape ``(3, nk, nj)``.  ``box`` is the global 0-based
    inclusive friction box ``(j1, j2, k1, k2)``.
    """
    z64 = z_phys.to(torch.float64)
    n = vec_n.to(torch.float64)
    stress = build_stress_tensor(st)

    depth = -z64
    limit = float(st.get("depth_scale_limit", 5000.0))
    if limit <= 0.0:
        raise ValueError(
            f"initial_stress.depth_scale_limit must be > 0, got {limit}"
        )
    min_frac_raw = st.get("depth_scale_min_fraction")
    min_frac_cfg = 0.05 if min_frac_raw is None else float(min_frac_raw)
    # The effective floor is at least one depth cell of the scaling interval,
    # derived from dz, and never below the configured minimum (default 0.05).
    min_frac_dz = float(dz) / limit
    min_frac = max(min_frac_cfg, min_frac_dz)
    if not (0.0 < min_frac <= 1.0):
        raise ValueError(
            "initial_stress.depth_scale_min_fraction must be in (0, 1], "
            f"got {min_frac} (from config {min_frac_cfg}, dz/limit "
            f"{min_frac_dz})"
        )
    scale = torch.ones_like(depth)
    shallow = depth < limit
    scale[shallow] = torch.clamp(depth[shallow] / limit, min=min_frac)

    temp = torch.einsum("ij,j...->i...", stress, n) * scale[None]
    tn = (temp * n).sum(dim=0)
    ts_vec = temp - tn[None] * n
    ts = torch.sqrt((ts_vec * ts_vec).sum(dim=0))
    ts_safe = torch.clamp(ts, min=1.0)

    shape = str(nu.get("shape", "circle")).strip().lower()
    if shape != "circle":
        raise ValueError(
            f"unsupported nucleation shape {shape!r}; only 'circle' is implemented"
        )
    radius = float(nu["radius"])
    trans_layers = int(nu["transition_layers"])
    transition = float(nu.get("transition_distance", trans_layers * dz))
    r2 = radius + transition
    if x_phys is not None and y_phys is not None:
        x64 = x_phys.to(torch.float64)
        y64 = y_phys.to(torch.float64)
        ci = int(round(float(center_j)))
        ck = int(round(float(center_k)))
        if not (0 <= ck < x64.shape[0] and 0 <= ci < x64.shape[1]):
            raise ValueError(
                f"nucleation center index ({ci}, {ck}) outside fault grid "
                f"({x64.shape[1]}, {x64.shape[0]})"
            )
        dx = x64 - x64[ck, ci]
        dy_c = y64 - y64[ck, ci]
        dz_c = z64 - z64[ck, ci]
        dist = torch.sqrt(dx * dx + dy_c * dy_c + dz_c * dz_c)
    else:
        dist = torch.sqrt(
            ((j_coords.to(torch.float64)[None, :] - float(center_j)) * dy) ** 2
            + ((k_coords.to(torch.float64)[:, None] - float(center_k)) * dz) ** 2
        ).expand_as(depth)
    asp = torch.zeros_like(dist)
    asp[dist <= radius] = 1.0
    trans_mask = (dist > radius) & (dist <= r2)
    if bool(trans_mask.any()):
        asp[trans_mask] = 0.5 * (
            torch.cos(
                (dist[trans_mask] - radius) / (r2 - radius) * math.pi
            )
            + 1.0
        )

    mu_s_val = float(fr["mu_s"])
    c0_val = float(fr["c0"])
    target = -float(nu["overstress_factor"]) * mu_s_val * tn + c0_val
    new_ts = asp * (target - ts) + ts
    temp_new = tn[None] * n + (new_ts / ts_safe)[None] * ts_vec

    tx = temp_new[0].to(torch.float32).contiguous()
    ty = temp_new[1].to(torch.float32).contiguous()
    tz = temp_new[2].to(torch.float32).contiguous()

    nk, nj = int(z_phys.shape[0]), int(z_phys.shape[1])
    j1, j2, k1, k2 = (int(v) for v in box)
    if not (0 <= j1 <= j2 < nj and 0 <= k1 <= k2 < nk):
        raise ValueError(
            "friction slip region falls outside the fault grid: "
            f"j=[{j1},{j2}], k=[{k1},{k2}], shape=({nk},{nj})"
        )
    mu_s = torch.full((nk, nj), float(fr["locked_mu_s"]), dtype=torch.float32)
    mu_s[k1:k2 + 1, j1:j2 + 1] = torch.tensor(
        mu_s_val, dtype=torch.float32
    )
    mu_d = torch.full((nk, nj), float(fr["mu_d"]), dtype=torch.float32)
    dc = torch.full((nk, nj), float(fr["dc"]), dtype=torch.float32)
    c0 = torch.full((nk, nj), c0_val, dtype=torch.float32)

    # Static-stress criticality outside the nucleation transition, inside the
    # slipping box: Ts / (mu_s * |Tn|) must remain below the yield threshold.
    box_mask = torch.zeros((nk, nj), dtype=torch.bool)
    box_mask[k1:k2 + 1, j1:j2 + 1] = True
    tn_abs = torch.abs(tn)
    ratio_mask = box_mask & (dist > r2) & (tn_abs > 1.0)
    if not bool(ratio_mask.any()):
        raise ValueError(
            "no slip-region points outside the nucleation transition zone"
        )
    ratio = new_ts[ratio_mask] / (
        mu_s_val * tn_abs[ratio_mask]
    )
    ratio_min = float(ratio.min())
    ratio_max = float(ratio.max())
    frac_gt1 = float((ratio > 1.0).to(torch.float64).mean())
    required_mu_s = ratio_max * mu_s_val / 0.95
    order = str(st.get("stress_axis_order", "physical")).strip().lower()
    print(
        "initial stress check outside nucleation transition: "
        f"axis_order={order}, min={ratio_min:.4f}, max={ratio_max:.4f}, "
        f"fraction>1={frac_gt1:.4f}, depth_scale_min_fraction={min_frac:.4f}"
    )
    if ratio_max > 0.95:
        raise ValueError(
            "initial stress exceeds static friction threshold outside the "
            f"nucleation transition: max Ts/(mu_s*|Tn|)={ratio_max:.4f} > "
            f"0.95; reduce initial stress or increase mu_s to at least "
            f"{required_mu_s:.4f}"
        )
    stats = {
        "min": ratio_min,
        "max": ratio_max,
        "fraction_gt1": frac_gt1,
        "required_mu_s": required_mu_s,
        "axis_order": order,
        "depth_scale_min_fraction": min_frac,
    }
    return {
        "Tx": tx, "Ty": ty, "Tz": tz,
        "mu_s": mu_s, "mu_d": mu_d, "Dc": dc, "C0": c0,
        "_stress_ratio_stats": stats,
    }
