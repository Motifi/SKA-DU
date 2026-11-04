"""Per-AP power feasibility: masking, projection and MRT initialization.

Moved verbatim from ``Communication_System/attachment.py``.
"""

from __future__ import annotations

import torch


def _mask_by_S_B(V, S):
    """
    V: [B, M, N, K]
    S: [B, M, K] (0 or 1)
    """
    if S is None: return V
    # S -> [B, M, 1, K] 广播 N 维度
    return V * S.unsqueeze(2).to(V.dtype)


def _per_ap_leq_norm_B(V, P_max):
    """
    每个AP功率约束: sum_{k} ||v_{mk}||^2 <= P_max
    """
    B, M, N, K = V.shape
    # 每个AP的总功率: sum over N (antennas) and K (users) -> [B, M]
    pow_m = (V.abs() ** 2).sum(dim=(2, 3))

    scale = torch.ones_like(pow_m)
    over = pow_m > float(P_max) + 1e-12
    scale[over] = (float(P_max) / pow_m[over].clamp_min(1e-12)).sqrt()

    # scale: [B, M] -> [B, M, 1, 1]
    return V * scale.view(B, M, 1, 1)


def init_v_mrt_B(H: torch.Tensor, P_max: float, S: torch.Tensor = None) -> torch.Tensor:
    """
    MRT初始化 (Batched)
    H: [B,M,N,K], S: [B,M,K] -> V0: [B,M,N,K]
    """
    # MRT direction under the h^H v convention used by the rate: v ~ h.
    # (Was exp(-1j*angle(H)) = conj(h)/|h|, which is the MRT direction only
    # under the opposite, h^T v convention; that seed was nearly orthogonal
    # to the channel. Constant modulus is retained deliberately.)
    V0 = torch.exp(1j * torch.angle(H))

    # 应用拓扑掩膜
    V0 = _mask_by_S_B(V0, S)

    # 应用功率约束
    return _per_ap_leq_norm_B(V0, P_max)


def init_v_rzf_B_fast(
    H: torch.Tensor,          # [B, M, N, K] complex, noise-normalized
    P_max: float,
    S: torch.Tensor,          # [B, M, K] float/bool
    beta_mode: str = "gram",  # "gram" or "noise"
    gram_scale_factor: float = 0.01,
    noise_power: float = 1.0,
) -> torch.Tensor:
    """Vectorized batched RZF initialization via the push-through identity.

    H_m (H_m^H H_m + beta I_K)^{-1} == (H_m H_m^H + beta I_N)^{-1} H_m, so the
    per-AP solve is always N x N (4x4 here) regardless of how many users an AP
    serves -- all B*M APs are solved in ONE ``torch.linalg.solve``.

    This mirrors, bit-for-bit, the ``init_v_rzf_B_fast`` used by the SKA-DU
    ``rzf_fast`` initializer (``models/ska_du/model.py``).  It is kept as a
    separate copy on purpose: the model must not depend on this module, so the
    two can evolve independently without touching a trained checkpoint's path.

    The result is a constant w.r.t. trainable parameters: call it detached.
    """
    B, M, N, K = H.shape
    dtype_c = H.dtype
    dtype_r = H.real.dtype

    S_mask = (S > 0.5).to(dtype_c).unsqueeze(2)           # [B, M, 1, K]
    H_masked = H * S_mask                                 # [B, M, N, K]

    # AP-side Gram: G_ap[b,m,n,n'] = sum_k H_masked * conj(H_masked)
    G_ap = torch.einsum("bmnk,bmjk->bmnj", H_masked, H_masked.conj())

    if beta_mode == "gram":
        # trace(H_m^H H_m) == trace(H_m H_m^H); Ka = active users of the AP
        Ka = (S > 0.5).sum(dim=-1, keepdim=True).clamp_min(1).to(dtype_r)
        tr = torch.diagonal(G_ap, dim1=-2, dim2=-1).real.sum(dim=-1, keepdim=True)
        beta = (float(gram_scale_factor) * (tr / Ka)).clamp_min(1e-8)
    else:
        beta = torch.full((B, M, 1), float(noise_power),
                          device=H.device, dtype=dtype_r)

    eye_N = torch.eye(N, device=H.device, dtype=dtype_c).view(1, 1, N, N)
    reg_G = G_ap + beta.unsqueeze(-1).to(dtype_c) * eye_N  # [B, M, N, N]

    V_raw = torch.linalg.solve(reg_G, H_masked)            # [B, M, N, K]
    V_raw = V_raw * S_mask
    return _per_ap_leq_norm_B(V_raw, P_max)


# =========================================================
# Single-sample baseline helpers (complex128 solvers)
# =========================================================
def _to_bool_mask(S: torch.Tensor) -> torch.Tensor:
    if S.dtype == torch.bool:
        return S
    return S > 0.5


def _normalize_per_ap_single(V: torch.Tensor, P_max: float) -> torch.Tensor:
    """
    单样本 per-AP 功率投影: V [M,N,K] (complex) -> 每 AP 功率 <= P_max。
    供 MRT/RZF/local-MMSE 等 float64 单样本基线使用。
    """
    V = V.to(torch.complex128)
    ap_power = (V.abs().pow(2)).sum(dim=(1, 2)).real
    scale = torch.ones_like(ap_power, dtype=torch.float64, device=V.device)
    bad = ap_power > float(P_max)
    scale[bad] = torch.sqrt(
        torch.tensor(float(P_max), dtype=torch.float64, device=V.device)
        / (ap_power[bad] + 1e-12)
    )
    return V * scale.view(-1, 1, 1).to(torch.complex128)
