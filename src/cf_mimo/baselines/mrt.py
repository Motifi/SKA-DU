# -*- coding: utf-8 -*-
"""
MRT beamforming under fixed AP-UE association.

For each AP m:
  - choose beam direction along h_{m,k} for each active user k
  - normalize each beam direction
  - equally split AP power across active users

This ensures each active AP uses full power P_max.
"""

from __future__ import annotations

import torch

from cf_mimo.physics.feasibility import _to_bool_mask


def mrt_beamforming_fixedS(
    H: torch.Tensor,
    S: torch.Tensor,
    P_max: float,
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Fixed-association MRT beamforming with equal per-user power split.

    Args
    ----
    H : [M, N, K] complex
    S : [M, K] float/bool
    P_max : float
    eps : float

    Returns
    -------
    V : [M, N, K] complex128
    """
    H = H.to(torch.complex128)
    S_bool = _to_bool_mask(S).to(H.device)

    M, N, K = H.shape
    V = torch.zeros((M, N, K), dtype=torch.complex128, device=H.device)

    for m in range(M):
        active_idx = torch.where(S_bool[m])[0]
        Ka = int(active_idx.numel())
        if Ka == 0:
            continue

        # equal power split across active users
        per_user_power = float(P_max) / float(Ka)

        for k in active_idx.tolist():
            hmk = H[m, :, k]                                # [N]
            norm_h = torch.linalg.norm(hmk).clamp_min(eps)  # scalar
            vdir = hmk / norm_h                             # MRT direction
            V[m, :, k] = torch.sqrt(
                torch.tensor(per_user_power, dtype=torch.float64, device=H.device)
            ).to(torch.complex128) * vdir

    return V


def mrt_beamforming_fixedS_batch(
    H_B: torch.Tensor,
    S_B: torch.Tensor,
    P_max: float,
    eps: float = 1e-12,
) -> torch.Tensor:
    B = H_B.shape[0]
    out = []
    for b in range(B):
        out.append(mrt_beamforming_fixedS(H_B[b], S_B[b], P_max, eps))
    return torch.stack(out, dim=0)