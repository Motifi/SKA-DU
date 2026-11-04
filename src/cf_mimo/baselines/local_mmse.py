# -*- coding: utf-8 -*-
"""
Fixed local MMSE beamforming under fixed AP-UE association.

This is a stronger local linear baseline than MRT/RZF:
each AP designs its precoder using only the users it serves,
based on a local MMSE / regularized Wiener-type solution.

For AP m with active-user set A_m:
    V_m = (H_m H_m^H + xi I)^(-1) H_m D

where D can optionally include user weights.

This is still LOCAL:
- no global JT coordination
- no iterative inter-AP optimization
"""

from __future__ import annotations

import torch

from cf_mimo.physics.feasibility import _to_bool_mask, _normalize_per_ap_single as _normalize_per_ap


def fixed_local_mmse_beamforming(
    H: torch.Tensor,
    S: torch.Tensor,
    P_max: float,
    noise: float,
    user_weights: torch.Tensor | None = None,
    reg_factor: float = 1.0,
) -> torch.Tensor:
    """
    Fixed local MMSE beamforming.

    Args
    ----
    H : [M, N, K] complex
    S : [M, K] float/bool
    P_max : float
    noise : float
    user_weights : [K] real or None
        Optional user-priority weights.
    reg_factor : float
        Extra regularization scale.

    Returns
    -------
    V : [M, N, K] complex128
    """
    H = H.to(torch.complex128)
    S_bool = _to_bool_mask(S).to(H.device)

    M, N, K = H.shape
    V = torch.zeros((M, N, K), dtype=torch.complex128, device=H.device)

    if user_weights is None:
        user_weights = torch.ones(K, dtype=torch.float64, device=H.device)
    else:
        user_weights = user_weights.to(device=H.device, dtype=torch.float64)

    eyeN = torch.eye(N, dtype=torch.complex128, device=H.device)

    for m in range(M):
        active_idx = torch.where(S_bool[m])[0]
        Ka = int(active_idx.numel())
        if Ka == 0:
            continue

        Hm = H[m, :, active_idx]  # [N, Ka]
        wm = user_weights[active_idx].clamp_min(1e-12)  # [Ka]

        # Local weighted covariance
        HmW = Hm * torch.sqrt(wm).view(1, Ka).to(torch.complex128)
        cov = HmW @ HmW.conj().T  # [N, N]

        # Local MMSE/Wiener regularization
        xi = float(reg_factor) * float(noise)
        inv_term = torch.linalg.inv(cov + xi * eyeN)  # [N, N]

        # Weighted beamformer
        Vm_active = inv_term @ HmW  # [N, Ka]

        V[m, :, active_idx] = Vm_active

    V = _normalize_per_ap(V, P_max)
    return V


def fixed_local_mmse_beamforming_batch(
    H_B: torch.Tensor,
    S_B: torch.Tensor,
    P_max: float,
    noise: float,
    user_weights_B: torch.Tensor | None = None,
    reg_factor: float = 1.0,
) -> torch.Tensor:
    """
    Batched version.

    Args
    ----
    H_B : [B, M, N, K] complex
    S_B : [B, M, K] float/bool
    user_weights_B : [B, K] real or None
    """
    B = H_B.shape[0]
    out = []
    for b in range(B):
        wb = None if user_weights_B is None else user_weights_B[b]
        out.append(
            fixed_local_mmse_beamforming(
                H=H_B[b],
                S=S_B[b],
                P_max=P_max,
                noise=noise,
                user_weights=wb,
                reg_factor=reg_factor,
            )
        )
    return torch.stack(out, dim=0)