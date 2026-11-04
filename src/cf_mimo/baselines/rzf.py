# -*- coding: utf-8 -*-
"""
RZF beamforming under fixed AP-UE association.

Each AP designs a local regularized zero-forcing precoder over its active users:
    V_m = H_m_active (H_m_active^H H_m_active + beta I)^(-1)

Then applies per-AP power normalization.
"""

from __future__ import annotations

import torch

from cf_mimo.physics.feasibility import _to_bool_mask, _normalize_per_ap_single as _normalize_per_ap


def rzf_beamforming_fixedS(
    H: torch.Tensor,
    S: torch.Tensor,
    P_max: float,
    noise: float,
    rzf_factor: float = 1.0,
    min_beta_scale: float = 1e-8,
    beta_mode: str = "legacy",
    gram_scale_factor: float = 0.01,
) -> torch.Tensor:
    """
    Fixed-association local RZF beamforming.

    Args
    ----
    H : [M, N, K] complex
    S : [M, K] float/bool
    P_max : float
    noise : float
    rzf_factor : float
        Regularization strength multiplier.
    min_beta_scale : float
        Lower bound to avoid near-singularity.
    beta_mode : {"legacy", "gram"}
        "legacy": beta = max(rzf_factor*noise, min_beta_scale*max(local_energy,1))
                  (the original form; with Ebar_m < 1 this is a fixed 1e-8, which
                  is comparable to -- and for most APs larger than -- the AP's own
                  Gram-matrix scale, i.e. a heavily loaded ZF).
        "gram":   beta_m = gram_scale_factor * mean(diag(H_m^H H_m)) for each AP,
                  i.e. a fixed *fraction* of that AP's Gram scale. This is the
                  tuned setting used for the paper's RZF baseline; see
                  docs/revisions/2026-09-15-page-compress/WMMSE_DIAGNOSTIC.md.
    gram_scale_factor : float
        Loading fraction used when beta_mode == "gram".

    Returns
    -------
    V : [M, N, K] complex128
    """
    H = H.to(torch.complex128)
    S_bool = _to_bool_mask(S).to(H.device)

    M, N, K = H.shape
    V = torch.zeros((M, N, K), dtype=torch.complex128, device=H.device)

    eye_cache = {}

    for m in range(M):
        active_idx = torch.where(S_bool[m])[0]
        Ka = int(active_idx.numel())
        if Ka == 0:
            continue

        Hm = H[m, :, active_idx]  # [N, Ka]

        # beta scaled by noise and local channel energy
        local_energy = float(Hm.abs().pow(2).mean().real.item()) if Hm.numel() > 0 else 1.0

        if Ka not in eye_cache:
            eye_cache[Ka] = torch.eye(Ka, dtype=torch.complex128, device=H.device)

        gram = Hm.conj().T @ Hm  # [Ka, Ka]

        if beta_mode == "gram":
            # load as a fixed fraction of this AP's Gram-matrix scale
            beta = float(gram_scale_factor) * float(gram.diagonal().real.mean().item())
        else:
            beta = max(float(rzf_factor) * float(noise),
                       float(min_beta_scale) * max(local_energy, 1.0))

        inv_term = torch.linalg.inv(gram + beta * eye_cache[Ka])  # [Ka, Ka]
        Vm_active = Hm @ inv_term  # [N, Ka]

        V[m, :, active_idx] = Vm_active

    V = _normalize_per_ap(V, P_max)
    return V


def rzf_beamforming_fixedS_batch(
    H_B: torch.Tensor,
    S_B: torch.Tensor,
    P_max: float,
    noise: float,
    rzf_factor: float = 1.0,
    min_beta_scale: float = 1e-8,
    beta_mode: str = "legacy",
    gram_scale_factor: float = 0.01,
) -> torch.Tensor:
    B = H_B.shape[0]
    out = []
    for b in range(B):
        out.append(
            rzf_beamforming_fixedS(
                H=H_B[b],
                S=S_B[b],
                P_max=P_max,
                noise=noise,
                rzf_factor=rzf_factor,
                min_beta_scale=min_beta_scale,
                beta_mode=beta_mode,
                gram_scale_factor=gram_scale_factor,
            )
        )
    return torch.stack(out, dim=0)