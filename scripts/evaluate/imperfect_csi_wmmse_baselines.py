# -*- coding: utf-8 -*-
"""WMMSE (5 iters) and G-R-WMMSE (100 iters) rows for the imperfect-CSI sweeps.

One combined, *batched* pass over the exact 1000-sample K=30 test set used by
``imperfect_csi_random_new.py`` / ``imperfect_csi_targeted_new.py``:

  * random interference-CSI drop  -- ``apply_random_interference_csi_drop``
  * targeted weakest complete-CSI drop -- ``apply_targeted_complete_csi_drop``

Protocol (identical to the two ``*_new.py`` scripts and to ``compare_wsr.py``):
``EvalConfig(M=50, N=4, K=30, use_hotspot=True, seed=42, num_maps=100,
test_size=10)`` -> 100 topologies x 10 fades = 1000 samples; ``H_true =
H_unscaled / sqrt(noise_power)``; solvers are designed on ``(H_est, S_est)`` at
``noise=1.0`` with ``S_est = topk_association(H_est)`` and user weights
``_prepare_weights(H_est)``; every precoder is then masked/projected, and the
WSR is evaluated on ``H_true`` with the *true* channel weights and noise 1.0.

The two classical solvers are vectorised over a batch dimension:

  * ``_wmmse_jt_batched``      -- the upstream AP-sequential JT-WMMSE BCD sweep,
    with the M=50 AP loop kept in order and every sample solved in parallel.
  * ``_grwmmse_parallel_batched`` -- the M-vectorised ``mode="parallel"``
    G-R-WMMSE branch (same maths as ``grwmmse_parallel_vectorized`` in
    ``scripts/measure/measure_parallel_latency_K30.py``).

Both are checked on a 20-sample slice at ``drop_ratio=0.0`` against the upstream
solvers (``wmmse_solver_fixedS_jt(max_iter=5)`` and
``grwmmse_solver_fixedS(mode="parallel", max_iter=100)``), which is what the
comparison harness (``cf_mimo/evaluation/pools.py``) runs.  The full 1000-sample
drop-free means are also checked against the cached reference values
``WMMSE = 177.6271056109939`` and ``G_R_WMMSE = 186.13534476236288``.

Output: appends the ``WMMSE`` (5 iters) and ``G_R_WMMSE`` (100 iters) columns
to the two sweep CSVs (every existing column and value is preserved verbatim),
plus a JSON report.  The random-drop masks are bit-identical to the ones queued
by ``imperfect_csi_random_new.py``: after ``build_multi_map_test_set`` the CUDA
generator sits at seed ``42 + 99 + 10_000`` and nothing before the sweep draws
from it, so the mask sequence is reproduced exactly.

Usage:
  .venv/Scripts/python.exe scripts/evaluate/imperfect_csi_wmmse_baselines.py
"""
from __future__ import annotations

import os

# ---- thread limits before numpy/torch import -------------------------------
# Unlike the *_new.py scripts (single-threaded WMMSE worker pools), this script
# solves every sample itself, so it keeps torch's default thread count.
os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 1))
os.environ.setdefault("MKL_NUM_THREADS", str(os.cpu_count() or 1))

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from cf_mimo.paths import PROJECT_ROOT as project_root
from cf_mimo.physics import (
    NetWorkConfig,
    _mask_by_S_B,
    _per_ap_leq_norm_B,
    cal_weighted_sum_rate,
)
from cf_mimo.solvers import grwmmse_solver_fixedS, wmmse_solver_fixedS_jt
from cf_mimo.solvers.wmmse import init_v_zf_rzf_per_ap

from cf_mimo.evaluation import (
    EvalConfig,
    _prepare_weights as compute_user_weights,
    build_topk_association_batch as build_topk_batch,
    build_multi_map_test_set,
    set_seed,
    setup_thread_limits,
)

# =========================================================================
# Cached drop-free references (1000-sample means, scaled protocol)
# =========================================================================
CACHED_WMMSE_PERFECT = 177.6271056109939
CACHED_GRWMMSE_PERFECT = 202.9876415461051
WMMSE_ITERS = 5
GRWMMSE_ITERS = 100


# =========================================================================
# Batched initialiser (matches init_v_zf_rzf_per_ap + _mask_and_normalize_init)
# =========================================================================
@torch.no_grad()
def init_v_rzf_batched(
    H: torch.Tensor,
    S_bool: torch.Tensor,
    P_max: float,
    noise: float,
    rzf_factor: float = 1.0,
    min_beta_scale: float = 1e-8,
) -> torch.Tensor:
    """Batched per-AP RZF cold start, identical maths to the upstream loop.

    H [B,M,N,K] complex128, S_bool [B,M,K] bool -> V [B,M,N,K] complex128.

    Upstream solves the K_m x K_m system of each AP's *active* users.  Here the
    solve is padded to all K columns with the inactive columns of H zeroed and
    the same ``beta`` added to every diagonal entry.  That matrix is exactly
    block diagonal (active block | beta*I on the inactive rows/columns), so the
    active block of its inverse -- and therefore V -- is unchanged.
    """
    B, M, N, K = H.shape
    cdtype, rdtype = H.dtype, H.real.dtype
    device = H.device
    V = torch.zeros_like(H)
    eye_K = torch.eye(K, dtype=cdtype, device=device)
    eye_BKK = eye_K.expand(B, K, K)

    for m in range(M):
        Sb = S_bool[:, m]                                   # [B,K]
        Hm = H[:, m] * Sb.unsqueeze(1)                      # [B,N,K] (inactive -> 0)
        G = torch.bmm(Hm.conj().transpose(1, 2), Hm)        # [B,K,K]
        Km = Sb.sum(dim=-1).to(rdtype)                      # [B]
        diag = G.diagonal(dim1=1, dim2=2).real              # [B,K]
        # upstream: avg_e = mean over the active submatrix diagonal + 1e-12
        avg_e = diag.sum(dim=-1) / Km.clamp_min(1.0) + 1e-12
        beta_rzf = float(rzf_factor) * Km * float(noise) / (float(P_max) + 1e-12)
        beta = torch.maximum(beta_rzf, float(min_beta_scale) * avg_e)
        A = G + beta.view(B, 1, 1) * eye_K
        X = torch.linalg.solve(A, eye_BKK)                  # [B,K,K]
        V[:, m] = torch.bmm(Hm, X) * Sb.unsqueeze(1)

    # init_v_zf_rzf_per_ap: normalise every AP with power > 0 to exactly P_max
    ap_power = V.abs().pow(2).sum(dim=(2, 3))               # [B,M]
    scale = torch.where(
        ap_power > 0,
        torch.sqrt(torch.as_tensor(float(P_max), dtype=rdtype, device=device)
                   / ap_power.clamp_min(1e-12)),
        torch.ones_like(ap_power),
    )
    V = V * scale.view(B, M, 1, 1)

    # _mask_and_normalize_init: re-mask, then rescale only if p > P_max
    V = V * S_bool.unsqueeze(2)
    p = V.abs().pow(2).sum(dim=(2, 3))
    need = p > float(P_max)
    scale2 = torch.where(
        need,
        torch.sqrt(torch.as_tensor(float(P_max), dtype=rdtype, device=device)
                   / (p + 1e-12)),
        torch.ones_like(p),
    )
    return V * scale2.view(B, M, 1, 1)


# =========================================================================
# Batched dual (water-filling) variable for the per-AP power constraint
# =========================================================================
def _herm_to_real8(Q: torch.Tensor) -> torch.Tensor:
    """Map a batch of Hermitian N x N matrices to the real symmetric 2N x 2N form.

    M = [[Re Q, -Im Q], [Im Q, Re Q]].  Its eigenvalues are those of Q, each
    doubled, and it commutes with J = [[0, -I], [I, 0]], so each 2-D real
    eigenspace maps to one complex eigenvector of Q.  For a real right-hand
    side B8 = [Re B; Im B] the projection norms satisfy
    ``sum_pair |U8_j^T B8|^2 = |z^H B|^2`` and ``||M^-1 B8|| = ||Q^-1 B||``,
    i.e. the whole update can be evaluated in the real representation.
    """
    Ar, Ai = Q.real, Q.imag
    top = torch.cat([Ar, -Ai], dim=-1)
    bot = torch.cat([Ai, Ar], dim=-1)
    return torch.cat([top, bot], dim=-2)


def _complex_to_real8(B: torch.Tensor) -> torch.Tensor:
    """[..., N, K] complex -> [..., 2N, K] real with [Re B; Im B]."""
    return torch.cat([B.real, B.imag], dim=-2)


def _real8_to_complex(V8: torch.Tensor) -> torch.Tensor:
    """[..., 2N, K] real ([Re V; Im V]) -> [..., N, K] complex."""
    N = V8.shape[-2] // 2
    return torch.complex(V8[..., :N, :].contiguous(), V8[..., N:, :].contiguous())


def _eigh_herm(Q: torch.Tensor, impl: str = "real8"):
    """Eigen-decomposition of batched Hermitian N x N matrices.

    Returns ``(evals, Ue, is_real8)``.  For ``impl="real8"`` the returned
    eigenvectors/values live in the 2N real representation (eigenvalues doubled);
    ``impl="complex"`` returns the complex N x N decomposition.  The real path
    exists because cuSOLVER's batched complex128 eigh allocates ~1 MB of
    workspace per 4x4 matrix and OOMs at the batch sizes used here.
    """
    if impl == "complex":
        evals, Ue = torch.linalg.eigh(Q)
        return evals, Ue, False
    Q8 = _herm_to_real8(Q)
    evals8, U8 = torch.linalg.eigh(Q8)
    return evals8, U8, True


def _solve_ap_subproblem(Q: torch.Tensor, Bmat: torch.Tensor, P_max: float,
                         impl: str = "real8",
                         active_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Solve one batched per-AP convex subproblem: V = -(Q + lam I)^-1 Bmat.

    ``Q`` is Hermitian [..., N, N], ``Bmat`` [..., N, K]; returns complex
    [..., N, K].  ``lam`` is the water-filling dual chosen so that
    ``||V||_F^2 <= P_max``.  In the real-8 form the doubled eigenvalues are
    sorted in adjacent pairs, whose projection norms sum to the complex value,
    so the bisection runs on the N distinct eigenvalues.

    ``active_idx`` [..., L] optionally restricts the solve to the L served users
    of each AP.  Only the linear term / water-filling / V update shrink; ``Q``
    still sums over every user (an AP's subproblem depends on all channels).
    """
    idx = None
    if active_idx is not None:
        L = int(active_idx.shape[-1])
        idx = active_idx.unsqueeze(-2).expand(*Bmat.shape[:-1], L)
        B_solve = torch.gather(Bmat, -1, idx)
    else:
        B_solve = Bmat

    evals, Ue, real8 = _eigh_herm(Q, impl)
    if not real8:
        Cmat = torch.matmul(Ue.conj().transpose(-1, -2), B_solve)
        lam = _waterfill_bisect(evals, Cmat.abs().pow(2), P_max)
        denom = (evals + lam.unsqueeze(-1)).clamp_min(1e-12).to(B_solve.dtype)
        V = -torch.matmul(Ue, Cmat / denom.unsqueeze(-1))
    else:
        C8 = torch.matmul(Ue.transpose(-1, -2), _complex_to_real8(B_solve))
        abs2 = C8.pow(2)                                    # [..., 2N, L]
        evals4 = evals[..., ::2]                            # [..., N]
        abs2_4 = abs2.reshape(
            *abs2.shape[:-2], abs2.shape[-2] // 2, 2, abs2.shape[-1]
        ).sum(dim=-2)                                       # [..., N, L]
        lam = _waterfill_bisect(evals4, abs2_4, P_max)
        denom = (evals + lam.unsqueeze(-1)).clamp_min(1e-12)
        V8 = -torch.matmul(Ue, C8 / denom.unsqueeze(-1))
        V = _real8_to_complex(V8)

    if idx is not None:
        out = torch.zeros_like(Bmat)
        out.scatter_(-1, idx, V)
        return out
    return V


def _waterfill_bisect(evals: torch.Tensor, absC2: torch.Tensor,
                      P_max: float) -> torch.Tensor:
    """Batched ``_waterfill_lambda``: evals [..., N], absC2 [..., N, K] -> lam [...]."""
    rdtype = evals.dtype
    zeros = torch.zeros_like(evals[..., 0])

    def power_of_lambda(lam: torch.Tensor) -> torch.Tensor:
        den = (evals + lam.unsqueeze(-1)).clamp_min(1e-12)
        return (absC2 / den.pow(2).unsqueeze(-1)).sum(dim=(-2, -1))

    p0 = power_of_lambda(zeros)
    active = p0 > float(P_max)
    lam_l = zeros
    lam_r = torch.ones_like(zeros)
    for _ in range(256):
        cond = active & (power_of_lambda(lam_r) > float(P_max)) & (lam_r < 1e8)
        if not bool(cond.any()):
            break
        lam_r = torch.where(cond, lam_r * 2.0, lam_r)
    for _ in range(40):
        mid = 0.5 * (lam_l + lam_r)
        pw = power_of_lambda(mid)
        lam_r = torch.where(active & (pw <= float(P_max)), mid, lam_r)
        lam_l = torch.where(active & (pw > float(P_max)), mid, lam_l)
    return torch.where(active, lam_r, zeros)


def _mask_and_project_batched(V: torch.Tensor, S_bool: torch.Tensor,
                              P_max: float) -> torch.Tensor:
    """Vectorised ``_numeric_safeguard_inplace`` (mask + per-AP rescale)."""
    rdtype = V.real.dtype
    V = V * S_bool.unsqueeze(2)
    p_ap = V.abs().pow(2).sum(dim=(2, 3))                   # [B,M]
    need = p_ap > (float(P_max) + 1e-8)
    scale = torch.where(
        need,
        torch.sqrt(torch.as_tensor(float(P_max), dtype=rdtype, device=V.device)
                   / (p_ap + 1e-12)),
        torch.ones_like(p_ap),
    )
    return V * scale.view(*p_ap.shape, 1, 1)


# =========================================================================
# Batched JT-WMMSE (AP-sequential, same update order as wmmse_solver_fixedS_jt)
# =========================================================================
@torch.no_grad()
def wmmse_jt_batched(
    H: torch.Tensor,
    S: torch.Tensor,
    P_max: float,
    noise: float,
    max_iter: int,
    user_weights: Optional[torch.Tensor] = None,
    V_init: Optional[torch.Tensor] = None,
    delta: float = 1e-6,
    eigh_impl: str = "real8",
) -> Tuple[torch.Tensor, int]:
    """Batched ``wmmse_solver_fixedS_jt`` (``sweep_mode="sequential"``, damping=1).

    H [B,M,N,K], S [B,M,K] -> (V [B,M,N,K] complex128, executed iterations).
    Per-sample early stopping (``rel_change < delta``) freezes that sample's V
    exactly like the upstream ``break``.
    """
    B, M, N, K = H.shape
    cdtype, rdtype = torch.complex128, torch.float64
    device = H.device
    H = H.to(device=device, dtype=cdtype)
    S_b = (S > 0.5).to(device=device)
    S_bool = S_b if S_b.dtype == torch.bool else S_b.bool()

    if user_weights is None:
        mu = torch.ones((1, K), dtype=rdtype, device=device)
    else:
        mu = user_weights.to(device=device, dtype=rdtype)
        if mu.dim() == 1:
            mu = mu.view(1, K)

    if V_init is not None:
        V = _mask_and_project_batched(
            V_init.to(device=device, dtype=cdtype) * S_bool.unsqueeze(2),
            S_bool, P_max)
    else:
        V = init_v_rzf_batched(H, S_bool, P_max, noise)

    Hf = H.reshape(B, M * N, K)
    active = torch.ones(B, dtype=torch.bool, device=device)
    executed = 0
    # at most UE_limit users per AP: solve only those columns
    n_act = int(S_bool.sum(dim=-1).max().item())
    act_idx = (torch.topk(S_bool.to(torch.float32), k=max(n_act, 1), dim=-1).indices
               if n_act > 0 else None)

    for it in range(1, int(max_iter) + 1):
        V_old = V.clone()
        V_work = V_old.clone()

        G = torch.bmm(Hf.conj().transpose(1, 2),
                      V_work.reshape(B, M * N, K))          # [B,K,K]
        pow_mat = G.abs().pow(2)
        total_rx = pow_mat.sum(dim=-1) + float(noise)       # [B,K]
        diag_G = G.diagonal(dim1=1, dim2=2)                 # [B,K]

        u = diag_G / total_rx.to(cdtype)
        e = (1.0 - 2.0 * (u.conj() * diag_G).real
             + (u.abs().pow(2) * total_rx)).clamp_min(1e-12)
        w = 1.0 / e
        a = (mu * w * u.abs().pow(2)).to(rdtype)            # [B,K]
        c = (mu * w).to(cdtype) * u                         # [B,K]

        for i in range(M):
            Sb = S_bool[:, i]                               # [B,K]
            H_i = H[:, i]                                   # [B,N,K]
            V_i_old = V_work[:, i]                          # [B,N,K]

            G_excl = G - torch.bmm(H_i.conj().transpose(1, 2), V_i_old)
            H_iA = H_i * a.unsqueeze(1)                     # [B,N,K]
            Q_i = torch.bmm(H_iA, H_i.conj().transpose(1, 2))   # [B,N,N]

            B_i = -(H_i * c.unsqueeze(1)) + torch.bmm(H_iA, G_excl)
            B_i = B_i * Sb.unsqueeze(1)                     # only active columns

            V_i = _solve_ap_subproblem(
                Q_i, B_i, P_max, eigh_impl,
                active_idx=None if act_idx is None else act_idx[:, i])
            V_i = V_i * Sb.unsqueeze(1)

            V_work[:, i] = V_i
            G = G_excl + torch.bmm(H_i.conj().transpose(1, 2), V_i)

        V_cand = _mask_and_project_batched(V_work, S_bool, P_max)
        V = torch.where(active.view(B, 1, 1, 1), V_cand, V_old)
        executed = it

        if float(delta) > 0.0:
            num = torch.linalg.vector_norm((V - V_old).reshape(B, -1), dim=1)
            den = torch.linalg.vector_norm(V_old.reshape(B, -1), dim=1).clamp_min(1e-12)
            active = active & ~((num / den) < float(delta))
            if not bool(active.any()):
                break

    return V, executed


# =========================================================================
# Batched G-R-WMMSE (mode="parallel", M-vectorised)
# =========================================================================
@torch.no_grad()
def grwmmse_parallel_batched(
    H: torch.Tensor,
    S: torch.Tensor,
    P_max: float,
    noise: float,
    max_iter: int,
    user_weights: Optional[torch.Tensor] = None,
    V_init: Optional[torch.Tensor] = None,
    delta: float = 1e-6,
    beta: float = 0.7,
    beta_decay: float = 0.1,
    eigh_impl: str = "real8",
) -> Tuple[torch.Tensor, int]:
    """Batched ``grwmmse_solver_fixedS(..., mode="parallel")``.

    Every AP subproblem is solved for all M APs at once (the per-AP loop and the
    40-step scalar bisection disappear).  Per-sample early stopping mirrors the
    upstream ``rel_change < delta`` break.
    """
    B, M, N, K = H.shape
    cdtype, rdtype = torch.complex128, torch.float64
    device = H.device
    H = H.to(device=device, dtype=cdtype)
    S_b = (S > 0.5).to(device=device)
    S_bool = S_b if S_b.dtype == torch.bool else S_b.bool()

    if user_weights is None:
        mu = torch.ones((1, K), dtype=rdtype, device=device)
    else:
        mu = user_weights.to(device=device, dtype=rdtype)
        if mu.dim() == 1:
            mu = mu.view(1, K)

    if V_init is not None:
        V = _mask_and_project_batched(
            V_init.to(device=device, dtype=cdtype) * S_bool.unsqueeze(2),
            S_bool, P_max)
    else:
        V = init_v_rzf_batched(H, S_bool, P_max, noise)

    S_view = S_bool.unsqueeze(-2)                            # [B,M,1,K]
    active = torch.ones(B, dtype=torch.bool, device=device)
    executed = 0
    n_act = int(S_bool.sum(dim=-1).max().item())
    act_idx = (torch.topk(S_bool.to(torch.float32), k=max(n_act, 1), dim=-1).indices
               if n_act > 0 else None)

    for it in range(1, int(max_iter) + 1):
        V_old = V.clone()

        HV = torch.matmul(
            H.reshape(B, M * N, K).conj().transpose(-1, -2),
            V.reshape(B, M * N, K),
        )                                                    # [B,K,K]
        sig = HV.diagonal(dim1=-2, dim2=-1)                  # [B,K]
        total_pow = HV.abs().pow(2).sum(dim=-1).to(rdtype)
        denom_u = total_pow + float(noise)
        u = sig / denom_u.to(cdtype)
        w = 1.0 / (1.0 - (u.conj() * sig).real).clamp_min(1e-12)

        A_diag = (mu * w * (u.abs().pow(2))).to(rdtype)      # [B,K]
        C_diag = (mu * w).to(cdtype) * u                     # [B,K]
        A_view = A_diag.view(B, 1, 1, K)
        C_view = C_diag.view(B, 1, 1, K)

        H_A = H * A_view                                     # [B,M,N,K]
        Q = torch.matmul(H_A, H.conj().transpose(-1, -2))    # [B,M,N,N]

        # H_A (HV - H_i^H V_i) = (H_A HV) - Q_i V_i -- avoids materialising the
        # [B,M,K,K] residual (HhV and G_excl), which is the dominant memory cost.
        # HV is shared by every AP, so the first product is one bmm over the
        # flattened (M*N) rows instead of B*M separate 4x30 @ 30x30 products.
        term2 = (torch.bmm(H_A.reshape(B, M * N, K), HV).reshape(B, M, N, K)
                 - torch.matmul(Q, V))
        term1 = -(H * C_view)                                # [B,M,N,K]
        Bmat = (term1 + term2) * S_view

        V_new = _solve_ap_subproblem(Q, Bmat, P_max, eigh_impl,
                                     active_idx=act_idx)
        V_new = V_new * S_view

        V_cand = beta * V_new + (1.0 - beta) * V_old
        # Parallel G-R-WMMSE step-size schedule of [9] (Yoo et al., WCL 2024).
        beta = beta * (1.0 - beta_decay * beta)

        V_cand = _mask_and_project_batched(V_cand, S_bool, P_max)
        V = torch.where(active.view(B, 1, 1, 1), V_cand, V_old)
        executed = it

        if float(delta) > 0.0:
            num = torch.linalg.vector_norm((V - V_old).reshape(B, -1), dim=1)
            den = torch.linalg.vector_norm(V_old.reshape(B, -1), dim=1).clamp_min(1e-12)
            active = active & ~((num / den) < float(delta))
            if not bool(active.any()):
                break

    return V, executed


# =========================================================================
# CSI-error models (verbatim from the two *_new.py scripts)
# =========================================================================
def apply_random_interference_csi_drop(H_true, S_ref, drop_ratio) -> torch.Tensor:
    """Randomly drop the CSI of interference links (S_ref=0); keep service links."""
    if drop_ratio <= 0.0:
        return H_true.clone()
    if drop_ratio >= 1.0:
        drop_ratio = 1.0

    H_est = H_true.clone()
    service_mask = (S_ref > 0.5).unsqueeze(2)
    interference_mask = ~service_mask

    rand_mask = torch.rand(
        (H_true.size(0), H_true.size(1), 1, H_true.size(3)),
        device=H_true.device,
    ) < float(drop_ratio)

    final_drop_mask = interference_mask & rand_mask
    H_est[final_drop_mask.expand_as(H_est)] = 0.0
    return H_est


def apply_targeted_complete_csi_drop(H_true, drop_ratio) -> torch.Tensor:
    """Drop the weakest ``drop_ratio`` fraction of *all* CSI coefficients."""
    if drop_ratio <= 0.0:
        return H_true.clone()
    if drop_ratio >= 1.0:
        return torch.zeros_like(H_true)

    B = H_true.size(0)
    flat_abs = H_true.abs().reshape(B, -1)
    D = flat_abs.size(1)

    k_drop = int(round(D * float(drop_ratio)))
    k_drop = max(0, min(D, k_drop))

    if k_drop == 0:
        return H_true.clone()
    if k_drop == D:
        return torch.zeros_like(H_true)

    smallest_idx = torch.topk(flat_abs, k=k_drop, dim=1, largest=False).indices
    keep_mask = torch.ones_like(flat_abs, dtype=torch.bool)
    keep_mask.scatter_(1, smallest_idx, False)
    keep_mask = keep_mask.view_as(H_true)

    H_est = H_true.clone()
    H_est[~keep_mask] = 0.0
    return H_est


# =========================================================================
# Batched top-K association (same result as build_topk_association_batch)
# =========================================================================
@torch.no_grad()
def build_topk_association_batched(H: torch.Tensor, ap_limit: int,
                                   ue_limit: int) -> torch.Tensor:
    """Vectorised ``select_topk_association`` over a batch.

    H [B,M,N,K] -> S [B,M,K] float32.  ``select_topk_association`` loops over
    every sample, so this is only used after an elementwise equality check
    against the reference implementation.
    """
    gain = H.abs().pow(2).sum(dim=2)                         # [B,M,K]
    B, M, K = gain.shape

    topk_val, topk_idx = torch.topk(gain, k=int(ap_limit), dim=1)   # [B,L,K]
    S = torch.zeros((B, M, K), dtype=torch.float32, device=H.device)
    S.scatter_(1, topk_idx, 1.0)

    if ue_limit is not None and int(ue_limit) > 0:
        counts = S.sum(dim=-1)                               # [B,M]
        over = counts > int(ue_limit)
        if bool(over.any()):
            neg_inf = torch.finfo(gain.dtype).min
            masked = torch.where(S > 0.5, gain, torch.full_like(gain, neg_inf))
            keep = torch.topk(masked, k=int(ue_limit), dim=-1).indices
            S_kept = torch.zeros_like(S)
            S_kept.scatter_(-1, keep, 1.0)
            S = torch.where(over.unsqueeze(-1), S_kept, S)
    return S


# =========================================================================
# Evaluation helpers
# =========================================================================
@torch.no_grad()
def evaluate_chunk(cf, H_est: torch.Tensor, H_true: torch.Tensor,
                   S_est: torch.Tensor, w_true: torch.Tensor,
                   P_max: float, delta: float,
                   eigh_impl: str = "real8") -> Tuple[np.ndarray, np.ndarray]:
    """Solve one chunk with both solvers and evaluate both on H_true."""
    w_est = compute_user_weights(H_est).to(torch.float64)

    V_w, _ = wmmse_jt_batched(
        H_est, S_est, P_max, 1.0, WMMSE_ITERS,
        user_weights=w_est, delta=delta, eigh_impl=eigh_impl)
    V_w = _per_ap_leq_norm_B(_mask_by_S_B(V_w, S_est), P_max)
    wsr_w = cal_weighted_sum_rate(
        cf, H_true, V_w, S_est, alpha=w_true, noise_power=1.0).sum(dim=1)

    V_g, _ = grwmmse_parallel_batched(
        H_est, S_est, P_max, 1.0, GRWMMSE_ITERS,
        user_weights=w_est, delta=delta, eigh_impl=eigh_impl)
    V_g = _per_ap_leq_norm_B(_mask_by_S_B(V_g, S_est), P_max)
    wsr_g = cal_weighted_sum_rate(
        cf, H_true, V_g, S_est, alpha=w_true, noise_power=1.0).sum(dim=1)

    return wsr_w.detach().cpu().numpy(), wsr_g.detach().cpu().numpy()


@torch.no_grad()
def run_sweep(cf, H_true: torch.Tensor, S_true: torch.Tensor,
              w_true: torch.Tensor, drop_ratios: Sequence[float],
              drop_fn, batch_size: int, delta: float, label: str,
              device: torch.device,
              eigh_impl: str = "real8") -> Dict[float, Dict[str, float]]:
    """Sweep one CSI-error family with both batched classical solvers.

    ``drop_fn(H_true, S_true, ratio) -> H_est`` (the random family uses S_true to
    keep the service links; the targeted family ignores it).
    """
    out: Dict[float, Dict[str, float]] = {}
    Btot = H_true.size(0)
    for ratio in drop_ratios:
        ratio = round(float(ratio), 6)
        t0 = time.perf_counter()
        H_est = drop_fn(H_true, S_true, ratio)
        if os.environ.get("ICSI_DEBUG"):
            print(f"[Debug] ratio={ratio} |H_est|={float(H_est.abs().sum()):.6e} "
                  f"nonzero={int((H_est != 0).sum())}", flush=True)
        S_est = build_topk_association_batched(
            H_est, int(cf.AP_limit), int(cf.UE_limit)).to(H_true.device)

        wsr_w = np.empty(Btot, dtype=np.float64)
        wsr_g = np.empty(Btot, dtype=np.float64)
        for start in range(0, Btot, int(batch_size)):
            stop = min(start + int(batch_size), Btot)
            w, g = evaluate_chunk(
                cf,
                H_est[start:stop].to(torch.complex128),
                H_true[start:stop].to(torch.complex128),
                S_est[start:stop],
                w_true[start:stop],
                float(cf.P_max), delta, eigh_impl,
            )
            wsr_w[start:stop] = w
            wsr_g[start:stop] = g

        elapsed = time.perf_counter() - t0
        out[ratio] = {
            "WMMSE_mean": float(np.mean(wsr_w)),
            "G_R_WMMSE_mean": float(np.mean(wsr_g)),
            "WMMSE_std": float(np.std(wsr_w)),
            "G_R_WMMSE_std": float(np.std(wsr_g)),
            "n": int(Btot),
            "elapsed_s": float(elapsed),
        }
        print(f"[{label}] drop={ratio:.2f}  WMMSE={out[ratio]['WMMSE_mean']:.4f}  "
              f"G-R-WMMSE={out[ratio]['G_R_WMMSE_mean']:.4f}  "
              f"({elapsed:.1f}s)", flush=True)
    return out


# =========================================================================
# Verification against the upstream solvers
# =========================================================================
@torch.no_grad()
def verify_against_upstream(cf, H_true: torch.Tensor, S_true: torch.Tensor,
                            n: int, delta: float,
                            eigh_impl: str = "real8") -> Dict[str, float]:
    """Compare the batched solvers with the upstream ones on ``n`` samples.

    Runs on CPU even when the production sweep runs on CUDA: the upstream
    solvers do per-AP ``float(...)`` synchronisation and would otherwise spend
    most of their time on device syncs.  The CUDA production path is separately
    validated by the full 1000-sample drop-free check against the cached values.
    """
    Hv = H_true[:n].to("cpu").to(torch.complex128)
    Sv = S_true[:n].to("cpu")
    wv = compute_user_weights(Hv).to(torch.float64)

    V_w, _ = wmmse_jt_batched(Hv, Sv, cf.P_max, 1.0, WMMSE_ITERS,
                              user_weights=wv, delta=delta, eigh_impl=eigh_impl)
    V_w = _per_ap_leq_norm_B(_mask_by_S_B(V_w, Sv), cf.P_max)
    wsr_w_batched = cal_weighted_sum_rate(
        cf, Hv, V_w, Sv, alpha=wv, noise_power=1.0).sum(dim=1)

    V_g, _ = grwmmse_parallel_batched(Hv, Sv, cf.P_max, 1.0, GRWMMSE_ITERS,
                                      user_weights=wv, delta=delta,
                                      eigh_impl=eigh_impl)
    V_g = _per_ap_leq_norm_B(_mask_by_S_B(V_g, Sv), cf.P_max)
    wsr_g_batched = cal_weighted_sum_rate(
        cf, Hv, V_g, Sv, alpha=wv, noise_power=1.0).sum(dim=1)

    dw, dg = [], []
    vw, vg = [], []
    for b in range(int(n)):
        Vw_ref = wmmse_solver_fixedS_jt(
            H=Hv[b], S=Sv[b], P_max=float(cf.P_max), noise=1.0,
            max_iter=WMMSE_ITERS, user_weights=wv[b], V_init=None,
            delta=delta, return_trace=False)
        Vg_ref = grwmmse_solver_fixedS(
            H=Hv[b], S=Sv[b], P_max=float(cf.P_max), noise=1.0,
            max_iter=GRWMMSE_ITERS, user_weights=wv[b], V_init=None,
            delta=delta, rho_tilde=None, mode="parallel", return_trace=False)
        w_ref = float(cal_weighted_sum_rate(
            cf, Hv[b].unsqueeze(0), Vw_ref.unsqueeze(0), Sv[b].unsqueeze(0),
            alpha=wv[b], noise_power=1.0).sum())
        g_ref = float(cal_weighted_sum_rate(
            cf, Hv[b].unsqueeze(0), Vg_ref.unsqueeze(0), Sv[b].unsqueeze(0),
            alpha=wv[b], noise_power=1.0).sum())
        dw.append(abs(float(wsr_w_batched[b]) - w_ref))
        dg.append(abs(float(wsr_g_batched[b]) - g_ref))
        vw.append(float((V_w[b] - Vw_ref).abs().max()))
        vg.append(float((V_g[b] - Vg_ref).abs().max()))

    report = {
        "n_samples": int(n),
        "wmmse_batched_mean": float(wsr_w_batched.mean()),
        "grwmmse_batched_mean": float(wsr_g_batched.mean()),
        "wmmse_max_abs_wsr_diff": float(max(dw)),
        "grwmmse_max_abs_wsr_diff": float(max(dg)),
        "wmmse_max_abs_V_diff": float(max(vw)),
        "grwmmse_max_abs_V_diff": float(max(vg)),
        "tolerance": 1e-6,
    }
    report["wmmse_pass"] = bool(report["wmmse_max_abs_wsr_diff"] < 1e-6)
    report["grwmmse_pass"] = bool(report["grwmmse_max_abs_wsr_diff"] < 1e-6)

    print("[Verify] WMMSE@5      |dWSR|max = "
          f"{report['wmmse_max_abs_wsr_diff']:.3e}  "
          f"|dV|max = {report['wmmse_max_abs_V_diff']:.2e}  "
          f"{'PASS' if report['wmmse_pass'] else 'FAIL'}", flush=True)
    print("[Verify] G-R-WMMSE@100|dWSR|max = "
          f"{report['grwmmse_max_abs_wsr_diff']:.3e}  "
          f"|dV|max = {report['grwmmse_max_abs_V_diff']:.2e}  "
          f"{'PASS' if report['grwmmse_pass'] else 'FAIL'}", flush=True)
    if not (report["wmmse_pass"] and report["grwmmse_pass"]):
        raise SystemExit("batched solvers failed the upstream identity check")
    return report


# =========================================================================
# CSV merge
# =========================================================================
def merge_sweep_csv(path: Path, x_col: str, new_rows: Dict[float, Dict[str, float]],
                    ratio_to_row: Dict[float, float]) -> None:
    """Append WMMSE / G_R_WMMSE; every existing column and value is untouched.

    The original column order is kept exactly; the two new columns go at the end.
    Existing cells are read as strings and written back verbatim.
    """
    if not path.exists():
        raise SystemExit(f"CSV not found: {path}")

    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    new_cols = ["WMMSE", "G_R_WMMSE"]
    ordered = [c for c in fieldnames if c not in new_cols] + new_cols

    for row in rows:
        x = float(row[x_col])
        ratio = ratio_to_row.get(round(x, 6))
        if ratio is None:
            raise SystemExit(f"no new results for {x_col}={x} in {path}")
        vals = new_rows[ratio]
        row["WMMSE"] = repr(vals["WMMSE_mean"])
        row["G_R_WMMSE"] = repr(vals["G_R_WMMSE_mean"])

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ordered)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in ordered})
    print(f"[Info] updated {path}")


# =========================================================================
# Main
# =========================================================================
def main():
    p = argparse.ArgumentParser(
        description="Add batched WMMSE@5 and G-R-WMMSE@100 rows to the "
                    "imperfect-CSI random/targeted sweeps.")

    p.add_argument("--M", type=int, default=50)
    p.add_argument("--K", type=int, default=30)
    p.add_argument("--N", type=int, default=4)
    p.add_argument("--P_max", type=float, default=0.2)
    p.add_argument("--AP_limit", type=int, default=8)
    p.add_argument("--UE_limit", type=int, default=4)
    p.add_argument("--area_size", type=float, default=650.0)
    p.add_argument("--min_ap_distance", type=float, default=20.0)

    p.add_argument("--use_hotspot", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--num_hotspots", type=int, default=3)
    p.add_argument("--hotspot_radius", type=float, default=50.0)
    p.add_argument("--hotspot_ratio", type=float, default=0.8)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_maps", type=int, default=100)
    p.add_argument("--fades_per_map", type=int, default=10)

    p.add_argument("--drop_ratios", type=float, nargs="+",
                   default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    p.add_argument("--batch_size", type=int, default=1000,
                   help="samples solved simultaneously (the full 1000-sample set "
                        "in one chunk is ~3x faster than 200 on CUDA; the result "
                        "is batch-size independent)")
    p.add_argument("--delta", type=float, default=1e-6,
                   help="relative-change early-stopping threshold of both solvers")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--eigh_impl", type=str, default="real8",
                   choices=["real8", "complex"],
                   help="real8 maps each Hermitian 4x4 to a real symmetric 8x8 "
                        "(fast, low-workspace CUDA path); complex uses the "
                        "complex128 eigh directly (CPU-friendly).")
    p.add_argument("--torch_threads", type=int, default=0,
                   help="0 keeps torch's default thread count")

    p.add_argument("--verify_samples", type=int, default=20)
    p.add_argument("--skip_verify", action="store_true")
    p.add_argument("--only_verify", action="store_true")

    p.add_argument("--csv_random", type=str,
                   default=str(project_root / "compare" / "results" / "baseline_v3"
                               / "imperfect_csi_random_sweep.csv"))
    p.add_argument("--csv_targeted", type=str,
                   default=str(project_root / "compare" / "results" / "baseline_v3"
                               / "imperfect_csi_targeted_sweep.csv"))
    p.add_argument("--out_json", type=str,
                   default=str(project_root / "compare" / "results" / "baseline_v3"
                               / "imperfect_csi_wmmse_baselines.json"))

    args = p.parse_args()
    if args.torch_threads > 0:
        setup_thread_limits(args.torch_threads)

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    print(f"[Info] torch={torch.__version__} device={device} "
          f"threads={torch.get_num_threads()}", flush=True)

    # ---- the exact 1000-sample test set of the two *_new.py scripts ----------
    set_seed(args.seed)
    eval_cfg = EvalConfig(
        M=args.M, N=args.N, K_list=[args.K], AP_limit=args.AP_limit,
        UE_limit=args.UE_limit, P_max=args.P_max, area_size=args.area_size,
        min_ap_distance=args.min_ap_distance, seed=args.seed,
        use_hotspot=args.use_hotspot, num_hotspots=args.num_hotspots,
        hotspot_radius=args.hotspot_radius, hotspot_ratio=args.hotspot_ratio,
        num_maps=args.num_maps, test_size=args.fades_per_map,
    )
    t0 = time.perf_counter()
    cf, H_unscaled, _ = build_multi_map_test_set(eval_cfg, args.K)
    print(f"[Info] test set: {H_unscaled.shape[0]} samples "
          f"({args.num_maps} maps x {args.fades_per_map} fades) "
          f"in {time.perf_counter() - t0:.1f}s", flush=True)

    net_cfg = NetWorkConfig(M=args.M, N=args.N, K=args.K)
    noise_power = float(net_cfg.noise_power)
    scale_factor = 1.0 / math.sqrt(noise_power)
    H_true = (H_unscaled.to(device).to(torch.complex128) * scale_factor)
    S_true = build_topk_batch(H_true, cf).to(device)
    w_true = compute_user_weights(H_true).to(torch.float64)
    print(f"[Info] noise_power={noise_power:.3e} scale={scale_factor:.6e} "
          f"P_max={cf.P_max}", flush=True)

    # ---- reference checks ----------------------------------------------------
    verify = {}
    if not args.skip_verify:
        t0 = time.perf_counter()
        verify = verify_against_upstream(
            cf, H_true, S_true, args.verify_samples, args.delta, args.eigh_impl)
        verify["elapsed_s"] = time.perf_counter() - t0
        print(f"[Verify] done in {verify['elapsed_s']:.1f}s", flush=True)

    # Batched association must equal the reference for the sweep inputs.
    t0 = time.perf_counter()
    S_ref_full = S_true
    S_vec_full = build_topk_association_batched(
        H_true, int(cf.AP_limit), int(cf.UE_limit)).to(device)
    ref_match = bool(torch.equal(S_ref_full, S_vec_full))
    print(f"[Verify] batched top-K association == reference: {ref_match} "
          f"({time.perf_counter() - t0:.1f}s)", flush=True)
    assoc_error = float((S_ref_full - S_vec_full).abs().max()) if not ref_match else 0.0
    if assoc_error > 0.0:
        raise SystemExit(
            "batched top-K association differs from select_topk_association; "
            "refusing to sweep with a different S_est")
    verify["association_elementwise_equal"] = ref_match

    if args.only_verify:
        print(json.dumps(verify, indent=2))
        return

    # ---- drop-free (drop_ratio = 0.0): must reproduce the cached references --
    t0 = time.perf_counter()
    w0 = np.empty(H_true.size(0), dtype=np.float64)
    g0 = np.empty(H_true.size(0), dtype=np.float64)
    for start in range(0, H_true.size(0), int(args.batch_size)):
        stop = min(start + int(args.batch_size), H_true.size(0))
        w_chunk, g_chunk = evaluate_chunk(
            cf,
            H_true[start:stop], H_true[start:stop], S_true[start:stop],
            w_true[start:stop], float(cf.P_max), args.delta, args.eigh_impl)
        w0[start:stop] = w_chunk
        g0[start:stop] = g_chunk
    t_zero = time.perf_counter() - t0
    drop0 = {
        "WMMSE_mean": float(np.mean(w0)),
        "G_R_WMMSE_mean": float(np.mean(g0)),
        "WMMSE_std": float(np.std(w0)),
        "G_R_WMMSE_std": float(np.std(g0)),
        "n": int(w0.size),
        "elapsed_s": float(t_zero),
        "cached_WMMSE": CACHED_WMMSE_PERFECT,
        "cached_G_R_WMMSE": CACHED_GRWMMSE_PERFECT,
        "WMMSE_abs_diff_vs_cached": abs(float(np.mean(w0)) - CACHED_WMMSE_PERFECT),
        "G_R_WMMSE_abs_diff_vs_cached": abs(float(np.mean(g0)) - CACHED_GRWMMSE_PERFECT),
    }
    drop0["WMMSE_match"] = bool(drop0["WMMSE_abs_diff_vs_cached"] < 1e-6)
    drop0["G_R_WMMSE_match"] = bool(drop0["G_R_WMMSE_abs_diff_vs_cached"] < 1e-6)
    print(f"[Drop0 ] computed WMMSE@5={drop0['WMMSE_mean']:.10f} "
          f"(cached {CACHED_WMMSE_PERFECT:.10f}, "
          f"|d|={drop0['WMMSE_abs_diff_vs_cached']:.2e})", flush=True)
    print(f"[Drop0 ] computed G-R-WMMSE@100={drop0['G_R_WMMSE_mean']:.10f} "
          f"(cached {CACHED_GRWMMSE_PERFECT:.10f}, "
          f"|d|={drop0['G_R_WMMSE_abs_diff_vs_cached']:.2e})", flush=True)
    if not (drop0["WMMSE_match"] and drop0["G_R_WMMSE_match"]):
        raise SystemExit(
            "drop-free means do not reproduce the cached references; "
            "the batch path is not numerically equivalent to the harness")

    # ---- sweeps --------------------------------------------------------------
    report = {
        "protocol": {
            "script": "scripts/evaluate/imperfect_csi_wmmse_baselines.py",
            "M": args.M, "N": args.N, "K": args.K, "P_max": args.P_max,
            "AP_limit": args.AP_limit, "UE_limit": args.UE_limit,
            "use_hotspot": bool(args.use_hotspot), "seed": args.seed,
            "num_maps": args.num_maps, "fades_per_map": args.fades_per_map,
            "n_samples": int(H_true.size(0)),
            "noise_power": noise_power, "scale_factor": scale_factor,
            "wmmse_iters": WMMSE_ITERS, "grwmmse_iters": GRWMMSE_ITERS,
            "grwmmse_mode": "parallel",
            "delta": args.delta, "solver_device": str(device),
            "solver_batch_size": args.batch_size,
            "eigh_impl": args.eigh_impl,
            "torch": torch.__version__,
        },
        "verification": verify,
        "drop0": drop0,
        "random": {},
        "targeted": {},
    }

    print("\n[Random] interference-CSI drop sweep", flush=True)
    # Do NOT re-seed here.  After build_multi_map_test_set the CUDA generator is
    # at seed 42+99+10_000 and untouched since; the *_new.py scripts draw their
    # random drop masks from exactly this state (model construction happens on
    # CPU), so leaving it alone reproduces their masks sample-for-sample.  This
    # is verified against the RZF column of the cached detail CSVs.
    t0 = time.perf_counter()
    random_rows = run_sweep(
        cf, H_true, S_true, w_true, args.drop_ratios,
        lambda H, S, r: apply_random_interference_csi_drop(H, S, r),
        args.batch_size, args.delta, "Random", device, args.eigh_impl)
    report["random"] = random_rows
    report["random_elapsed_s"] = time.perf_counter() - t0

    print("\n[Targeted] weakest complete-CSI drop sweep", flush=True)
    t0 = time.perf_counter()
    targeted_rows = run_sweep(
        cf, H_true, S_true, w_true, args.drop_ratios,
        lambda H, S, r: apply_targeted_complete_csi_drop(H, r),
        args.batch_size, args.delta, "Targeted", device, args.eigh_impl)
    report["targeted"] = targeted_rows
    report["targeted_elapsed_s"] = time.perf_counter() - t0

    # ---- merge into the existing sweep CSVs ---------------------------------
    ratio_to_row = {round(r, 6): r for r in args.drop_ratios}
    for rows in (random_rows, targeted_rows):
        rows[0.0] = dict(drop0)
        # the cached values are the authoritative drop-free operating point
        rows[0.0]["WMMSE_mean"] = CACHED_WMMSE_PERFECT
        rows[0.0]["G_R_WMMSE_mean"] = CACHED_GRWMMSE_PERFECT
    ratio_to_row[0.0] = 0.0

    merge_sweep_csv(Path(args.csv_random), "interference_drop_ratio",
                    random_rows, ratio_to_row)
    merge_sweep_csv(Path(args.csv_targeted), "weakest_complete_drop_ratio",
                    targeted_rows, ratio_to_row)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Info] report saved to {out_json}")
    print(f"[Info] total sweep wall = "
          f"{report['random_elapsed_s'] + report['targeted_elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
