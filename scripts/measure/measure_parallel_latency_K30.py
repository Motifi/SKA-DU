# -*- coding: utf-8 -*-
"""Parallel inference latency of the WMMSE-family solvers and the learned models.

Protocol
--------
Test set (identical to ``wmmse_iter_sweep_v2.py`` / ``profile_pareto_latency.py``):
``EvalConfig(seed=42, use_hotspot=True, num_maps=100, test_size=10)``, i.e. for
K=30 there are 100 topologies x 10 fades = 1000 samples and the first 20
samples (maps 0-1) are the timing set.  Other K values load only the first two
maps (20 samples) for timing.  Association is Top-K; user weights are the real
mean-1 ``alpha`` built from the scaled channel.

Mode 1 -- multi-thread / AP-batched CPU (``torch.set_num_threads(os.cpu_count())``)
    * G-R-WMMSE (``mode="parallel"``): the per-AP loop of
      ``grwmmse_solver_fixedS`` is replaced by the M-vectorised implementation
      below.  It is verified on sample 0 at every K against the upstream solver
      (WSR agreement to <1e-9 at ``delta=0``).
    * JT-WMMSE (``sweep_mode="sequential"``): AP i depends on AP i-1, so the
      loop is *not* batched; the upstream solver runs multi-threaded.
    * Sparse unfolding reference / DeepFP-CF: multi-threaded CPU, batch=1, full evaluation head
      (forward + mask/projection), plus a supplementary raw-forward pass.
      Also measured on CUDA (batch=1, ``torch.cuda.synchronize``).

Mode 2 -- distributed multi-AP wall-clock model
    Instrumented copies (one-AP-at-a-time, single CPU thread, i.e. one processor
    per AP) decompose each outer iteration into a central part (u/w update and
    global state) and per-AP subproblem times:
      * parallel G-R-WMMSE :  sum_t [ t_central(t) + max_i t_AP,i(t) ]
      * sequential JT-WMMSE:  sum_t [ t_central(t) + sum_i t_AP,i(t) ]
    The numbers below are the per-spec iteration sums; ``init_ms`` (the RZF
    initialiser, outside the outer loop) is reported separately and the
    ``distributed_total_ms`` column adds it.  The upstream ``d`` aggregation in
    the parallel G-R branch is dead code (its result is never used) and is not
    timed; the diagnostic per-iteration WSR trace *is* counted as central work
    so the decomposition covers upstream wall clock.

Outputs
-------
``compare/results/baseline_v3/parallel_latency_K30.json`` and ``.csv``, plus a
printed K=30 comparison table.  Existing WSR numbers are read from
``compare/results/wmmse_iter_sweep_v2_K30.csv`` and
``compare/results/main_table_K30.csv``; the only WSR re-computation is the
(fast, M-vectorised) G-R-WMMSE ladder at 5/20/50 needed to complete the table,
cross-checked against the existing 1/3/10/100 values. Learned-model reference
WSRs are retained as explicitly unpaired historical values: the CSV alone
does not establish that they came from the timed checkpoint.

Usage
-----
  .venv/Scripts/python.exe scripts/measure/measure_parallel_latency_K30.py
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from cf_mimo.evaluation import (
    EvalConfig,
    _auto_pick_ckpt,
    _get_noise_power,
    _prepare_weights,
    build_topk_association_batch,
    generate_test_set,
    load_deepfp_cf,
    load_sparse_unfolding,
    make_base_cfg,
    wsr_metric,
)
from cf_mimo.paths import PROJECT_ROOT, resolve_run_arg
from cf_mimo.physics import _mask_by_S_B, _per_ap_leq_norm_B, gen_model
from cf_mimo.solvers import grwmmse_solver_fixedS, wmmse_solver_fixedS_jt
from cf_mimo.solvers.wmmse import (
    _mask_and_normalize_init,
    _numeric_safeguard_inplace,
    _waterfill_lambda,
    init_v_zf_rzf_per_ap,
)

DEFAULT_SPARSE_DIR = "runs/as_dugnn_v2/run_1/M50_K{K}"
DEFAULT_DEEPFP_DIR = "runs/deepfp_cf/run_1/M50_K{K}"

WMMSE_ITERS = [1, 2, 3, 5, 10, 20, 50, 100]
GR_ITERS = [1, 3, 5, 10, 20, 50, 100]
WSR_STEPS = [1, 3, 5, 10, 20, 50, 100]


# =========================================================================
# M-vectorised G-R-WMMSE (mode="parallel")
# =========================================================================
def _waterfill_lambda_batch(evals: torch.Tensor, absC2: torch.Tensor, P_max: float) -> torch.Tensor:
    """Vectorised ``_waterfill_lambda`` over a batch of AP subproblems.

    evals [B,M,N], absC2 [B,M,N,Ka] -> lam [B,M].  The scalar upstream routine
    returns 0 when ``power(0) <= P_max``, then doubles ``lam_r`` from 1 until
    the power fits and runs 40 bisection steps on ``[lam_l, lam_r]``.
    """
    rdtype = evals.dtype
    zeros = torch.zeros(evals.shape[:2], dtype=rdtype, device=evals.device)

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


def _init_V(H: torch.Tensor, S_bool: torch.Tensor, P_max: float, noise: float) -> torch.Tensor:
    V = init_v_zf_rzf_per_ap(
        H, S_bool.to(torch.float32), P_max, noise,
        mode="rzf", rzf_factor=1.0, min_beta_scale=1e-8,
    ).to(H.dtype)
    return _mask_and_normalize_init(V, S_bool, P_max)


def grwmmse_parallel_vectorized(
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
    snapshot_steps: Sequence[int] = (),
    compute_dtype: torch.dtype = torch.complex128,
):
    """Batched/re-implemented ``grwmmse_solver_fixedS(..., mode="parallel")``.

    H [B,M,N,K] (a bare [M,N,K] input is promoted to B=1).  Every AP subproblem
    is solved for all M APs at once; the per-AP loop and the 40-step scalar
    bisection disappear.  Per-sample early stopping mirrors upstream's
    ``rel_change < delta`` break.  Returns ``(V, snapshots, executed_iters)``.
    ``snapshots[t]`` is V after outer iteration t (frozen at the sample's stop
    point, exactly as an upstream run with ``max_iter=t`` would return).
    The default is the original complex128 solver, regardless of input dtype.
    For precision diagnostics, complex64 also runs the RZF solves and EVD
    in complex64 and the power bisection in float32.
    """
    single = H.dim() == 3
    if single:
        H = H.unsqueeze(0)
        S = S.unsqueeze(0)
        if user_weights is not None and user_weights.dim() == 1:
            user_weights = user_weights.unsqueeze(0)

    B, M, N, K = H.shape
    if compute_dtype not in (torch.complex128, torch.complex64):
        raise ValueError("compute_dtype must be torch.complex128 or torch.complex64")
    cdtype = compute_dtype
    rdtype = torch.float64 if cdtype == torch.complex128 else torch.float32
    device = H.device
    H = H.to(device=device, dtype=cdtype)
    S = S.to(device=device)
    S_bool = (S > 0.5) if S.dtype != torch.bool else S

    if user_weights is None:
        mu = torch.ones((1, K), dtype=rdtype, device=device)
    else:
        mu = user_weights.to(device=device, dtype=rdtype)
        if mu.dim() == 1:
            mu = mu.view(1, K)

    if V_init is not None:
        V0 = V_init.to(device=device, dtype=cdtype)
        V = torch.stack([_mask_and_normalize_init(V0[b], S_bool[b], P_max) for b in range(B)], 0)
    else:
        V = torch.stack([_init_V(H[b], S_bool[b], P_max, noise) for b in range(B)], 0)

    snap_set = {int(t) for t in snapshot_steps}
    snapshots: Dict[int, torch.Tensor] = {}
    active = torch.ones(B, dtype=torch.bool, device=device)
    executed = 0

    for it in range(1, int(max_iter) + 1):
        V_old = V.clone()

        HV = torch.matmul(
            H.reshape(B, M * N, K).conj().transpose(-1, -2),
            V.reshape(B, M * N, K),
        )                                                     # [B,K,K]
        sig = HV.diagonal(dim1=-2, dim2=-1)                   # [B,K]
        total_pow = HV.abs().pow(2).sum(dim=-1).to(rdtype)
        denom_u = total_pow + float(noise)
        u = sig / denom_u.to(cdtype)
        w = 1.0 / (1.0 - (u.conj() * sig).real).clamp_min(1e-12)

        A_diag = (mu * w * (u.abs().pow(2))).to(rdtype)       # [B,K]
        C_diag = (mu * w).to(cdtype) * u                      # [B,K]
        A_view = A_diag.view(B, 1, 1, K)
        C_view = C_diag.view(B, 1, 1, K)

        H_A = H * A_view                                      # [B,M,N,K]
        Q = torch.matmul(H_A, H.conj().transpose(-1, -2))     # [B,M,N,N]
        HhV = torch.matmul(H.conj().transpose(-1, -2), V)     # [B,M,K,K]
        G_excl = HV.unsqueeze(1) - HhV                        # [B,M,K,K]

        term2 = torch.matmul(H_A, G_excl)                     # [B,M,N,K]
        term1 = -(H * C_view)                                 # [B,M,N,K]
        Bmat = (term1 + term2) * S_bool.unsqueeze(-2)

        evals, Ue = torch.linalg.eigh(Q)                      # [B,M,N], [B,M,N,N]
        Cmat = torch.matmul(Ue.conj().transpose(-1, -2), Bmat)
        absC2 = Cmat.abs().pow(2)

        lam = _waterfill_lambda_batch(evals, absC2, P_max)
        denom = (evals + lam.unsqueeze(-1)).clamp_min(1e-12).to(cdtype)
        V_new = -torch.matmul(Ue, Cmat / denom.unsqueeze(-1))
        V_new = V_new * S_bool.unsqueeze(-2)

        V_cand = beta * V_new + (1.0 - beta) * V_old
        # Parallel G-R-WMMSE step-size schedule of [9] (Yoo et al., WCL 2024).
        beta = beta * (1.0 - beta_decay * beta)

        # vectorised _numeric_safeguard_inplace (mask + per-AP rescale)
        V_cand = V_cand * S_bool.unsqueeze(-2)
        p_ap = V_cand.abs().pow(2).sum(dim=(-2, -1))           # [B,M]
        need = p_ap > (float(P_max) + 1e-8)
        scale = torch.where(
            need,
            torch.sqrt(torch.as_tensor(float(P_max), dtype=rdtype, device=device) / (p_ap + 1e-12)),
            torch.ones_like(p_ap),
        )
        V_cand = V_cand * scale.view(B, M, 1, 1)

        V = torch.where(active.view(B, 1, 1, 1), V_cand, V_old)
        executed = it

        if it in snap_set:
            snapshots[it] = V.detach().clone()

        if float(delta) > 0.0:
            num = torch.linalg.vector_norm((V - V_old).reshape(B, -1), dim=1)
            den = torch.linalg.vector_norm(V_old.reshape(B, -1), dim=1).clamp_min(1e-12)
            active = active & ~((num / den) < float(delta))
            if not bool(active.any()):
                break

    for t in snap_set:
        if t >= executed and t not in snapshots:
            snapshots[t] = V.detach().clone()

    if single:
        return V[0], {t: v[0] for t, v in snapshots.items()}, executed
    return V, snapshots, executed


# =========================================================================
# Mode-2 instrumented solvers (one AP at a time == one processor per AP)
# =========================================================================
def wmmse_solver_fixedS_jt_timed(
    H, S, P_max, noise,
    max_iter=100,
    user_weights=None,
    V_init=None,
    delta=1e-6,
    sweep_mode="sequential",
    damping=1.0,
):
    """Verbatim copy of ``wmmse_solver_fixedS_jt`` with timers.

    Returns ``(V, timing)`` where timing has ``init_s``, ``central_s[t]``,
    ``ap_s[t][i]``, ``executed``.  The AP loop body, its local G fold, the
    damping write-back (global), the per-AP numeric safeguard and the
    diagnostic trace are assigned exactly as described in the module docstring.
    """
    M, N, K = H.shape
    device = H.device
    cdtype = torch.complex128
    rdtype = torch.float64

    H = H.to(device=device, dtype=cdtype)
    S = S.to(device=device)
    S_bool = (S > 0.5) if S.dtype != torch.bool else S

    if user_weights is None:
        mu = torch.ones(K, dtype=rdtype, device=device)
    else:
        mu = user_weights.to(device=device, dtype=rdtype)

    def _compute_wsr(V_now):
        H_flat = H.reshape(M * N, K)
        V_flat = V_now.reshape(M * N, K)
        HV = H_flat.conj().T @ V_flat
        sig = HV.diagonal().abs().pow(2)
        inter = HV.abs().pow(2).sum(dim=1) - sig
        sinr = sig / (inter + float(noise))
        rate = torch.log2(1.0 + sinr)
        return float((mu * rate).sum().item())

    t_init0 = time.perf_counter()
    if V_init is not None:
        V = _mask_and_normalize_init(V_init.to(device=device, dtype=cdtype), S_bool, P_max)
    else:
        V = init_v_zf_rzf_per_ap(
            H, S.to(torch.float32), P_max, noise,
            mode="rzf", rzf_factor=1.0, min_beta_scale=1e-8,
        ).to(cdtype)
        V = _mask_and_normalize_init(V, S_bool, P_max)
    _ = _compute_wsr(V)
    init_s = time.perf_counter() - t_init0

    H_flat = H.reshape(M * N, K)
    central_s: List[float] = []
    ap_s: List[List[float]] = []
    executed = 0

    for _ in range(int(max_iter)):
        ap_times = [0.0] * M

        t0 = time.perf_counter()
        V_old = V.clone()
        V_work = V_old.clone()

        V_flat = V.reshape(M * N, K)
        G = H_flat.conj().T @ V_flat

        pow_mat = G.abs().pow(2)
        total_rx = pow_mat.sum(dim=1) + float(noise)
        diag_G = G.diagonal()

        u = diag_G / total_rx.to(cdtype)
        e = 1.0 - 2.0 * (u.conj() * diag_G).real + (u.abs().pow(2) * total_rx)
        e = e.clamp_min(1e-12)
        w = 1.0 / e
        a = (mu * w * (u.abs().pow(2))).to(rdtype)
        c = (mu * w).to(cdtype) * u
        t_central = time.perf_counter() - t0

        for i in range(M):
            ta = time.perf_counter()
            active_idx = torch.where(S_bool[i])[0]
            Ka = int(active_idx.numel())

            if Ka == 0:
                V[i] = torch.zeros((N, K), dtype=cdtype, device=device)
                ap_times[i] += time.perf_counter() - ta
                continue

            H_i = H[i]
            V_i_old = V_work[i]

            HhV_i_old = H_i.conj().T @ V_i_old
            G_excl = G - HhV_i_old

            H_iA = H_i * a.to(cdtype).view(1, K)
            Q_i = H_iA @ H_i.conj().T

            term2 = H_iA @ G_excl[:, active_idx]
            term1 = -(H_i[:, active_idx] * c[active_idx].view(1, Ka))
            B_i = term1 + term2

            evals, Ue = torch.linalg.eigh(Q_i)
            Cmat = Ue.conj().T @ B_i
            absC2 = Cmat.abs().pow(2)

            lam_opt = _waterfill_lambda(evals, absC2, N, P_max)

            denom = (evals + lam_opt).clamp_min(1e-12).to(cdtype)
            V_i_active = -Ue @ (Cmat / denom.view(N, 1))

            V_i_new = torch.zeros((N, K), dtype=cdtype, device=device)
            V_i_new[:, active_idx] = V_i_active
            V_work[i] = V_i_new

            if sweep_mode == "sequential":
                G = G_excl + (H_i.conj().T @ V_i_new)
            ap_times[i] += time.perf_counter() - ta

        t0 = time.perf_counter()
        if damping < 1.0:
            V = V_old + float(damping) * (V_work - V_old)
        else:
            V = V_work
        t_central += time.perf_counter() - t0

        # per-AP local numeric safeguard
        for i in range(V.shape[0]):
            ts = time.perf_counter()
            V[i][:, ~S_bool[i]] = 0
            p = (V[i].abs().pow(2)).sum().real
            if p > float(P_max) + 1e-8:
                V[i] *= torch.sqrt(
                    torch.tensor(float(P_max), dtype=rdtype, device=device) / (p + 1e-12)
                ).to(cdtype)
            ap_times[i] += time.perf_counter() - ts

        t0 = time.perf_counter()
        _ = _compute_wsr(V)
        V_old_norm = float(torch.norm(V - V_old).item())
        den_old = max(float(torch.norm(V_old).item()), 1e-12)
        rel_change = V_old_norm / den_old
        t_central += time.perf_counter() - t0

        central_s.append(t_central)
        ap_s.append(ap_times)
        executed += 1
        if rel_change < float(delta):
            break

    return V, {"init_s": init_s, "central_s": central_s, "ap_s": ap_s, "executed": executed}


def grwmmse_parallel_distributed_timed(
    H, S, P_max, noise,
    max_iter=30,
    user_weights=None,
    V_init=None,
    delta=1e-6,
    beta=0.7,
    beta_decay=0.1,
):
    """Verbatim copy of the upstream ``mode="parallel"`` branch, with timers.

    The dead ``d = sum_m vec(A H_m^H V_m)`` loop (computed and never used
    upstream) is omitted.  Returns ``(V, timing)`` with the same layout as the
    JT instrumented solver.
    """
    M, N, K = H.shape
    device = H.device
    cdtype = torch.complex128
    rdtype = torch.float64

    H = H.to(device=device, dtype=cdtype)
    S = S.to(device=device)
    S_bool = (S > 0.5) if S.dtype != torch.bool else S

    if user_weights is None:
        mu = torch.ones(K, dtype=rdtype, device=device)
    else:
        mu = user_weights.to(device=device, dtype=rdtype)

    def _compute_wsr(V_now):
        H_flat = H.reshape(M * N, K)
        V_flat = V_now.reshape(M * N, K)
        HV = H_flat.conj().T @ V_flat
        sig = HV.diagonal().abs().pow(2)
        inter = HV.abs().pow(2).sum(dim=1) - sig
        sinr = sig / (inter + float(noise))
        return float((mu * torch.log2(1.0 + sinr)).sum().item())

    t_init0 = time.perf_counter()
    if V_init is not None:
        V = _mask_and_normalize_init(V_init.to(device=device, dtype=cdtype), S_bool, P_max)
    else:
        V = init_v_zf_rzf_per_ap(
            H, S.to(torch.float32), P_max, noise,
            mode="rzf", rzf_factor=1.0, min_beta_scale=1e-8,
        ).to(cdtype)
        V = _mask_and_normalize_init(V, S_bool, P_max)
    _ = _compute_wsr(V)
    init_s = time.perf_counter() - t_init0

    central_s: List[float] = []
    ap_s: List[List[float]] = []
    executed = 0

    for _ in range(int(max_iter)):
        ap_times = [0.0] * M

        t0 = time.perf_counter()
        V_old = V.clone()

        H_flat = H.reshape(M * N, K)
        V_flat = V.reshape(M * N, K)
        HV = H_flat.conj().T @ V_flat

        sig = HV.diagonal()
        total_pow = HV.abs().pow(2).sum(dim=1).to(rdtype)
        denom_u = total_pow + float(noise)
        u = sig / denom_u.to(cdtype)
        w = 1.0 / (1.0 - (u.conj() * sig).real).clamp_min(1e-12)

        A_diag = (mu * w * (u.abs().pow(2))).to(rdtype)
        C_diag = (mu * w).to(cdtype) * u
        t_central = time.perf_counter() - t0

        V_new_all = []
        for i in range(M):
            ta = time.perf_counter()
            active_idx = torch.where(S_bool[i])[0]
            if active_idx.numel() == 0:
                V_new_all.append(torch.zeros((N, K), dtype=cdtype, device=device))
                ap_times[i] += time.perf_counter() - ta
                continue

            H_i = H[i]
            H_iA = H_i * A_diag.to(cdtype).view(1, K)
            Q_i = H_iA @ H_i.conj().T

            HhV_i_old = H_i.conj().T @ V[i]
            G_excl = HV - HhV_i_old
            term2 = H_iA @ G_excl[:, active_idx]
            term1 = -(H_i[:, active_idx] * C_diag[active_idx].view(1, -1))
            B_i = term1 + term2

            evals, Ue = torch.linalg.eigh(Q_i)
            Cmat = Ue.conj().T @ B_i
            absC2 = Cmat.abs().pow(2)

            lam_opt = _waterfill_lambda(evals, absC2, N, P_max)

            denom = (evals + lam_opt).clamp_min(1e-12).to(cdtype)
            V_i_active = -Ue @ (Cmat / denom.view(N, 1))

            V_i_new = torch.zeros((N, K), dtype=cdtype, device=device)
            V_i_new[:, active_idx] = V_i_active
            V_new_all.append(V_i_new)
            ap_times[i] += time.perf_counter() - ta

        for i in range(M):
            ta = time.perf_counter()
            V[i] = beta * V_new_all[i] + (1.0 - beta) * V_old[i]
            ap_times[i] += time.perf_counter() - ta
        # Parallel G-R-WMMSE step-size schedule of [9] (Yoo et al., WCL 2024).
        beta = beta * (1.0 - beta_decay * beta)

        for i in range(V.shape[0]):
            ts = time.perf_counter()
            V[i][:, ~S_bool[i]] = 0
            p = (V[i].abs().pow(2)).sum().real
            if p > float(P_max) + 1e-8:
                V[i] *= torch.sqrt(
                    torch.tensor(float(P_max), dtype=rdtype, device=device) / (p + 1e-12)
                ).to(cdtype)
            ap_times[i] += time.perf_counter() - ts

        t0 = time.perf_counter()
        _ = _compute_wsr(V)
        V_old_norm = float(torch.norm(V - V_old).item())
        den_old = max(float(torch.norm(V_old).item()), 1e-12)
        rel_change = V_old_norm / den_old
        t_central += time.perf_counter() - t0

        central_s.append(t_central)
        ap_s.append(ap_times)
        executed += 1
        if rel_change < float(delta):
            break

    return V, {"init_s": init_s, "central_s": central_s, "ap_s": ap_s, "executed": executed}


# =========================================================================
# Test set and timing helpers
# =========================================================================
def collect_samples(cfg: EvalConfig, K: int, num_maps: int):
    H_list, S_list, w_list = [], [], []
    cf_net, real_noise = None, None
    for map_idx in range(int(num_maps)):
        cf_net, H_set = generate_test_set(cfg, K, map_idx)
        if real_noise is None:
            real_noise = _get_noise_power(cf_net)
        wB = _prepare_weights(H_set * (1.0 / math.sqrt(real_noise)))
        S = build_topk_association_batch(H_set, cf_net)
        for j in range(H_set.size(0)):
            H_list.append(H_set[j].contiguous())
            S_list.append(S[j].contiguous())
            w_list.append(wB[j].contiguous())
    return cf_net, real_noise, H_list, S_list, w_list


def summarise(xs: Sequence[float]) -> Dict[str, float]:
    xs = sorted(float(x) for x in xs)
    n = len(xs)
    return {
        "n": n,
        "mean_ms": statistics.fmean(xs) * 1e3,
        "std_ms": (statistics.stdev(xs) * 1e3) if n > 1 else 0.0,
        "p50_ms": xs[n // 2] * 1e3,
        "p95_ms": xs[min(n - 1, int(round(0.95 * (n - 1))))] * 1e3,
        "min_ms": xs[0] * 1e3,
        "max_ms": xs[-1] * 1e3,
    }


def time_callable(fn, n: int, warmup: int = 1) -> Dict[str, float]:
    for _ in range(int(warmup)):
        fn(0)
    times = []
    for i in range(int(n)):
        t0 = time.perf_counter()
        fn(i)
        times.append(time.perf_counter() - t0)
    return summarise(times)


def _model_forward(model, kind: str, H1, S1, w1, P_max: float):
    if kind == "sparse":
        return model(H1, S=S1, user_weights=w1, return_aux=False)
    if kind == "deepfp_cf":
        return model(H1, S1, P_max=P_max, user_weights=w1)
    raise ValueError(kind)


def _head_postprocess(V, S1, P_max: float):
    return _per_ap_leq_norm_B(_mask_by_S_B(V, S1), P_max)


def _prep_cpu(H_list, S_list, w_list, scale, i):
    return (
        (H_list[i] * scale).unsqueeze(0).to(torch.complex64),
        S_list[i].unsqueeze(0).to(torch.float32),
        w_list[i].unsqueeze(0).to(torch.float32),
    )


def time_model_cpu(model, kind, H_list, S_list, w_list, scale, P_max, n, warmup):
    model = model.to(torch.device("cpu")).eval()
    with torch.inference_mode():
        H1, S1, w1 = _prep_cpu(H_list, S_list, w_list, scale, 0)
        _head_postprocess(_model_forward(model, kind, H1, S1, w1, P_max), S1, P_max)

        full = []
        for i in range(n):
            H1, S1, w1 = _prep_cpu(H_list, S_list, w_list, scale, i)
            t0 = time.perf_counter()
            V = _model_forward(model, kind, H1, S1, w1, P_max)
            _head_postprocess(V, S1, P_max)
            full.append(time.perf_counter() - t0)

        H1, S1, w1 = _prep_cpu(H_list, S_list, w_list, scale, 0)
        _model_forward(model, kind, H1, S1, w1, P_max)

        fwd = []
        for i in range(n):
            H1, S1, w1 = _prep_cpu(H_list, S_list, w_list, scale, i)
            t0 = time.perf_counter()
            _model_forward(model, kind, H1, S1, w1, P_max)
            fwd.append(time.perf_counter() - t0)
    return summarise(full), summarise(fwd)


def time_model_gpu(model, kind, H_list, S_list, w_list, scale, P_max, n, warmup, device):
    model = model.to(device).eval()
    gpu_inputs = []
    with torch.inference_mode():
        for i in range(n):
            H1, S1, w1 = _prep_cpu(H_list, S_list, w_list, scale, i)
            gpu_inputs.append((H1.to(device), S1.to(device), w1.to(device)))

        H1, S1, w1 = gpu_inputs[0]
        _head_postprocess(_model_forward(model, kind, H1, S1, w1, P_max), S1, P_max)
        torch.cuda.synchronize()

        full = []
        for H1, S1, w1 in gpu_inputs:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            V = _model_forward(model, kind, H1, S1, w1, P_max)
            _head_postprocess(V, S1, P_max)
            torch.cuda.synchronize()
            full.append(time.perf_counter() - t0)

        H1, S1, w1 = gpu_inputs[0]
        _model_forward(model, kind, H1, S1, w1, P_max)
        torch.cuda.synchronize()

        fwd = []
        for H1, S1, w1 in gpu_inputs:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _model_forward(model, kind, H1, S1, w1, P_max)
            torch.cuda.synchronize()
            fwd.append(time.perf_counter() - t0)
    model = model.to(torch.device("cpu"))
    return summarise(full), summarise(fwd)


# =========================================================================
# Reference WSR tables (read, never re-run)
# =========================================================================
def read_wmmse_sweep(path: Path) -> Dict[Tuple[str, int], Dict[str, float]]:
    out: Dict[Tuple[str, int], Dict[str, float]] = {}
    if not path.exists():
        return out
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[(row["algo"], int(row["iter"]))] = {
                "wsr": float(row["wsr"]),
                "ms_single": float(row["ms_per_sample_single"]),
                "ms_parallel": float(row["ms_per_sample_parallel"]),
            }
    return out


def read_main_table(path: Path) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not path.exists():
        return out
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[row["row"]] = float(row["mean_wsr_bps_hz"])
    return out


# Unverified cache values must never be paired with a measured checkpoint.
def learned_reference_row(name, cpu, gpu, reference_wsr, reference_source):
    return {
        "model": name, "wsr_K30": None, "wsr_source": None,
        "wsr_checkpoint_match": False,
        "unpaired_reference_wsr": reference_wsr,
        "unpaired_reference_wsr_source": reference_source,
        "checkpoint_path": cpu.get("checkpoint_path") or gpu.get("checkpoint_path"),
        "cpu_multithread_ms": cpu.get("head_pipeline", {}).get("mean_ms"),
        "gpu_cuda_ms": gpu.get("head_pipeline", {}).get("mean_ms"),
        "distributed_iter_ms": None, "distributed_total_ms": None,
    }


# =========================================================================
# WSR of the fast vectorised G-R-WMMSE over the full 1000-sample K=30 set
# =========================================================================
def vectorized_grwmmse_wsr(
    cf_net, H_list, S_list, w_list, noise, P_max, steps, chunk_size, delta=1e-6,
):
    steps = sorted(int(s) for s in steps)
    tmax = max(steps)
    per_step: Dict[int, List[float]] = {t: [] for t in steps}
    executed_all: List[int] = []

    for start in range(0, len(H_list), int(chunk_size)):
        stop = min(start + int(chunk_size), len(H_list))
        Hc = torch.stack([H_list[i] for i in range(start, stop)], 0).to(torch.complex128)
        Sc = torch.stack([S_list[i] for i in range(start, stop)], 0).to(torch.float32)
        wc = torch.stack([w_list[i] for i in range(start, stop)], 0).to(torch.float64)

        with torch.inference_mode():
            _, snapshots, executed = grwmmse_parallel_vectorized(
                Hc, Sc, P_max, noise, max_iter=tmax, user_weights=wc,
                delta=delta, snapshot_steps=steps,
            )
            executed_all.append(executed)
            for t in steps:
                Vt = snapshots[t]
                wsr = wsr_metric(cf_net, Hc, Vt, Sc, wc, noise)
                per_step[t].extend(float(x) for x in wsr.tolist())

    out = {}
    for t in steps:
        vals = per_step[t]
        out[t] = {
            "mean_wsr": statistics.fmean(vals),
            "std_wsr": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            "n": len(vals),
        }
    return out, executed_all


# =========================================================================
# Main
# =========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K_list", nargs="+", type=int, default=[10, 20, 30, 40, 50])
    ap.add_argument("--K_main", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--time_samples", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--wmmse_iters", nargs="+", type=int, default=WMMSE_ITERS)
    ap.add_argument("--gr_iters", nargs="+", type=int, default=GR_ITERS)
    ap.add_argument("--wsr_steps", nargs="+", type=int, default=WSR_STEPS)
    ap.add_argument("--wsr_maps", type=int, default=100,
                    help="maps used for the 1000-sample vectorised G-R-WMMSE WSR")
    ap.add_argument("--wsr_chunk", type=int, default=50)
    ap.add_argument("--gpu", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--models", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sparse_dir", type=str, default=DEFAULT_SPARSE_DIR)
    ap.add_argument("--deepfp_dir", type=str, default=DEFAULT_DEEPFP_DIR)
    ap.add_argument("--out_dir", type=str, default="compare/results/baseline_v3")
    ap.add_argument("--out_stem", type=str, default="parallel_latency_K30")
    ap.add_argument("--sweep_csv", type=str,
                    default="compare/results/wmmse_iter_sweep_v2_K30.csv")
    ap.add_argument("--main_table_csv", type=str,
                    default="compare/results/main_table_K30.csv")
    args = ap.parse_args()

    K_list = [int(k) for k in args.K_list]
    if args.K_main not in K_list:
        K_list = sorted(set(K_list + [int(args.K_main)]))
    time_samples = int(args.time_samples)
    wmmse_iters = sorted({int(t) for t in args.wmmse_iters if int(t) > 0})
    gr_iters = sorted({int(t) for t in args.gr_iters if int(t) > 0})
    dist_tmax = max(wmmse_iters + gr_iters) if (wmmse_iters or gr_iters) else 100
    n_cpu = int(os.cpu_count() or 1)

    ref_sweep = read_wmmse_sweep(Path(PROJECT_ROOT) / args.sweep_csv)
    ref_main = read_main_table(Path(PROJECT_ROOT) / args.main_table_csv)

    print("=" * 78)
    print("Parallel-inference latency (K=30 focus)")
    print(f"  K_list={K_list}  K_main={args.K_main}  samples={time_samples}")
    print(f"  CPU threads (mode 1) = {n_cpu}; mode 2 = 1 thread/AP")
    print(f"  test set: seed={args.seed}, hotspot ON, {args.wsr_maps}x10 maps/fades")
    print(f"  torch={torch.__version__}  cuda={torch.cuda.is_available()}"
          + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    print("=" * 78, flush=True)

    payload: Dict[str, Any] = {
        "protocol": {
            "script": "scripts/measure/measure_parallel_latency_K30.py",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "K_main": int(args.K_main),
            "K_list": K_list,
            "test_set": {
                "seed": int(args.seed), "use_hotspot": True,
                "num_maps": int(args.wsr_maps), "test_size": 10,
                "timed_samples": time_samples,
                "association": "topk (AP_limit=8, UE_limit=4)",
                "noise_power": "physical (6.3e-14) for classical solvers; "
                               "H_scaled/noise=1 for learned models",
            },
            "mode1": {
                "cpu_threads": n_cpu, "batch_size": 1,
                "grwmmse": "M-vectorised parallel branch",
                "jt_wmmse": "upstream sequential AP loop, multi-threaded",
                "learned": "head pipeline (forward + mask/projection), batch=1",
                "gpu": "CUDA, batch=1, torch.cuda.synchronize, device-resident inputs"
                       if args.gpu and torch.cuda.is_available() else "disabled",
            },
            "mode2": {
                "cpu_threads": 1, "batch_size": 1,
                "grwmmse": "sum_t [central + max_i AP_i] (AP-parallel)",
                "jt_wmmse": "sum_t [central + sum_i AP_i] (AP-sequential dependency)",
                "init": "RZF initialiser timed separately (init_ms)",
                "omitted": "dead d-aggregation in upstream parallel G-R branch",
            },
            "warmup": int(args.warmup),
            "torch": torch.__version__,
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "identity_checks": {},
        "mode1_cpu_multithread": {},
        "mode1_gpu_cuda": {},
        "mode2_distributed": {},
        "wmmse_grwmmse_wsr_1000_K30": {},
        "main_table_K30": [],
    }
    csv_rows: List[Dict[str, Any]] = []

    out_dir = Path(PROJECT_ROOT) / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{args.out_stem}.json"
    csv_path = out_dir / f"{args.out_stem}.csv"
    csv_cols = ["model", "K", "iters", "mode", "device", "timed_unit", "n",
                "mean_ms", "std_ms", "p50_ms", "p95_ms", "min_ms", "max_ms",
                "forward_only_mean_ms", "init_ms", "wsr", "checkpoint_path", "note"]

    def write_outputs():
        payload["main_table_K30"] = build_main_table()
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=csv_cols)
            writer.writeheader()
            for r in csv_rows:
                writer.writerow({k: ("" if r.get(k) is None else r.get(k))
                                 for k in csv_cols})

    def build_main_table() -> List[Dict[str, Any]]:
        _K = int(args.K_main)
        _mode1 = payload["mode1_cpu_multithread"].get(f"K{_K}", {})
        _gpu = payload["mode1_gpu_cuda"].get(f"K{_K}", {})
        _mode2 = payload["mode2_distributed"].get(f"K{_K}", {})
        _vec = payload["wmmse_grwmmse_wsr_1000_K30"].get("results", {})
        rows: List[Dict[str, Any]] = []

        def _add(name, wsr, cpu_ms, gpu_ms, dist_ms, dist_init):
            rows.append({
                "model": name,
                "wsr_K30": wsr,
                "cpu_multithread_ms": cpu_ms,
                "gpu_cuda_ms": gpu_ms,
                "distributed_iter_ms": dist_ms,
                "distributed_total_ms": (
                    (dist_ms + dist_init)
                    if (dist_ms is not None and dist_init is not None) else None),
            })

        for t in wmmse_iters:
            src = ref_sweep.get(("WMMSE", t))
            m2 = _mode2.get("WMMSE", {}).get(f"WMMSE@{t}", {})
            _add(f"WMMSE@{t}", src["wsr"] if src else None,
                 _mode1.get(f"WMMSE@{t}", {}).get("mean_ms"), None,
                 m2.get("mean_ms"), m2.get("init_mean_ms"))
        for t in gr_iters:
            b = _vec.get(t)
            src = ref_sweep.get(("G-R-WMMSE", t))
            wsr = b["mean_wsr"] if b else (src["wsr"] if src else None)
            m2 = _mode2.get("G-R-WMMSE", {}).get(f"G-R-WMMSE@{t}", {})
            _add(f"G-R-WMMSE@{t}", wsr,
                 _mode1.get(f"G-R-WMMSE@{t}", {}).get("mean_ms"), None,
                 m2.get("mean_ms"), m2.get("init_mean_ms"))
        _wsr_keys = {"DeepFP-CF": ("DeepFP-CF",),
                     "Sparse unfolding": ("AS-DUGNN v2 (Ours)", "SKA-DU (Ours)")}
        for name, keys in _wsr_keys.items():
            ref_key = next((key for key in keys if key in ref_main), None)
            source = ({"path": str((Path(PROJECT_ROOT) / args.main_table_csv).resolve()),
                       "row": ref_key} if ref_key is not None else None)
            rows.append(learned_reference_row(
                name, _mode1.get(name, {}), _gpu.get(name, {}),
                ref_main.get(ref_key), source))
        return rows

    # ------------------------------------------------------------------
    # Per-K measurements
    # ------------------------------------------------------------------
    for K in K_list:
        is_main = (K == int(args.K_main))
        n_maps = int(args.wsr_maps) if is_main else 2
        cfg = EvalConfig(K_list=[K], seed=int(args.seed), use_hotspot=True,
                         num_maps=n_maps, test_size=10)
        print(f"\n[K={K}] collecting {n_maps}x10 samples ...", flush=True)
        cf_net, real_noise, H_list, S_list, w_list = collect_samples(cfg, K, n_maps)
        n = min(time_samples, len(H_list))
        scale = 1.0 / math.sqrt(real_noise)
        P_max = float(cf_net.P_max)
        print(f"[K={K}] collected {len(H_list)}; timing first {n}; "
              f"noise={real_noise:.3e} P_max={P_max}", flush=True)

        # Pre-convert classical solver inputs once (conversion not timed).
        Hs = [h.to(torch.complex128) for h in H_list[:n]]
        Ss = [s.to(torch.float32) for s in S_list[:n]]
        ws = [w.to(torch.float64) for w in w_list[:n]]

        # Mode 2 models one processor per AP: one CPU thread.
        torch.set_num_threads(1)

        # ---------------- identity: vectorised vs upstream G-R-WMMSE -------
        V_up = grwmmse_solver_fixedS(
            H=Hs[0], S=Ss[0], P_max=P_max, noise=real_noise, max_iter=100,
            user_weights=ws[0], V_init=None, delta=0.0, rho_tilde=None,
            mode="parallel", return_trace=False)
        V_vec, _, executed_vec = grwmmse_parallel_vectorized(
            Hs[0], Ss[0], P_max, real_noise, max_iter=100, user_weights=ws[0],
            V_init=None, delta=0.0)
        H1 = Hs[0].unsqueeze(0); S1 = Ss[0].unsqueeze(0)
        w1 = ws[0].unsqueeze(0)
        wsr_up = float(wsr_metric(cf_net, H1, V_up.unsqueeze(0), S1, w1, real_noise)[0])
        wsr_vec = float(wsr_metric(cf_net, H1, V_vec.unsqueeze(0), S1, w1, real_noise)[0])
        diff = abs(wsr_up - wsr_vec)
        max_v = float((V_up - V_vec).abs().max())
        check = {
            "K": K,
            "iterations": 100,
            "delta": 0.0,
            "upstream_wsr": wsr_up,
            "vectorized_wsr": wsr_vec,
            "abs_wsr_diff": diff,
            "max_abs_V_diff": max_v,
            "tolerance": 1e-9,
            "pass": bool(diff <= 1e-9),
        }
        payload["identity_checks"][f"K{K}"] = check
        print(f"[K={K}] identity  vectorised-vs-upstream G-R-WMMSE "
              f"|dWSR|={diff:.3e} max|dV|={max_v:.2e} "
              f"{'PASS' if check['pass'] else 'FAIL'}", flush=True)
        if not check["pass"]:
            raise SystemExit(f"vectorised G-R-WMMSE failed identity check at K={K}")

        # ---------------- Mode 2: instrumented distributed model ----------
        print(f"[K={K}] mode 2: distributed wall-clock decomposition ...", flush=True)
        mode2_this: Dict[str, Any] = {}
        for algo, fn_timed, agg, iters_list in (
            ("WMMSE", wmmse_solver_fixedS_jt_timed, "sum", wmmse_iters),
            ("G-R-WMMSE", grwmmse_parallel_distributed_timed, "max", gr_iters),
        ):
            # warm-up at the longest horizon
            fn_timed(Hs[0], Ss[0], P_max, real_noise, max_iter=dist_tmax,
                     user_weights=ws[0], V_init=None, delta=1e-6)
            per_iter_cum_seq: Dict[int, List[float]] = {t: [] for t in iters_list}
            per_iter_cum_par: Dict[int, List[float]] = {t: [] for t in iters_list}
            init_list, exec_list = [], []
            first_V = None
            central_diag: List[List[float]] = []
            apmax_diag: List[List[float]] = []
            apsum_diag: List[List[float]] = []
            for i in range(n):
                Vd, timing = fn_timed(
                    Hs[i], Ss[i], P_max, real_noise, max_iter=dist_tmax,
                    user_weights=ws[i], V_init=None, delta=1e-6)
                if first_V is None:
                    first_V = Vd.detach().clone()
                init_list.append(timing["init_s"] * 1e3)
                exec_list.append(int(timing["executed"]))
                cum_par, cum_seq = [], []
                acc_par = acc_seq = 0.0
                for t in range(len(timing["central_s"])):
                    central = timing["central_s"][t]
                    aps = timing["ap_s"][t]
                    m = max(aps) if aps else 0.0
                    s = sum(aps)
                    acc_par += central + m
                    acc_seq += central + s
                    cum_par.append(acc_par * 1e3)
                    cum_seq.append(acc_seq * 1e3)
                    if i == 0:
                        central_diag.append(central * 1e3)
                        apmax_diag.append(m * 1e3)
                        apsum_diag.append(s * 1e3)
                for t in iters_list:
                    idx = min(t, len(cum_seq)) - 1
                    per_iter_cum_seq[t].append(cum_seq[idx])
                    per_iter_cum_par[t].append(cum_par[idx])

            mode2_algo = {}
            for t in iters_list:
                st_par = summarise([x / 1e3 for x in per_iter_cum_par[t]])
                st_seq = summarise([x / 1e3 for x in per_iter_cum_seq[t]])
                # headline model: WMMSE has an AP-sequential dependency (sum),
                # G-R-WMMSE's parallel branch runs all APs concurrently (max).
                st = st_seq if algo == "WMMSE" else st_par
                st["parallel_model_mean_ms"] = st_par["mean_ms"]
                st["sequential_model_mean_ms"] = st_seq["mean_ms"]
                st["init_mean_ms"] = statistics.fmean(init_list)
                st["executed_iters"] = exec_list
                st["requested_iters"] = t
                st["distributed_total_ms"] = st["mean_ms"] + statistics.fmean(init_list)
                mode2_algo[f"{algo}@{t}"] = st
                csv_rows.append({
                    "model": algo, "K": K, "iters": t,
                    "mode": "distributed_ap_parallel" if algo != "WMMSE"
                            else "distributed_ap_sequential",
                    "device": "cpu", "timed_unit": "per-sample distributed wall-clock",
                    **{k: st[k] for k in
                       ("n", "mean_ms", "std_ms", "p50_ms", "p95_ms", "min_ms", "max_ms")},
                    "forward_only_mean_ms": "",
                    "init_ms": st["init_mean_ms"],
                    "wsr": "",
                    "note": f"sum_t(central + {'max' if algo != 'WMMSE' else 'sum'}_i AP_i); "
                            f"parallel_model={st_par['mean_ms']:.2f} ms; "
                            f"sequential_model={st_seq['mean_ms']:.2f} ms; "
                            f"executed={sorted(set(exec_list))}",
                })

            # instrumented copy must reproduce upstream exactly (delta=0, 100 iters)
            if algo == "WMMSE":
                V_ref = wmmse_solver_fixedS_jt(
                    H=Hs[0], S=Ss[0], P_max=P_max, noise=real_noise, max_iter=100,
                    user_weights=ws[0], V_init=None, delta=0.0, return_trace=False)
            else:
                V_ref = grwmmse_solver_fixedS(
                    H=Hs[0], S=Ss[0], P_max=P_max, noise=real_noise, max_iter=100,
                    user_weights=ws[0], V_init=None, delta=0.0, rho_tilde=None,
                    mode="parallel", return_trace=False)
            V_inst, timing_ref = fn_timed(
                Hs[0], Ss[0], P_max, real_noise, max_iter=100,
                user_weights=ws[0], V_init=None, delta=0.0)
            inst_diff = float((V_ref - V_inst).abs().max())
            mode2_algo["instrumented_vs_upstream_max_abs_V_diff"] = inst_diff
            mode2_algo["central_ms_by_iter_mean_sample0"] = central_diag
            mode2_algo["ap_max_ms_by_iter_mean_sample0"] = apmax_diag
            mode2_algo["ap_sum_ms_by_iter_mean_sample0"] = apsum_diag
            mode2_this[algo] = mode2_algo
            _t_last = max(iters_list)
            print(f"[K={K}]   {algo:<10} distributed @{_t_last} = "
                  f"{mode2_algo[f'{algo}@{_t_last}']['mean_ms']:.2f} ms "
                  f"(+init {mode2_algo[f'{algo}@{_t_last}']['init_mean_ms']:.2f} ms)  "
                  f"instrumented|dV|={inst_diff:.1e}", flush=True)
        payload["mode2_distributed"][f"K{K}"] = mode2_this

        # ---------------- Mode 1: CPU multi-thread -------------------------
        torch.set_num_threads(n_cpu)
        print(f"[K={K}] mode 1: CPU {n_cpu} threads ...", flush=True)
        mode1_this: Dict[str, Any] = {}

        # --- G-R-WMMSE: M-vectorised ---
        for t in gr_iters:
            def _gr(i, _t=t):
                grwmmse_parallel_vectorized(
                    Hs[i], Ss[i], P_max, real_noise, max_iter=_t,
                    user_weights=ws[i], V_init=None, delta=1e-6)
            st = time_callable(_gr, n, args.warmup)
            mode1_this[f"G-R-WMMSE@{t}"] = st
            csv_rows.append({
                "model": "G-R-WMMSE", "K": K, "iters": t,
                "mode": "cpu_multithread", "device": "cpu",
                "timed_unit": "solver call (vectorised AP-parallel)",
                **{k: st[k] for k in
                   ("n", "mean_ms", "std_ms", "p50_ms", "p95_ms", "min_ms", "max_ms")},
                "forward_only_mean_ms": "", "init_ms": "", "wsr": "",
                "note": f"torch_threads={n_cpu}",
            })
            print(f"[K={K}]   G-R-WMMSE@{t:<3} {st['mean_ms']:9.3f} ms", flush=True)

        # --- JT-WMMSE: upstream sequential, multi-threaded ---
        for t in wmmse_iters:
            def _wm(i, _t=t):
                wmmse_solver_fixedS_jt(
                    H=Hs[i], S=Ss[i], P_max=P_max, noise=real_noise, max_iter=_t,
                    user_weights=ws[i], V_init=None, delta=1e-6, return_trace=False)
            st = time_callable(_wm, n, args.warmup)
            mode1_this[f"WMMSE@{t}"] = st
            csv_rows.append({
                "model": "WMMSE", "K": K, "iters": t,
                "mode": "cpu_multithread", "device": "cpu",
                "timed_unit": "solver call (upstream AP-sequential)",
                **{k: st[k] for k in
                   ("n", "mean_ms", "std_ms", "p50_ms", "p95_ms", "min_ms", "max_ms")},
                "forward_only_mean_ms": "", "init_ms": "", "wsr": "",
                "note": f"torch_threads={n_cpu}",
            })
            print(f"[K={K}]   WMMSE@{t:<6} {st['mean_ms']:9.3f} ms", flush=True)

        # --- learned models ---
        if args.models:
            as_dir = resolve_run_arg(args.sparse_dir.format(K=K))
            fp_dir = resolve_run_arg(args.deepfp_dir.format(K=K))
            base_cfg = make_base_cfg(cfg, K)
            cf_ref = gen_model(base_cfg)
            as_model = load_sparse_unfolding(as_dir, cf_ref, torch.device("cpu"))
            fp_model = load_deepfp_cf(fp_dir, cf_ref, torch.device("cpu"))
            if as_model is None or fp_model is None:
                raise SystemExit(f"failed to load a checkpoint for K={K}")
            learned = (("Sparse unfolding", as_model, "sparse", as_dir),
                       ("DeepFP-CF", fp_model, "deepfp_cf", fp_dir))
            for name, model, kind, checkpoint_dir in learned:
                full, fwd = time_model_cpu(model, kind, H_list, S_list, w_list,
                                           scale, P_max, n, args.warmup)
                mode1_this[name] = {"head_pipeline": full, "forward_only": fwd,
                                    "checkpoint_dir": str(checkpoint_dir),
                                    "checkpoint_path": _auto_pick_ckpt(checkpoint_dir)}
                csv_rows.append({
                    "model": name, "K": K, "iters": "", "mode": "cpu_multithread",
                    "device": "cpu", "timed_unit": "head pipeline",
                    **{k: full[k] for k in
                       ("n", "mean_ms", "std_ms", "p50_ms", "p95_ms", "min_ms", "max_ms")},
                    "forward_only_mean_ms": fwd["mean_ms"], "init_ms": "", "wsr": "",
                    "checkpoint_path": _auto_pick_ckpt(checkpoint_dir),
                    "note": f"torch_threads={n_cpu}",
                })
                print(f"[K={K}]   {name:<12} CPU head {full['mean_ms']:8.3f} ms "
                      f"(fwd {fwd['mean_ms']:8.3f})", flush=True)
        payload["mode1_cpu_multithread"][f"K{K}"] = mode1_this

        # ---------------- Mode 1: GPU --------------------------------------
        if args.models and args.gpu and torch.cuda.is_available():
            print(f"[K={K}] mode 1: CUDA ...", flush=True)
            dev = torch.device("cuda")
            gpu_this: Dict[str, Any] = {}
            as_dir = resolve_run_arg(args.sparse_dir.format(K=K))
            fp_dir = resolve_run_arg(args.deepfp_dir.format(K=K))
            base_cfg = make_base_cfg(cfg, K)
            cf_ref = gen_model(base_cfg)
            for name, loader, kind, rdir in (
                ("Sparse unfolding", load_sparse_unfolding, "sparse", as_dir),
                ("DeepFP-CF", load_deepfp_cf, "deepfp_cf", fp_dir),
            ):
                model = loader(rdir, cf_ref, torch.device("cpu"))
                if model is None:
                    raise SystemExit(f"failed to load {name} for K={K}")
                full, fwd = time_model_gpu(model, kind, H_list, S_list, w_list,
                                           scale, P_max, n, args.warmup, dev)
                del model
                torch.cuda.empty_cache()
                gpu_this[name] = {"head_pipeline": full, "forward_only": fwd,
                                  "device": torch.cuda.get_device_name(0),
                                  "checkpoint_dir": str(rdir),
                                  "checkpoint_path": _auto_pick_ckpt(rdir)}
                csv_rows.append({
                    "model": name, "K": K, "iters": "", "mode": "gpu_cuda",
                    "device": torch.cuda.get_device_name(0), "timed_unit": "head pipeline",
                    **{k: full[k] for k in
                       ("n", "mean_ms", "std_ms", "p50_ms", "p95_ms", "min_ms", "max_ms")},
                    "forward_only_mean_ms": fwd["mean_ms"], "init_ms": "", "wsr": "",
                    "checkpoint_path": _auto_pick_ckpt(rdir),
                    "note": "batch=1, device-resident inputs, cuda.synchronize",
                })
                print(f"[K={K}]   {name:<12} GPU head {full['mean_ms']:8.3f} ms "
                      f"(fwd {fwd['mean_ms']:8.3f})", flush=True)
            payload["mode1_gpu_cuda"][f"K{K}"] = gpu_this

        # ---------------- full 1000-sample fast WSR (K_main only) -----------
        if is_main:
            steps = sorted({int(t) for t in args.wsr_steps})
            print(f"[K={K}] vectorised G-R-WMMSE WSR on {len(H_list)} samples "
                  f"at iters {steps} ...", flush=True)
            t0 = time.perf_counter()
            wsr_block, executed_all = vectorized_grwmmse_wsr(
                cf_net, H_list, S_list, w_list, real_noise, P_max,
                steps, args.wsr_chunk, delta=1e-6)
            wall = time.perf_counter() - t0
            for t in steps:
                src = ref_sweep.get(("G-R-WMMSE", t))
                block = wsr_block[t]
                block["source_csv_wsr"] = src["wsr"] if src else None
                block["abs_diff_vs_source"] = (
                    abs(block["mean_wsr"] - src["wsr"]) if src else None)
                block["match_source_1e-6"] = (
                    bool(abs(block["mean_wsr"] - src["wsr"]) <= 1e-6) if src else None)
            payload["wmmse_grwmmse_wsr_1000_K30"] = {
                "n_samples": len(H_list),
                "iters": steps,
                "wall_s": wall,
                "executed_iters_per_chunk": sorted(set(executed_all)),
                "results": wsr_block,
            }
            print(f"[K={K}]   vectorised 1000-sample WSR wall = {wall:.2f} s", flush=True)
            for t in steps:
                b = wsr_block[t]
                src_txt = (f" (source {b['source_csv_wsr']:.6f}, "
                           f"|d|={b['abs_diff_vs_source']:.2e})"
                           if b["source_csv_wsr"] is not None else "")
                print(f"[K={K}]     G-R-WMMSE@{t:<3} WSR={b['mean_wsr']:.6f}{src_txt}",
                      flush=True)

        # partial results are valid even if a later K crashes
        write_outputs()

    # ------------------------------------------------------------------
    # Main K=30 comparison table (existing WSRs + measured latencies)
    # ------------------------------------------------------------------
    K = int(args.K_main)
    rows_out = payload["main_table_K30"]
    write_outputs()

    # ------------------------------------------------------------------
    # Print
    # ------------------------------------------------------------------
    print("\n" + "=" * 104)
    print(f"K={args.K_main} PARALLEL INFERENCE LATENCY  ({time_samples} samples, hotspot ON, seed "
          f"{args.seed}, M=50, N=4)")
    if int(args.K_main) != 30:
        print(f"NOTE: the WSR column is the K=30 reference table, not K={args.K_main}.")
    print("-" * 104)
    hdr = (f"{'model':<16}{'WSR':>10}"
           f"{'CPU-mt ms':>13}{'GPU ms':>11}"
           f"{'Dist-iter ms':>15}{'Dist+init ms':>14}")
    print(hdr)
    print("-" * 104)
    for r in rows_out:
        def _f(x, w, p=2):
            return f"{x:>{w}.{p}f}" if isinstance(x, (int, float)) else f"{'--':>{w}}"
        print(f"{r['model']:<16}{_f(r['wsr_K30'], 10)}"
              f"{_f(r['cpu_multithread_ms'], 13, 3)}"
              f"{_f(r['gpu_cuda_ms'], 11, 3)}"
              f"{_f(r['distributed_iter_ms'], 15, 3)}"
              f"{_f(r['distributed_total_ms'], 14, 3)}")
    print("=" * 104)

    # per-K compact table
    print("\nLatency vs K (mean ms/sample, CPU multi-thread; GPU for learned models)")
    print("-" * 104)
    names = (["WMMSE@100", "G-R-WMMSE@100", "G-R-WMMSE@10", "DeepFP-CF", "Sparse unfolding"])
    print(f"{'model':<16}" + "".join(f"{'K=' + str(k):>14}" for k in K_list))
    for name in names:
        vals = []
        for k in K_list:
            m1k = payload["mode1_cpu_multithread"].get(f"K{k}", {})
            g1k = payload["mode1_gpu_cuda"].get(f"K{k}", {})
            if name in ("DeepFP-CF", "Sparse unfolding"):
                v = g1k.get(name, {}).get("head_pipeline", {}).get("mean_ms", None)
                if v is None:
                    v = m1k.get(name, {}).get("head_pipeline", {}).get("mean_ms", None)
            else:
                v = m1k.get(name, {}).get("mean_ms", None)
            vals.append(f"{v:>14.3f}" if isinstance(v, (int, float)) else f"{'--':>14}")
        print(f"{name:<16}" + "".join(vals))
    print("-" * 104)

    print(f"\nWrote:\n  {json_path}\n  {csv_path}")


if __name__ == "__main__":
    main()
