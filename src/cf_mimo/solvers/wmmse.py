"""Classical WMMSE-family solvers under a fixed association S.

Moved verbatim from ``Communication_System/WMMSE.py``: the per-AP ZF/RZF
initializer, the full JT-WMMSE AP-wise BCD solver (+ trace variant) and the
G-R-WMMSE solver, together with their shared numeric helpers.

Association (``select_topk_association``) lives in
:mod:`cf_mimo.solvers.association`.
"""

from __future__ import annotations

import torch


# =========================================================
# Shared internals for the float64 solvers
# =========================================================
def _mask_and_normalize_init(V_now: torch.Tensor, S_bool: torch.Tensor, P_max: float) -> torch.Tensor:
    """Only used for initialization sanity; not part of the iterative update."""
    M, N, K = V_now.shape
    cdtype = V_now.dtype
    rdtype = V_now.real.dtype
    device = V_now.device

    V_out = torch.zeros((M, N, K), dtype=cdtype, device=device)
    for i in range(M):
        active = torch.where(S_bool[i])[0]
        if active.numel() == 0:
            continue
        Vi = V_now[i].clone()
        Vi[:, ~S_bool[i]] = 0
        p = (Vi.abs().pow(2)).sum().real
        if p > float(P_max):
            Vi = Vi * torch.sqrt(
                torch.tensor(float(P_max), dtype=rdtype, device=device) / (p + 1e-12)
            ).to(cdtype)
        V_out[i] = Vi
    return V_out


def _numeric_safeguard_inplace(V: torch.Tensor, S_bool: torch.Tensor, P_max: float) -> None:
    """Tiny numeric safeguard applied after each outer iteration (in-place)."""
    cdtype = V.dtype
    rdtype = V.real.dtype
    device = V.device

    for i in range(V.shape[0]):
        V[i][:, ~S_bool[i]] = 0
        p = (V[i].abs().pow(2)).sum().real
        if p > float(P_max) + 1e-8:
            V[i] *= torch.sqrt(
                torch.tensor(float(P_max), dtype=rdtype, device=device) / (p + 1e-12)
            ).to(cdtype)


def _waterfill_lambda(evals: torch.Tensor, absC2: torch.Tensor, N: int, P_max: float) -> float:
    """
    Bisection on the dual variable lambda of the per-AP power constraint:
        find lam >= 0 s.t. sum(|C|^2 / (evals + lam)^2) <= P_max
    (evals: [N] eigenvalues of the AP subproblem, absC2: [N,Ka] |U^H B|^2)
    """
    def power_of_lambda(lam: float) -> float:
        denom = (evals + lam).clamp_min(1e-12)
        return float((absC2 / denom.view(N, 1).pow(2)).sum().item())

    p0 = power_of_lambda(0.0)
    if p0 <= float(P_max):
        return 0.0

    lam_l, lam_r = 0.0, 1.0
    while power_of_lambda(lam_r) > float(P_max) and lam_r < 1e8:
        lam_r *= 2.0
    for _bis in range(40):
        lam_mid = 0.5 * (lam_l + lam_r)
        if power_of_lambda(lam_mid) > float(P_max):
            lam_l = lam_mid
        else:
            lam_r = lam_mid
    return lam_r


# =========================================================
# Initializers
# =========================================================
def init_v_zf_rzf_per_ap(H, S, P_max, noise, mode="rzf", rzf_factor=1.0, min_beta_scale=1e-8):
    """
    Per-AP ZF/RZF cold-start init for masked cell-free beamforming.

    Args:
        H: [M,N,K] complex128
        S: [M,K] float(0/1)
        P_max: float (per-AP power constraint)
        noise: float
        mode: "zf" or "rzf" (zf will fallback to rzf if K_m > N or ill-conditioned)
        rzf_factor: multiplier for beta (regularization strength)
        min_beta_scale: small floor proportional to channel energy for numerical stability

    Returns:
        V: [M,N,K] complex128, masked and per-AP normalized
    """
    M, N, K = H.shape
    dtype = H.dtype
    device = H.device

    V = torch.zeros((M, N, K), dtype=dtype, device=device)

    for m in range(M):
        k_idx = torch.nonzero(S[m] > 0.5, as_tuple=False).squeeze(-1)
        Km = int(k_idx.numel())
        if Km == 0:
            continue

        Hm = H[m, :, k_idx]  # [N, Km]

        # Gram: [Km, Km]
        G = Hm.conj().T @ Hm  # [Km, Km]

        # Regularization beta
        # Typical RZF: beta ~ (Km * noise / P_max)
        beta = 0.0
        if mode.lower() == "rzf":
            beta = float(rzf_factor) * float(Km) * float(noise) / (float(P_max) + 1e-12)

        # numerical floor: proportional to average channel energy
        # (prevents near-singular inverse when noise is extremely small)
        avg_e = (G.diagonal().real.mean().item() + 1e-12)
        beta_floor = float(min_beta_scale) * avg_e
        beta = max(beta, beta_floor)

        # If user asked ZF but Km > N, must use RZF
        if mode.lower() == "zf" and Km > N:
            beta = max(beta, beta_floor)  # force some reg

        A = G + beta * torch.eye(Km, dtype=dtype, device=device)

        # Solve: V_m = Hm @ inv(A)
        # (more stable than explicit inverse)
        Vm = Hm @ torch.linalg.solve(A, torch.eye(Km, dtype=dtype, device=device))  # [N, Km]

        V[m, :, k_idx] = Vm

    # Re-apply mask (strict)
    mask = S.view(M, 1, K).expand(M, N, K).to(dtype)
    V = V * mask

    # Per-AP power normalization to P_max
    ap_power = (V.abs() ** 2).sum(dim=(1, 2))  # [M]
    scale = torch.sqrt(P_max / (ap_power.clamp_min(1e-12)))  # [M]
    # If an AP has zero power (no served UEs), keep scale=1
    scale = torch.where(ap_power > 0, scale, torch.ones_like(scale))
    V = V * scale.view(M, 1, 1)

    return V


# =========================================================
# JT-WMMSE solver
# =========================================================
def wmmse_solver_fixedS_jt(
    H, S, P_max, noise,
    max_iter=100,
    user_weights=None,
    V_init=None,
    delta=1e-6,
    return_trace=False,
    sweep_mode="sequential",
    damping=1.0,
):
    """
    Fixed-association JT-WMMSE for user-centric cell-free / static-clustering JT downlink.

    Model:
      - M APs (transmitters), each with N antennas
      - K single-antenna UEs
      - fixed AP-UE association S[m,k] in {0,1}
      - per-AP power constraint: sum_k ||v_{m,k}||^2 <= P_max
      - AP-wise sequential BCD update

    This is the correct JT-style AP-block WMMSE update:
      - U update: scalar MMSE receiver
      - W update: scalar WMMSE weight
      - V update: for each AP i, solve the exact convex AP subproblem
                  with the residual contribution from all other APs included.

    sweep_mode / damping (defaults reproduce the original sequential solver):
      "sequential"  Gauss-Seidel: each AP solve uses the already-updated V of the
                    APs solved before it (original behaviour).
      "parallel"    Jacobi: every AP is solved against the same V of the previous
                    outer iteration; the sweep costs the same but uses staler
                    information, so it converges more slowly.
      damping       V <- V_old + damping * (V_sweep - V_old). damping < 1 slows
                    convergence at an unchanged per-iteration cost. The result
                    stays feasible because the per-AP power ball is convex.

    Returns:
      - V                           if return_trace=False
      - (V, trace)                  if return_trace=True
        where trace[t] is WSR after outer iteration t, including t=0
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

    def _compute_wsr(V_now: torch.Tensor) -> float:
        H_flat = H.reshape(M * N, K)          # [MN, K]
        V_flat = V_now.reshape(M * N, K)      # [MN, K]
        HV = H_flat.conj().T @ V_flat         # [K, K]
        sig = HV.diagonal().abs().pow(2)
        inter = HV.abs().pow(2).sum(dim=1) - sig
        sinr = sig / (inter + float(noise))
        rate = torch.log2(1.0 + sinr)
        return float((mu * rate).sum().item())

    # ---------------------------------------------------------
    # initialization
    # ---------------------------------------------------------
    if V_init is not None:
        V = _mask_and_normalize_init(V_init.to(device=device, dtype=cdtype), S_bool, P_max)
    else:
        V = init_v_zf_rzf_per_ap(
            H, S.to(torch.float32), P_max, noise,
            mode="rzf", rzf_factor=1.0, min_beta_scale=1e-8
        ).to(cdtype)
        V = _mask_and_normalize_init(V, S_bool, P_max)

    trace = [_compute_wsr(V)]

    # ---------------------------------------------------------
    # outer WMMSE iterations
    # ---------------------------------------------------------
    H_flat = H.reshape(M * N, K)  # [MN, K]

    for _ in range(int(max_iter)):
        V_old = V.clone()
        V_work = V_old.clone()          # this sweep is accumulated here

        # ===== 1) U-update and W-update =====
        V_flat = V.reshape(M * N, K)
        G = H_flat.conj().T @ V_flat          # [K,K], G[k,l] = sum_i h_{i,k}^H v_{i,l}

        pow_mat = G.abs().pow(2)
        total_rx = pow_mat.sum(dim=1) + float(noise)    # [K]
        diag_G = G.diagonal()

        # scalar MMSE receiver
        u = diag_G / total_rx.to(cdtype)                 # [K]

        # scalar WMMSE weights
        e = 1.0 - 2.0 * (u.conj() * diag_G).real + (u.abs().pow(2) * total_rx)
        e = e.clamp_min(1e-12)
        w = 1.0 / e                                      # [K]

        # combine user priority into coefficients
        a = (mu * w * (u.abs().pow(2))).to(rdtype)       # [K]
        c = (mu * w).to(cdtype) * u                      # [K]

        # ===== 2) AP-wise exact V-update =====
        # For AP i, solve:
        #   min_{V_i(active)}  sum_l v_{i,l}^H Q_i v_{i,l}
        #                    + 2 Re sum_l b_{i,l}^H v_{i,l}
        #   s.t. sum_l ||v_{i,l}||^2 <= P_max
        #
        # where
        #   Q_i = sum_k a_k h_{i,k} h_{i,k}^H
        #   b_{i,l} = sum_k a_k G_{-i}[k,l] h_{i,k} - c_l h_{i,l}
        #
        # and G_{-i} = G - H_i^H V_i_old
        #
        # This is the correct JT residual-aware AP subproblem.
        for i in range(M):
            active_idx = torch.where(S_bool[i])[0]
            Ka = int(active_idx.numel())

            if Ka == 0:
                V[i] = torch.zeros((N, K), dtype=cdtype, device=device)
                continue

            H_i = H[i]               # [N,K]
            V_i_old = V_work[i]      # [N,K]  (sequential: already updated this sweep)

            # contribution of AP i currently present in global G
            HhV_i_old = H_i.conj().T @ V_i_old           # [K,K]
            G_excl = G - HhV_i_old                       # [K,K]

            # quadratic matrix Q_i = H_i diag(a) H_i^H
            H_iA = H_i * a.to(cdtype).view(1, K)         # [N,K]
            Q_i = H_iA @ H_i.conj().T                    # [N,N], Hermitian PSD

            # only optimize active columns
            # residual-aware linear term on active users
            term2 = H_iA @ G_excl[:, active_idx]         # [N,Ka]
            term1 = -(H_i[:, active_idx] * c[active_idx].view(1, Ka))  # [N,Ka]
            B_i = term1 + term2                          # [N,Ka]

            # Solve V_i(active) = -(Q_i + lambda I)^(-1) B_i
            # with lambda chosen to meet per-AP power
            evals, Ue = torch.linalg.eigh(Q_i)           # [N], [N,N]
            Cmat = Ue.conj().T @ B_i                     # [N,Ka]
            absC2 = Cmat.abs().pow(2)

            lam_opt = _waterfill_lambda(evals, absC2, N, P_max)

            denom = (evals + lam_opt).clamp_min(1e-12).to(cdtype)
            V_i_active = -Ue @ (Cmat / denom.view(N, 1))     # [N,Ka]

            V_i_new = torch.zeros((N, K), dtype=cdtype, device=device)
            V_i_new[:, active_idx] = V_i_active

            # write back
            V_work[i] = V_i_new

            # Gauss-Seidel: fold this AP's new value into G immediately.
            # Jacobi ("parallel"): G stays frozen at the value built from V_old,
            # so every AP solves against the same previous iterate.
            if sweep_mode == "sequential":
                G = G_excl + (H_i.conj().T @ V_i_new)

        # outer relaxation: damping < 1 keeps the iterate closer to V_old
        if damping < 1.0:
            V = V_old + float(damping) * (V_work - V_old)
        else:
            V = V_work

        # tiny numeric safeguard only (should be almost unnecessary)
        _numeric_safeguard_inplace(V, S_bool, P_max)

        trace.append(_compute_wsr(V))

        rel_change = float(torch.norm(V - V_old).item()) / max(float(torch.norm(V_old).item()), 1e-12)
        if rel_change < float(delta):
            break

    if return_trace:
        return V, trace
    return V


def wmmse_solver_fixedS_jt_trace(
    H, S, P_max, noise,
    max_iter=100,
    user_weights=None,
    V_init=None,
    delta=1e-6,
):
    V, trace = wmmse_solver_fixedS_jt(
        H=H,
        S=S,
        P_max=P_max,
        noise=noise,
        max_iter=max_iter,
        user_weights=user_weights,
        V_init=V_init,
        delta=delta,
        return_trace=True,
    )
    best_wsr = max(trace) if len(trace) > 0 else float("-inf")

    if len(trace) < max_iter + 1:
        last = trace[-1]
        trace = trace + [last] * (max_iter + 1 - len(trace))

    return V, best_wsr, trace


# =========================================================
# G-R-WMMSE solver
# =========================================================
def grwmmse_solver_fixedS(
    H, S, P_max, noise,
    max_iter=30,
    user_weights=None,
    V_init=None,
    delta=1e-6,
    rho_tilde=None,
    mode="sequential",         # "sequential" or "parallel"
    beta=0.7,                  # only used for parallel mode
    beta_decay=0.1,            # beta <- beta * (1 - beta_decay * beta), cf. [Yoo et al., WCL 2024]
    return_trace=False,
):
    """
    Fixed-association G-R-WMMSE style solver.

    Adapted from:
      "Generalized Reduced-WMMSE Approach for Cell-Free Massive MIMO
       With Per-AP Power Constraints", IEEE WCL 2024.

    Target setting here:
      - M APs, each with N antennas
      - K single-antenna UEs
      - fixed AP-UE association S[m,k] in {0,1}
      - per-AP power constraint
      - single-stream per UE

    Compared with full JT-WMMSE:
      - still AP-wise block update
      - lighter reduced structure
      - better suited as a practical strong baseline

    Args
    ----
    H : [M,N,K] complex
    S : [M,K] float/bool
    P_max : float
    noise : float
    max_iter : int
    user_weights : [K] real or None
    V_init : [M,N,K] complex or None
    delta : float
    rho_tilde : [K,M] real or None
        CSI error variance. If None, set to zero (non-robust version).
    mode : str
        "sequential" or "parallel"
    beta : float
        Parallel update step size.
    beta_decay : float
        Parallel step-size decay.
    return_trace : bool

    Returns
    -------
    V : [M,N,K] complex128
    trace : list[float] if return_trace=True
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

    if rho_tilde is None:
        rho_tilde_t = torch.zeros((K, M), dtype=rdtype, device=device)
    else:
        rho_tilde_t = rho_tilde.to(device=device, dtype=rdtype)
        assert rho_tilde_t.shape == (K, M), f"rho_tilde must be [K,M], got {rho_tilde_t.shape}"

    def _compute_wsr(V_now: torch.Tensor) -> float:
        H_flat = H.reshape(M * N, K)
        V_flat = V_now.reshape(M * N, K)
        HV = H_flat.conj().T @ V_flat
        sig = HV.diagonal().abs().pow(2)
        inter = HV.abs().pow(2).sum(dim=1) - sig

        # robust error term
        ap_power = (V_now.abs().pow(2)).sum(dim=(1, 2)).to(rdtype)   # [M]
        err = rho_tilde_t @ ap_power                                  # [K]

        sinr = sig / (inter + err + float(noise))
        rate = torch.log2(1.0 + sinr)
        return float((mu * rate).sum().item())

    # ---------- init ----------
    if V_init is not None:
        V = _mask_and_normalize_init(V_init.to(device=device, dtype=cdtype), S_bool, P_max)
    else:
        # fall back to the local RZF initializer
        V = init_v_zf_rzf_per_ap(
            H, S.to(torch.float32), P_max, noise,
            mode="rzf", rzf_factor=1.0, min_beta_scale=1e-8
        ).to(cdtype)
        V = _mask_and_normalize_init(V, S_bool, P_max)

    trace = [_compute_wsr(V)]

    for _ in range(int(max_iter)):
        V_old = V.clone()

        # ===== update u, w (paper Eq. 11 style) =====
        H_flat = H.reshape(M * N, K)
        V_flat = V.reshape(M * N, K)
        HV = H_flat.conj().T @ V_flat  # [K,K]

        sig = HV.diagonal()
        total_pow = HV.abs().pow(2).sum(dim=1).to(rdtype)

        ap_power = (V.abs().pow(2)).sum(dim=(1, 2)).to(rdtype)   # [M]
        err = rho_tilde_t @ ap_power                             # [K]

        denom_u = total_pow + err + float(noise)
        u = sig / denom_u.to(cdtype)
        w = 1.0 / (1.0 - (u.conj() * sig).real).clamp_min(1e-12)

        A_diag = (mu * w * (u.abs().pow(2))).to(rdtype)          # [K]
        C_diag = (mu * w).to(cdtype) * u                         # [K]

        if mode == "sequential":
            # -------------------------------------------------
            # Sequential G-R-WMMSE style AP-wise updates
            # -------------------------------------------------
            for i in range(M):
                active_idx = torch.where(S_bool[i])[0]
                if active_idx.numel() == 0:
                    V[i] = torch.zeros((N, K), dtype=cdtype, device=device)
                    continue

                H_i = H[i]                # [N,K]
                V_i_old = V[i]            # [N,K]

                # G_{-i}
                HhV_i_old = H_i.conj().T @ V_i_old
                G_excl = HV - HhV_i_old   # [K,K]

                # Q_i = H_i A H_i^H + robust term
                H_iA = H_i * A_diag.to(cdtype).view(1, K)      # [N,K]
                Q_i = H_iA @ H_i.conj().T                      # [N,N]

                ci_scalar = torch.sum(A_diag * rho_tilde_t[:, i]).to(rdtype)
                if float(ci_scalar.item()) > 0.0:
                    Q_i = Q_i + ci_scalar.to(cdtype) * torch.eye(N, dtype=cdtype, device=device)

                # reduced b_i only for active users
                term2 = H_iA @ G_excl[:, active_idx]                              # [N,Ka]
                term1 = -(H_i[:, active_idx] * C_diag[active_idx].view(1, -1))    # [N,Ka]
                B_i = term1 + term2                                               # [N,Ka]

                # solve V_i(active) = -(Q_i + lambda I)^(-1) B_i
                evals, Ue = torch.linalg.eigh(Q_i)
                Cmat = Ue.conj().T @ B_i
                absC2 = Cmat.abs().pow(2)

                lam_opt = _waterfill_lambda(evals, absC2, N, P_max)

                denom = (evals + lam_opt).clamp_min(1e-12).to(cdtype)
                V_i_active = -Ue @ (Cmat / denom.view(N, 1))

                V_i_new = torch.zeros((N, K), dtype=cdtype, device=device)
                V_i_new[:, active_idx] = V_i_active
                V[i] = V_i_new

                # update HV in Gauss-Seidel fashion
                HV = G_excl + (H_i.conj().T @ V_i_new)

        elif mode == "parallel":
            # -------------------------------------------------
            # Parallel G-R-WMMSE style AP-wise updates
            # Inspired by paper Eq. (21)-(23)
            # -------------------------------------------------
            V_new_all = []

            # d = sum_m vec(A H_m^H V_m)
            d = torch.zeros((K * K,), dtype=cdtype, device=device)
            for m in range(M):
                H_m = H[m]     # [N,K]
                V_m = V[m]     # [N,K]
                AHhVm = torch.diag(A_diag.to(cdtype)) @ (H_m.conj().T @ V_m)   # [K,K]
                d = d + AHhVm.reshape(-1)

            I_K = torch.eye(K, dtype=cdtype, device=device)

            for i in range(M):
                active_idx = torch.where(S_bool[i])[0]
                if active_idx.numel() == 0:
                    V_new_all.append(torch.zeros((N, K), dtype=cdtype, device=device))
                    continue

                H_i = H[i]  # [N,K]
                H_iA = H_i * A_diag.to(cdtype).view(1, K)
                Q_i = H_iA @ H_i.conj().T

                ci_scalar = torch.sum(A_diag * rho_tilde_t[:, i]).to(rdtype)
                if float(ci_scalar.item()) > 0.0:
                    Q_i = Q_i + ci_scalar.to(cdtype) * torch.eye(N, dtype=cdtype, device=device)

                # practical reduced bi using current residual-style construction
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

            # relaxed parallel update
            for i in range(M):
                V[i] = beta * V_new_all[i] + (1.0 - beta) * V_old[i]

            # Parallel G-R-WMMSE step-size schedule of [9] (Yoo et al., WCL 2024):
            #   beta <- beta * (1 - eps * beta), eps = beta_decay.
            beta = beta * (1.0 - beta_decay * beta)
        else:
            raise ValueError(f"Unknown mode={mode}. Use 'sequential' or 'parallel'.")

        # small numeric safeguard
        _numeric_safeguard_inplace(V, S_bool, P_max)

        trace.append(_compute_wsr(V))

        rel_change = float(torch.norm(V - V_old).item()) / max(float(torch.norm(V_old).item()), 1e-12)
        if rel_change < float(delta):
            break

    if return_trace:
        return V, trace
    return V
