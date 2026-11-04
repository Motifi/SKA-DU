"""Differentiable weighted-sum-rate objective and rate diagnostics.

Moved verbatim from ``Communication_System/attachment.py``.
"""

from __future__ import annotations

import torch


def cal_weighted_sum_rate(cf_network, H, V, S, alpha=None, noise_power=1.0, eps=1e-12):
    """
    计算加权和速率 (Weighted Sum Rate)。
    - 内部自动处理 alpha 的维度扩展。
    - 返回值 rates 已经是加权后的速率 (R_k * w_k)。
    - cf_network 保留在签名中仅为向后兼容（函数体不使用）。
    """
    if V is None: return torch.zeros(H.shape[0], H.shape[3], device=H.device)

    B, M, N, K = H.shape
    device = H.device

    # 智能处理 alpha 的维度
    if alpha is None:
        alpha_bk = torch.ones(B, K, device=device, dtype=H.real.dtype)
    else:
        alpha_t = alpha.to(device)
        if alpha_t.dim() == 1:
            # 情况 1: 输入是 [K]，所有 Batch 共享权重 (WMMSE Worker 用)
            if alpha_t.shape[0] != K:
                raise ValueError(f"Alpha dimension mismatch. Expected {K}, got {alpha_t.shape[0]}")
            alpha_bk = alpha_t.view(1, K).expand(B, K)
        elif alpha_t.dim() == 2:
            # 情况 2: 输入是 [B, K]，每个 Batch 权重不同
            if alpha_t.shape != (B, K):
                raise ValueError(f"Alpha batch shape mismatch. Expected ({B}, {K}), got {alpha_t.shape}")
            alpha_bk = alpha_t
        else:
            raise ValueError(f"Invalid alpha dimension: {alpha_t.dim()}. Expected 1 or 2.")

    S_expanded = S.unsqueeze(2).to(V.dtype)
    V_eff = (V * S_expanded).type_as(H)

    D = M * N
    H_flat = H.reshape(B, D, K)
    V_flat = V_eff.reshape(B, D, K)

    G = torch.bmm(H_flat.conj().permute(0, 2, 1), V_flat)

    signal_pow = G.diagonal(dim1=-2, dim2=-1).abs().pow(2)
    all_pow = G.abs().pow(2)
    inter_pow = all_pow.sum(dim=-1) - signal_pow

    total_inter = inter_pow + torch.as_tensor(noise_power, device=device, dtype=H.real.dtype)
    sinr = signal_pow / total_inter.clamp_min(eps)

    # 在这里乘权重
    rates = torch.log2(1.0 + sinr) * alpha_bk

    return rates


def safe_nan_to_num(x, nan=0.0):
    if torch.is_complex(x):
        return torch.complex(
            torch.nan_to_num(x.real, nan=nan),
            torch.nan_to_num(x.imag, nan=nan)
        )
    return torch.nan_to_num(x, nan=nan)


def _hk_vk_smatrix_B(H: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """H: [B,M,N,K], V: [B,M,N,K] -> s_mat: [B,K,K]"""
    B, M, N, K = H.shape
    Hf = H.reshape(B, M * N, K)
    Vf = V.reshape(B, M * N, K)
    return torch.bmm(Hf.conj().permute(0, 2, 1), Vf)


def _sinr_from_smatrix_B(s_mat: torch.Tensor, noise_power: float) -> torch.Tensor:
    """s_mat: [B,K,K] -> sinr: [B,K]"""
    sig_pow = s_mat.diagonal(dim1=-2, dim2=-1).abs().pow(2)
    all_pow = s_mat.abs().pow(2).sum(dim=-1)
    inter_pow = all_pow - sig_pow
    return sig_pow / (inter_pow + float(noise_power))
