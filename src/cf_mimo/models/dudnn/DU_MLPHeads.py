# Moved from Communication_System/DUDNN/DU_MLPHeads.py (2026-10 refactor).
# Baseline (No real GNN): pixel-wise MLP heads with physical priors

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------- helpers ----------
# Shared mask/norm ops come from attachment.py (single source of truth);
# re-exported via this module's namespace for backward compatibility.
from cf_mimo.physics import _mask_by_S_B, _per_ap_leq_norm_B


def _flatten_hw_B(H: torch.Tensor) -> torch.Tensor:
    """H:[B,M,N,K](cpx) -> Hflat:[B,K,D] with D=M*N, row k is h_k^H"""
    B, M, N, K = H.shape
    D = M * N
    Hflat = H.reshape(B, D, K).permute(0, 2, 1).conj()  # [B,K,D] = h_k^H
    return Hflat

def _s_mat_B(H, V, S_soft=None):
    B, M, N, K = H.shape
    D = M * N
    Hflat = _flatten_hw_B(H)
    Vflat = V.reshape(B, D, K)
    s = torch.bmm(Hflat, Vflat)
    Ik = (s.abs() ** 2).sum(dim=-1).real  # (no noise)
    return s, Ik

__all__ = ["UHead_MLP", "WHead_MLP", "VHead_PixelMLP",
           "_s_mat_B", "_mask_by_S_B", "_per_ap_leq_norm_B"]

# =========================================
# UHead_MLP — 用闭式 MMSE u，再做一个小 MLP 的缩放
# =========================================
class UHead_MLP(nn.Module):
    def __init__(self, K: int, hidden: int = 64):
        super().__init__()
        self.K = K
        self.head = nn.Sequential(
            nn.Linear(3, hidden), nn.GELU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, H: torch.Tensor, V: torch.Tensor,
                S_soft: Optional[torch.Tensor] = None,
                noise_power: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = H.size(0)
        s, Ik_wo_noise = _s_mat_B(H, V, S_soft)  # [B,K,K], [B,K] (no noise)
        den = Ik_wo_noise + float(noise_power)
        sig = s.diagonal(dim1=-2, dim2=-1)  # [B,K] (cpx)
        u_mmse = sig / den  # [B,K]

        f0 = (sig.abs() ** 2).clamp_min(1e-9).log()
        f1 = den.clamp_min(1e-9).log()
        f2 = ((sig.abs() ** 2) / den.clamp_min(1e-9) + 1e-9).log()
        feat = torch.stack([f0, f1, f2], dim=-1)  # [B,K,3]

        c = 2.0 * torch.sigmoid(self.head(feat).squeeze(-1))  # [B,K] (0,2)
        u = c * u_mmse  # [B,K] (cpx)
        return u, s, Ik_wo_noise

# =========================================
# WHead_MLP — 特征来自 (H, V_prev, u)，输出正权重 w
# =========================================
class WHead_MLP(nn.Module):
    def __init__(self, K: int, hidden: int = 64, eps: float = 1e-6):
        super().__init__()
        self.K = K
        self.eps = eps
        self.mlp = nn.Sequential(
            nn.Linear(3, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, s_mat: torch.Tensor, Ik: torch.Tensor, u: torch.Tensor,
                noise_power: float = 1.0) -> torch.Tensor:
        sig = torch.diagonal(s_mat, offset=0, dim1=-2, dim2=-1)  # [B,K] complex
        sig2 = (sig.abs() ** 2)  # [B,K] real

        den_e = Ik + float(noise_power)  # [B,K]
        e = (1.0 - 2.0 * (u.conj() * sig).real + (u.abs() ** 2) * den_e).clamp_min(self.eps)  # [B,K]

        interf = (Ik - sig2).clamp_min(0.0)  # [B,K]
        sinr_phys = sig2 / (interf + float(noise_power))  # [B,K]

        feat = torch.stack([
            e.clamp_min(1e-9).log(),
            sinr_phys.clamp_min(1e-9).log(),
            (u.abs() ** 2).clamp_min(1e-9).log()
        ], dim=-1)  # [B,K,3]

        w = F.softplus(self.mlp(feat).squeeze(-1)) + 1e-3  # [B,K]
        return w

# =========================================
# VHead_PixelMLP — 像素级（m,n,k）MLP + MRT 相位先验 + 逐 AP 投影 + 残差门控
# =========================================
class VHead_PixelMLP(nn.Module):
    """
    基于物理先验的 V 头：
    - 先验相位取 MRT：phi0 = -angle(H)
    - 预测“幅度 amp ≥ 0”和“相位增量 dphi ∈ [-Δ, +Δ]”，得到 phi = phi0 + dphi
    - 构造 V = amp * exp(j * phi)
    - 再按 S 掩膜 + per-AP 等式归一
    - 残差融合后 **再次按 S 掩膜并归一**（防止能量泄漏）
    特征在 (m,n,k) 级别：Re(H), Im(H), Re(u_k), Im(u_k), log(w_k), S_soft(m,k)
    """

    def __init__(self, M: int, N: int, K: int, hidden: int = 128,
                 use_residual: bool = True):
        super().__init__()
        self.M, self.N, self.K = M, N, K
        self.use_residual = use_residual

        d_in_px = 6  # [Re(H), Im(H), Re(u), Im(u), log w, S_soft]
        # (m,n,k) 逐元素特征 MLP（最后一维是特征维）
        self.edge_mlp = nn.Sequential(
            nn.Linear(d_in_px, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU()
        )
        # 幅度 / 相位增量头
        self.amp_head = nn.Linear(hidden, 1)
        self.phi_head = nn.Linear(hidden, 1)

        # 相位窗口 Δ（可学习，非负）
        self.delta_max = nn.Parameter(torch.tensor(0.25 * math.pi))

        # 残差门控（在 (m,k) 级别上）
        self.tail_ln = nn.LayerNorm(hidden)
        self.tail_gate = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1), nn.Sigmoid()
        )
        self.logit_alpha = nn.Parameter(torch.tensor(0.0))  # 全局尺度

    def forward(self, H: torch.Tensor,
                u: torch.Tensor, w: torch.Tensor,
                S_soft: Optional[torch.Tensor],
                P_max: float,
                S_hard: Optional[torch.Tensor] = None,
                V_prev: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        H:      [B,M,N,K] (complex)
        u:      [B,K]     (complex)
        w:      [B,K]     (real+)
        S_soft: [B,M,K]   (real in [0,1]) or None
        S_hard: [B,M,K]   one-hot (optional)
        return: V: [B,M,N,K] (complex)
        """
        B = H.size(0)
        dtype_c = H.dtype
        dtype_r = H.real.dtype
        device = H.device

        # MRT 先验相位
        phi0 = -torch.angle(H).to(dtype_r)                  # [B,M,N,K] real

        # ---------- 逐元素 (m,n,k) 特征 ----------
        ur = u.real.view(B, 1, 1, self.K).expand(B, self.M, self.N, self.K).to(dtype_r)
        ui = u.imag.view(B, 1, 1, self.K).expand(B, self.M, self.N, self.K).to(dtype_r)

        w_r = w.real if torch.is_complex(w) else w
        logw = w_r.clamp_min(1e-9).log().view(B, 1, 1, self.K).expand(B, self.M, self.N, self.K).to(dtype_r)

        sft_mk = (S_soft if S_soft is not None else torch.ones(B, self.M, self.K, device=device, dtype=dtype_r))
        sft = sft_mk.unsqueeze(2).expand(B, self.M, self.N, self.K)  # [B,M,N,K]

        feat_px = torch.stack([
            H.real.to(dtype_r), H.imag.to(dtype_r),
            ur, ui, logw, sft
        ], dim=-1)                                           # [B,M,N,K,6]

        # ---------- MLP -> (幅度, 相位增量) ----------
        x_px = self.edge_mlp(feat_px)                        # [B,M,N,K,H]
        amp  = F.softplus(self.amp_head(x_px)).squeeze(-1)   # [B,M,N,K] ≥ 0
        dphi = torch.tanh(self.phi_head(x_px)).squeeze(-1) * torch.relu(self.delta_max)  # [-Δ,+Δ]
        phi  = phi0 + dphi                                   # [B,M,N,K] real

        V = amp.to(dtype_c) * torch.exp(1j * phi.to(dtype_c))  # [B,M,N,K] complex

        # ---------- 掩膜 + 等式归一 ----------
        V = _mask_by_S_B(V, S_soft)
        if S_hard is not None:
            V = _mask_by_S_B(V, S_hard)
        V = _per_ap_leq_norm_B(V, P_max)

        # ---------- 残差门控（按 (m,k) 维度） ----------
        # 用逐元素特征在 N 上做平均得到 (m,k) 特征，再做门控
        x_mk = x_px.mean(dim=2)                              # [B,M,K,H]
        x_mk = self.tail_ln(x_mk)
        gate_mk = self.tail_gate(x_mk).squeeze(-1)           # [B,M,K] ∈ (0,1)

        # ---------- 残差融合（并再次对齐拓扑 + 归一） ----------
        if self.use_residual and (V_prev is not None):
            alpha_eff = (torch.sigmoid(self.logit_alpha) * gate_mk).unsqueeze(2)  # [B,M,1,K]→广播到 N
            V = (1.0 - alpha_eff) * V_prev + alpha_eff * V
            # 残差后务必重掩膜，避免“上层拓扑残留”的泄漏
            V = _mask_by_S_B(V, S_soft)
            if S_hard is not None:
                V = _mask_by_S_B(V, S_hard)
            V = _per_ap_leq_norm_B(V, P_max)

        return V
