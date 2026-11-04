# -*- coding: utf-8 -*-
"""
MLP baseline for beamforming V optimization under fixed topology S.

Tensor inputs and outputs follow the beamforming conventions:
  H: [B, M, N, K] complex
  S: [B, M, K]  (0/1 or soft; used for masking output V)
  V: [B, M, N, K] complex

Core idea:
  - Flatten edge-wise features from (H, S) into a global vector per sample.
  - Use a standard MLP to directly predict beamforming V.
  - No graph structure, no unfolding, no teacher labels.
  - Enforce feasibility by output masking and per-AP power projection.

This is intended as a black-box baseline:
  Top-K association + MLP + WSR training
"""

from __future__ import annotations

from typing import Optional, Dict, Any
import torch
import torch.nn as nn

from cf_mimo.physics.feasibility import (
    _mask_by_S_B,
    _per_ap_leq_norm_B,
    init_v_mrt_B,
)
from cf_mimo.physics.rate import (
    safe_nan_to_num,
    _hk_vk_smatrix_B,
    _sinr_from_smatrix_B,
)


# ------------------------- Main Model -------------------------
class MLPBaseline(nn.Module):
    """
    Black-box MLP baseline that directly predicts beamforming V under fixed topology S.

    Parameters
    ----------
    cf_network:
        Object with attributes M, N, K, P_max, AP_limit (same style as your configs).
    hidden:
        Hidden dimension of the MLP.
    depth:
        Number of hidden layers.
    dropout:
        Dropout ratio for hidden layers.
    input_scale:
        If True, scale H by per-sample RMS.
    use_residual_init:
        If True, predict delta-V on top of MRT initialization.
        If False, predict V directly from scratch.
    noise_power:
        Used only for aux diagnostics (sum-rate per sample).
    """

    def __init__(
        self,
        cf_network,
        hidden: int = 512,
        depth: int = 3,
        dropout: float = 0.0,
        input_scale: bool = True,
        use_residual_init: bool = True,
        noise_power: float = 1.0,
    ):
        super().__init__()

        self.M = int(cf_network.M)
        self.N = int(cf_network.N)
        self.K = int(cf_network.K)
        self.P_max = float(getattr(cf_network, "P_max", 1.0))
        self.AP_limit = int(getattr(cf_network, "AP_limit", max(1, self.M // 3)))
        self.noise_power = float(noise_power)
        self.input_scale = bool(input_scale)
        self.use_residual_init = bool(use_residual_init)

        # Per-edge features: Re(H), Im(H), S  => 2N + 1
        self.edge_in_dim = 2 * self.N + 1
        self.in_dim = self.M * self.K * self.edge_in_dim
        self.out_dim = self.M * self.K * 2 * self.N

        layers = []
        prev = self.in_dim
        depth = max(1, int(depth))
        hidden = int(hidden)
        dropout = float(dropout)

        for _ in range(depth):
            layers.append(nn.Linear(prev, hidden))
            layers.append(nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = hidden

        layers.append(nn.Linear(prev, self.out_dim))
        self.net = nn.Sequential(*layers)

    def _build_input_features(self, H_in: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        """
        H_in: [B,M,N,K] complex
        S:    [B,M,K]
        Return x: [B, M*K*(2N+1)]
        """
        # [B,M,N,K] -> [B,M,K,N]
        h_mkn = H_in.permute(0, 1, 3, 2)
        h_feat = torch.view_as_real(h_mkn).reshape(H_in.size(0), self.M, self.K, 2 * self.N)
        s_feat = S.unsqueeze(-1).to(H_in.real.dtype)  # [B,M,K,1]
        x = torch.cat([h_feat, s_feat], dim=-1)       # [B,M,K,2N+1]
        return x.reshape(H_in.size(0), -1)

    def _decode_to_complex_V(self, y: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """
        y: [B, M*K*2N]
        Return V_pred: [B,M,N,K] complex
        """
        B = y.size(0)
        y = y.view(B, self.M, self.K, 2 * self.N)
        y = y.view(B, self.M, self.K, self.N, 2)
        v_mk = torch.view_as_complex(y.contiguous())   # [B,M,K,N]
        V = v_mk.permute(0, 1, 3, 2).contiguous()      # [B,M,N,K]
        return V.to(dtype)

    def forward(
        self,
        H: torch.Tensor,
        S: torch.Tensor,
        V0: Optional[torch.Tensor] = None,
        return_aux: bool = True,
        user_weights=None,   # kept only for interface compatibility
        cand_mask=None,      # ignored intentionally
    ):
        """
        Args:
            H: [B,M,N,K] complex
            S: [B,M,K] external topology / matching
            V0: optional initialization; if None and use_residual_init=True, use MRT init
            return_aux: whether to return aux dict
            user_weights: kept for interface compatibility
            cand_mask: ignored in this baseline

        Returns:
            if return_aux:
                V, aux
            else:
                V
        """
        B, M, N, K = H.shape
        assert M == self.M and N == self.N and K == self.K, \
            f"Input shape mismatch: model expects (M,N,K)=({self.M},{self.N},{self.K}), got ({M},{N},{K})"

        S_hard = S.to(H.real.dtype).clamp(0, 1)
        S_soft = S_hard
        S_use = S_hard

        # Optional input scaling for stability / consistency with your other models
        if self.input_scale:
            h_power = (H.abs() ** 2).mean(dim=(1, 2, 3), keepdim=True).sqrt()
            H_in = H / h_power.clamp_min(1e-9)
        else:
            H_in = H

        # MLP input from (H,S)
        x = self._build_input_features(H_in, S_use)
        y = self.net(x)
        V_pred = self._decode_to_complex_V(y, dtype=H.dtype)

        if torch.isnan(V_pred).any():
            V_pred = safe_nan_to_num(V_pred, 0.0)

        # Optional residual on top of MRT init
        if self.use_residual_init:
            if V0 is None:
                V_base = init_v_mrt_B(H, self.P_max, S_use)
            else:
                V_base = _per_ap_leq_norm_B(_mask_by_S_B(V0.to(H.dtype), S_use), self.P_max)
            V = V_base + V_pred
        else:
            V = V_pred

        # Feasibility projection (same philosophy as your other baselines)
        V = _mask_by_S_B(V, S_use)
        V = _per_ap_leq_norm_B(V, self.P_max)

        if torch.isnan(V).any():
            V = safe_nan_to_num(V, 0.0)

        if return_aux:
            with torch.no_grad():
                sm = _hk_vk_smatrix_B(H, V)
                sinr = _sinr_from_smatrix_B(sm, self.noise_power)
                sr = torch.log2(1 + sinr).sum(dim=1)

            aux = {
                "S": {
                    "S_soft": S_soft,
                    "S_hard": S_hard,
                },
                "layers": [],
                "config": {
                    "S_from": "external_matching",
                    "model_type": "blackbox_mlp",
                    "input_scale": self.input_scale,
                    "use_residual_init": self.use_residual_init,
                    "cand_mask_used": False,
                },
                "diagnostics": {
                    "sum_rate_B": sr.cpu(),
                }
            }
            return V, aux
        else:
            return V


# Backward-friendly alias
class MLP(MLPBaseline):
    pass
