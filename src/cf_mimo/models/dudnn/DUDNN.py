# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Optional, Dict, Any, List, Tuple
import math
import torch
import torch.nn as nn

from .DU_MLPHeads import (
    UHead_MLP,
    WHead_MLP,
    VHead_PixelMLP,
    _mask_by_S_B,
    _per_ap_leq_norm_B,
)
from cf_mimo.physics import (
    init_v_mrt_B as _init_v_mrt_B_impl,
    _hk_vk_smatrix_B,
    _sinr_from_smatrix_B,
)


def _ap_power_B(V: torch.Tensor) -> torch.Tensor:
    """V:[B,M,N,K](complex) -> per-AP power [B,M]"""
    return V.abs().pow(2).sum(dim=(2, 3))


@torch.no_grad()
def init_v_mrt_B(H: torch.Tensor, P_max: float, S: Optional[torch.Tensor] = None) -> torch.Tensor:
    # Same math as attachment.init_v_mrt_B, kept under no_grad to preserve
    # the original DUDNN gradient behavior through the V initialization.
    return _init_v_mrt_B_impl(H, P_max, S)


class DUDNN(nn.Module):
    """
    Fixed-topology DUDNN baseline:
      Input:
        H: [B,M,N,K] complex
        S: [B,M,K]   fixed topology (0/1 or soft)
      Output:
        V: [B,M,N,K] complex

    Differences from AT_DUDNN:
      - remove S_NN entirely
      - always use external S
      - keep U/W/V MLP heads and physical priors
      - same I/O contract as the graph unfolding models
    """

    def __init__(
        self,
        cf_network: Any,
        n_layers: int = 4,
        hidden_u: int = 128,
        hidden_w: int = 128,
        hidden_v: int = 128,
        noise_power: float = 1.0,
        init_residual_alpha: float = 0.5,
        input_scale: bool = True,
    ):
        super().__init__()
        self.M = int(cf_network.M)
        self.N = int(cf_network.N)
        self.K = int(cf_network.K)
        self.P_max = float(getattr(cf_network, "P_max", 1.0))
        self.AP_limit = int(getattr(cf_network, "AP_limit", max(1, self.M // 3)))
        self.n_layers = int(n_layers)
        self.noise_power = float(noise_power)
        self.input_scale = bool(input_scale)

        # U/W/V heads
        self.u_net = UHead_MLP(K=self.K, hidden=int(hidden_u))
        self.w_net = WHead_MLP(K=self.K, hidden=int(hidden_w))
        self.v_net = VHead_PixelMLP(
            M=self.M,
            N=self.N,
            K=self.K,
            hidden=int(hidden_v),
            use_residual=True,
        )

        if hasattr(self.v_net, "logit_alpha"):
            with torch.no_grad():
                a = float(init_residual_alpha)
                a = min(max(a, 1e-3), 1.0 - 1e-3)
                self.v_net.logit_alpha.copy_(torch.tensor(math.log(a / (1.0 - a))))

    def forward(
        self,
        H: torch.Tensor,
        S: torch.Tensor,
        V0: Optional[torch.Tensor] = None,
        return_aux: bool = True,
        user_weights=None,   # kept only for API compatibility
        cand_mask=None,      # kept only for API compatibility
    ):
        """
        Args:
            H: [B,M,N,K] complex
            S: [B,M,K] fixed topology
            V0: optional initialization
            return_aux: whether to return aux dict
        Returns:
            if return_aux:
                V, aux
            else:
                V
        """
        assert H.dim() == 4 and H.is_complex(), "H must be [B,M,N,K] complex"
        assert S.dim() == 3, "S must be [B,M,K]"

        S_hard = S.to(H.real.dtype).clamp(0, 1)
        S_soft = S_hard
        S_use = S_hard

        # optional H scaling, aligned with your other models
        if self.input_scale:
            h_power = (H.abs() ** 2).mean(dim=(1, 2, 3), keepdim=True).sqrt()
            H_in = H / h_power.clamp_min(1e-9)
        else:
            H_in = H

        if V0 is None:
            V = init_v_mrt_B(H_in, self.P_max, S_use)
        else:
            V = _mask_by_S_B(V0.to(H.dtype), S_use)
            V = _per_ap_leq_norm_B(V, self.P_max)

        layers_aux: List[Dict[str, Any]] = []

        for layer in range(self.n_layers):
            u, s_mat, Ik = self.u_net(H=H_in, V=V, S_soft=S_use, noise_power=self.noise_power)
            w = self.w_net(s_mat=s_mat, Ik=Ik, u=u, noise_power=self.noise_power)
            V = self.v_net(
                H=H_in,
                u=u,
                w=w,
                S_soft=S_use,
                P_max=self.P_max,
                S_hard=None,
                V_prev=V,
            )

            if return_aux:
                with torch.no_grad():
                    pwr_m = _ap_power_B(V)
                    sm = _hk_vk_smatrix_B(H, V)  # evaluate on original H
                    sinr = _sinr_from_smatrix_B(sm, self.noise_power)
                    sum_rate_B = torch.log2(1.0 + sinr).sum(dim=1)
                    layers_aux.append({
                        "layer": layer,
                        "sinr_BK": sinr.detach().cpu(),
                        "sum_rate_B": sum_rate_B.detach().cpu(),
                        "ap_power_BM": pwr_m.detach().cpu(),
                    })

        if return_aux:
            aux = {
                "S": {
                    "S_soft": S_soft,
                    "S_hard": S_hard,
                    "mode": "external_fixed_topology",
                },
                "layers": layers_aux,
                "config": {
                    "n_layers": self.n_layers,
                    "noise_power": self.noise_power,
                    "P_max": self.P_max,
                    "input_scale": self.input_scale,
                },
            }
            return V, aux
        else:
            return V