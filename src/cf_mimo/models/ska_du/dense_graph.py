# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn

# Shared sparse/dense head set; the serving-only ablation keeps its own.
from .heads import U_GNN, W_DNN, V_GNN
from cf_mimo.physics import (
    build_graph_batched,
    init_v_mrt_B,
    _per_ap_leq_norm_B,
    _mask_by_S_B,
    safe_nan_to_num,
    _hk_vk_smatrix_B,
    _sinr_from_smatrix_B,
)


class DenseGraphUnfolding(nn.Module):
    """
    Dense-graph unfolding ablation.

    Compared with the sparse graph model:
      - keep U_GNN / W_DNN / V_GNN
      - keep MRT init, input scaling, unfolding updates
      - REMOVE dynamic candidate mask
      - REMOVE graph refresh
      - use fully-connected AP-UE graph (all M*K edges in each batch sample)

    This is intended as a fair ablation for:
      Sparse Dynamic Graph  vs  Dense Full Graph
    """

    def __init__(
        self,
        cf_network,
        n_layers: int = 4,
        s_cfg: Optional[dict] = None,
        noise_power: float = 1.0,
    ):
        super().__init__()
        self.M = int(cf_network.M)
        self.N = int(cf_network.N)
        self.K = int(cf_network.K)
        self.P_max = float(getattr(cf_network, "P_max", 1.0))
        self.AP_limit = int(getattr(cf_network, "AP_limit", max(1, self.M // 3)))
        self.UE_limit = getattr(cf_network, "UE_limit", None)
        self.UE_limit = int(self.UE_limit) if self.UE_limit is not None else 0
        self.n_layers = int(n_layers)
        self.noise_power = float(noise_power)
        self.s_cfg = s_cfg or {}

        # Preserve the original aggregation defaults
        u_agg = self.s_cfg.get("u_agg", "max")
        u_use_attn = (u_agg == "attn")
        u_agg_mode = "max" if u_use_attn else u_agg

        v_agg = self.s_cfg.get("v_agg", "max")
        v_use_attn = (v_agg == "attn")
        v_agg_mode = "max" if v_use_attn else v_agg

        self.u_net = U_GNN(
            N=self.N,
            hidden_edge=int(self.s_cfg.get("u_hidden_edge", 128)),
            hidden_user=int(self.s_cfg.get("u_hidden_user", 128)),
            agg_mode=u_agg_mode,
            use_attn=u_use_attn
        )

        self.w_net = W_DNN(hidden=64)

        self.v_net = V_GNN(
            N=self.N,
            hidden_edge=int(self.s_cfg.get("v_hidden_edge", 128)),
            hidden_node=int(self.s_cfg.get("v_hidden_node", 128)),
            agg_mode=v_agg_mode,
            use_attn=v_use_attn,
            use_residual=True
        )

        # NOTE: the two index-embedding layers that used to be declared here
        # (16*(M+K) parameters) were never read in forward() and have been
        # removed, so the reported parameter count reflects only modules that
        # actually participate in the computation.

    def _build_dense_graph(self, H: torch.Tensor, S_use: torch.Tensor):
        """
        Full AP-UE graph:
          - no edge mask
          - no sparse pruning
          - all M*K edges kept
        """
        B, M, N, K = H.shape

        edge_index, _, batch_user_ptr, nodes_per_batch = build_graph_batched(
            cf_network=type("CF", (), dict(M=self.M, N=self.N, K=K, AP_limit=self.AP_limit))(),
            H_B=H,
            S_soft_B=S_use,
            device=H.device,
            prune_by_S=False,     # IMPORTANT: no internal sparse Top-C pruning
            edge_mask_B=None      # IMPORTANT: no external sparse mask
        )

        graph = {
            "edge_index": edge_index,
            "batch_user_ptr": batch_user_ptr,
            "nodes_per_batch": nodes_per_batch,
            "num_nodes_total": nodes_per_batch * B
        }
        return graph

    def forward(
        self,
        H: torch.Tensor,
        S: torch.Tensor,
        V0: Optional[torch.Tensor] = None,
        return_aux: bool = True,
        user_weights=None,   # keep interface compatibility
        cand_mask=None,      # ignored intentionally in dense version
    ):
        """
        Args:
            H: [B,M,N,K] complex
            S: [B,M,K] external topology / matching
            V0: optional initialization
            return_aux: whether to return aux dict
            user_weights: kept only for interface compatibility
            cand_mask: ignored in DenseGraphUnfolding

        Returns:
            if return_aux:
                V, aux
            else:
                V
        """
        B, M, N, K = H.shape

        S_hard = S.to(H.real.dtype).clamp(0, 1)
        S_soft = S_hard
        S_use = S_hard

        # 1) V initialization (same as original)
        if V0 is None:
            V = init_v_mrt_B(H, self.P_max, S_use)
        else:
            V = _per_ap_leq_norm_B(_mask_by_S_B(V0.to(H.dtype), S_use), self.P_max)

        # 2) Build FULL dense graph once
        graph = self._build_dense_graph(H, S_use)

        # 3) Input scaling (same as original)
        h_power = (H.abs() ** 2).mean(dim=(1, 2, 3), keepdim=True).sqrt()
        H_scaled = H / (h_power.clamp_min(1e-9))

        layers_aux = []

        # 4) Unfolding loop (same U/W/V update, but NO graph refresh)
        for layer in range(self.n_layers):
            u = self.u_net(H_scaled, V, graph, S_use)
            if torch.isnan(u).any():
                u = safe_nan_to_num(u, 0.0)

            w = self.w_net(u)
            if torch.isnan(w).any():
                w = safe_nan_to_num(w, 1e-6)

            V = self.v_net(H_scaled, u, w, V, graph, self.P_max, S_use)
            if torch.isnan(V).any():
                V = safe_nan_to_num(V, 0.0)

            if return_aux:
                with torch.no_grad():
                    sm = _hk_vk_smatrix_B(H, V)
                    sinr = _sinr_from_smatrix_B(sm, self.noise_power)
                    sr = torch.log2(1 + sinr).sum(1)
                layers_aux.append({"layer": layer, "sum_rate_B": sr.cpu()})

        if return_aux:
            aux = {
                "S": {
                    "S_soft": S_soft,
                    "S_hard": S_hard,
                },
                "layers": layers_aux,
                "config": {
                    "S_from": "external_matching",
                    "graph_type": "dense_full",
                    "cand_mask_used": False,
                    "graph_refresh": False,
                }
            }
            return V, aux
        else:
            return V