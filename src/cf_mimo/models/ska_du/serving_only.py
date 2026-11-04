# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Optional, Dict, Any

import torch
import torch.nn as nn

from cf_mimo.physics import (
    build_graph_batched,
    init_v_mrt_B,
    _mask_by_S_B,
    _per_ap_leq_norm_B,
    safe_nan_to_num,
    _hk_vk_smatrix_B,
    _sinr_from_smatrix_B,
    _check_agg_mode,
    aggregate,
    scatter_softmax,
    aggregate_weighted,
)


# =========================================================
# U_GNN
# =========================================================
# NOTE: heads.py contains a parallel (near-duplicate) set of
# U_GNN/W_DNN/V_GNN used by the sparse and dense graph models. The two versions differ
# in minor implementation details (e.g. dtype casts, UE-index construction),
# so each model family keeps the head set it was trained with — do not merge
# without re-validating existing checkpoints.
class U_GNN(nn.Module):
    """
    Receiver update on true sparse graph:
        edge feature -> edge encoder -> user aggregation -> small head -> complex u
    """
    def __init__(
        self,
        N: int,
        hidden_edge: int = 128,
        hidden_user: int = 128,
        agg_mode: str = "max",
        use_attn: bool = False,
    ):
        super().__init__()
        self.N = N
        self.agg_mode = agg_mode
        self.use_attn = use_attn

        if not use_attn:
            _check_agg_mode(agg_mode)

        d_in = 4 * N + 1  # Re(H), Im(H), Re(V), Im(V), S

        self.edge_mlp = nn.Sequential(
            nn.Linear(d_in, hidden_edge),
            nn.GELU(),
            nn.Linear(hidden_edge, hidden_edge),
            nn.LayerNorm(hidden_edge),
        )

        if use_attn:
            self.att_gate = nn.Linear(hidden_edge, 1)

        self.user_mlp = nn.Sequential(
            nn.Linear(hidden_edge, hidden_user),
            nn.GELU(),
            nn.Linear(hidden_user, 2),
        )

    def forward(self, H, V, prebuilt_graph, S_soft=None):
        edge_index = prebuilt_graph["edge_index"]
        src_ap, dst_ue = edge_index[0], edge_index[1]

        B = H.size(0)
        M, N, K = H.shape[1], H.shape[2], H.shape[3]
        nodes_per_batch = prebuilt_graph["nodes_per_batch"]
        num_nodes_total = prebuilt_graph["num_nodes_total"]

        b_idx = torch.div(src_ap, nodes_per_batch, rounding_mode="floor")
        local_src = src_ap - b_idx * nodes_per_batch
        local_dst = dst_ue - b_idx * nodes_per_batch

        m_idx = local_src
        k_idx = local_dst - M

        h_vec = H[b_idx, m_idx, :, k_idx]
        v_vec = V[b_idx, m_idx, :, k_idx]

        h_flat = torch.view_as_real(h_vec).reshape(-1, 2 * N)
        v_flat = torch.view_as_real(v_vec).reshape(-1, 2 * N)

        if S_soft is not None:
            s_val = S_soft[b_idx, m_idx, k_idx].unsqueeze(-1).to(h_flat.dtype)
        else:
            s_val = torch.zeros((h_flat.size(0), 1), device=h_flat.device, dtype=h_flat.dtype)

        edge_feat = torch.cat([h_flat, v_flat, s_val], dim=-1)
        z_e = self.edge_mlp(edge_feat)

        if self.use_attn:
            score = self.att_gate(z_e).squeeze(-1)
            att = scatter_softmax(score, dst_ue, num_nodes_total)
            z_u_agg = aggregate_weighted(z_e, att, dst_ue, num_nodes_total)
        else:
            z_u_agg = aggregate(z_e, dst_ue, num_nodes_total, mode=self.agg_mode)

        ue_base = torch.arange(B, device=H.device).unsqueeze(1) * nodes_per_batch + M
        ue_offset = torch.arange(K, device=H.device).unsqueeze(0)
        all_ue_indices = (ue_base + ue_offset).reshape(-1)  # [B*K]

        z_ue_final = z_u_agg[all_ue_indices]
        u_out = self.user_mlp(z_ue_final)

        u_cpx = torch.view_as_complex(u_out.contiguous().view(-1, 1, 2)).view(B, K)
        return u_cpx


# =========================================================
# W_DNN
# =========================================================
class W_DNN(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
            nn.Softplus(),
        )

    def forward(self, u):
        u_in = torch.stack([u.real, u.imag], dim=-1)
        w = self.mlp(u_in).squeeze(-1)
        return w + 1e-6


# =========================================================
# V_GNN
# =========================================================
class V_GNN(nn.Module):
    def __init__(
        self,
        N: int,
        hidden_edge=128,
        hidden_node=128,
        agg_mode="max",
        use_attn=False,
        use_residual=True,
    ):
        super().__init__()
        self.agg_mode = agg_mode
        self.use_attn = use_attn
        self.use_residual = use_residual
        self.N = N

        d_in = 4 * N + 4  # H(2N), S(1), V_prev(2N), u(2), w(1)

        self.edge_enc = nn.Sequential(
            nn.Linear(d_in, hidden_edge),
            nn.GELU(),
            nn.Linear(hidden_edge, hidden_edge),
            nn.LayerNorm(hidden_edge),
        )

        self.ap_emb = nn.Parameter(torch.randn(1, hidden_node) * 0.01)

        if use_attn:
            self.att_gate = nn.Linear(hidden_edge, 1)

        self.node_upd = nn.Sequential(
            nn.Linear(hidden_edge + hidden_node, hidden_node),
            nn.GELU(),
            nn.Linear(hidden_node, hidden_edge),
            nn.LayerNorm(hidden_edge),
        )

        self.edge_dec = nn.Sequential(
            nn.Linear(hidden_edge * 2, hidden_edge),
            nn.GELU(),
            nn.Linear(hidden_edge, 2 * N),
        )

    def forward(self, H, u, w, V_prev, prebuilt_graph, P_max, S_soft=None):
        edge_index = prebuilt_graph["edge_index"]
        src_ap, dst_ue = edge_index[0], edge_index[1]

        B = H.size(0)
        M, N, K = H.shape[1], H.shape[2], H.shape[3]
        nodes_per_batch = prebuilt_graph["nodes_per_batch"]
        num_nodes_total = prebuilt_graph["num_nodes_total"]

        b_idx = torch.div(src_ap, nodes_per_batch, rounding_mode="floor")
        local_src = src_ap - b_idx * nodes_per_batch
        local_dst = dst_ue - b_idx * nodes_per_batch

        m_idx = local_src
        k_idx = local_dst - M

        h_vec = H[b_idx, m_idx, :, k_idx]
        v_vec = V_prev[b_idx, m_idx, :, k_idx]
        u_val = u[b_idx, k_idx]
        w_val = w[b_idx, k_idx]

        h_flat = torch.view_as_real(h_vec).reshape(-1, 2 * N)
        v_flat = torch.view_as_real(v_vec).reshape(-1, 2 * N)
        u_flat = torch.stack([u_val.real, u_val.imag], dim=-1)
        w_flat = w_val.unsqueeze(-1)

        if S_soft is not None:
            s_val = S_soft[b_idx, m_idx, k_idx].unsqueeze(-1).to(h_flat.dtype)
        else:
            s_val = torch.zeros_like(w_flat)

        edge_feat = torch.cat([h_flat, s_val, v_flat, u_flat, w_flat], dim=-1)
        z_e = self.edge_enc(edge_feat)

        if self.use_attn:
            score = self.att_gate(z_e).squeeze(-1)
            att = scatter_softmax(score, src_ap, num_nodes_total)
            z_ap_agg = aggregate_weighted(z_e, att, src_ap, num_nodes_total)
        else:
            z_ap_agg = aggregate(z_e, src_ap, num_nodes_total, mode=self.agg_mode)

        ap_emb_expanded = self.ap_emb.expand(num_nodes_total, -1)
        node_in = torch.cat([z_ap_agg, ap_emb_expanded], dim=-1)
        z_ap_new = self.node_upd(node_in)

        z_ap_mapped = z_ap_new[src_ap]
        z_combined = torch.cat([z_e, z_ap_mapped], dim=-1)

        delta_v_flat = self.edge_dec(z_combined)
        delta_v = torch.view_as_complex(delta_v_flat.reshape(-1, N, 2))

        V_new_vec = v_vec + delta_v if self.use_residual else delta_v

        V_out = torch.zeros_like(H)
        V_out[b_idx, m_idx, :, k_idx] = V_new_vec

        if S_soft is not None:
            V_out = _mask_by_S_B(V_out, S_soft)

        V_out = _per_ap_leq_norm_B(V_out, P_max)
        return V_out


# =========================================================
# Main model: serving-only graph unfolding
# =========================================================
class ServingOnlyUnfolding(nn.Module):
    """
    Unfolding ablation using only AP-UE edges indicated by S.

    This model retains its own independently trained U/W/V head set.
    """
    def __init__(
        self,
        cf_network,
        n_layers: int = 4,
        s_cfg: Optional[Dict[str, Any]] = None,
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

        self.enable_nan_guard = bool(self.s_cfg.get("enable_nan_guard", False))
        self.enable_layer_aux = bool(self.s_cfg.get("enable_layer_aux", False))

        u_hidden_edge = int(self.s_cfg.get("u_hidden_edge", 128))
        u_hidden_user = int(self.s_cfg.get("u_hidden_user", 128))
        v_hidden_edge = int(self.s_cfg.get("v_hidden_edge", 128))
        v_hidden_node = int(self.s_cfg.get("v_hidden_node", 128))

        u_agg = self.s_cfg.get("u_agg", "max")
        u_use_attn = (u_agg == "attn")
        u_agg_mode = "max" if u_use_attn else u_agg

        v_agg = self.s_cfg.get("v_agg", "max")
        v_use_attn = (v_agg == "attn")
        v_agg_mode = "max" if v_use_attn else v_agg

        self.u_net = U_GNN(
            N=self.N,
            hidden_edge=u_hidden_edge,
            hidden_user=u_hidden_user,
            agg_mode=u_agg_mode,
            use_attn=u_use_attn,
        )

        self.w_net = W_DNN(hidden=int(self.s_cfg.get("w_hidden", 64)))

        self.v_net = V_GNN(
            N=self.N,
            hidden_edge=v_hidden_edge,
            hidden_node=v_hidden_node,
            agg_mode=v_agg_mode,
            use_attn=v_use_attn,
            use_residual=True,
        )

    @torch.no_grad()
    def _dynamic_edge_mask(
        self,
        H: torch.Tensor,
        V: torch.Tensor,
        S_use: Optional[torch.Tensor],
        cand_mask: Optional[torch.Tensor] = None,
        C_h_mul: int = 3,
        C_eff_mul: int = 3,
        s_thr: float = 0.01,
    ) -> torch.Tensor:
        """
        True sparse graph:
        keep only connected AP-UE edges indicated by S_use.
        """
        B, M, N, K = H.shape
        device = H.device

        if S_use is None:
            return torch.zeros(B, M, K, device=device, dtype=torch.bool)

        return (S_use > float(s_thr))

    def forward(
        self,
        H: torch.Tensor,
        S: torch.Tensor,
        V0: Optional[torch.Tensor] = None,
        user_weights: Optional[torch.Tensor] = None,
        return_aux: bool = False,
        cand_mask: Optional[torch.Tensor] = None,
    ):
        B, M, N, K = H.shape
        assert M == self.M and N == self.N, f"H shape mismatch: got {(M, N)}, expected {(self.M, self.N)}"

        S_use = S.to(device=H.device, dtype=H.real.dtype).clamp(0, 1)

        if V0 is None:
            V = init_v_mrt_B(H, self.P_max, S_use)
        else:
            V = _per_ap_leq_norm_B(_mask_by_S_B(V0.to(H.dtype), S_use), self.P_max)

        edge_mask = self._dynamic_edge_mask(H, V, S_use, cand_mask=cand_mask)

        edge_index, _, batch_user_ptr, nodes_per_batch = build_graph_batched(
            cf_network=type("CF", (), dict(M=self.M, N=self.N, K=K, AP_limit=self.AP_limit))(),
            H_B=H,
            S_soft_B=S_use,
            device=H.device,
            prune_by_S=False,
            edge_mask_B=edge_mask,
        )

        graph = {
            "edge_index": edge_index,
            "batch_user_ptr": batch_user_ptr,
            "nodes_per_batch": nodes_per_batch,
            "num_nodes_total": nodes_per_batch * B,
        }

        h_power = (H.abs() ** 2).mean(dim=(1, 2, 3), keepdim=True).sqrt()
        H_scaled = H / h_power.clamp_min(1e-9)

        layers_aux = [] if (return_aux and self.enable_layer_aux) else None

        for layer in range(self.n_layers):
            u = self.u_net(H_scaled, V, graph, S_use)
            if self.enable_nan_guard and torch.isnan(u).any():
                u = safe_nan_to_num(u, nan=0.0)

            w = self.w_net(u)
            if self.enable_nan_guard and torch.isnan(w).any():
                w = safe_nan_to_num(w, nan=1e-6)

            V = self.v_net(H_scaled, u, w, V, graph, self.P_max, S_use)
            if self.enable_nan_guard and torch.isnan(V).any():
                V = safe_nan_to_num(V, nan=0.0)

            V = _per_ap_leq_norm_B(_mask_by_S_B(V, S_use), self.P_max)

            if layers_aux is not None:
                with torch.no_grad():
                    sm = _hk_vk_smatrix_B(H, V)
                    sinr = _sinr_from_smatrix_B(sm, self.noise_power)
                    sr = torch.log2(1.0 + sinr).sum(dim=1)
                layers_aux.append({
                    "layer": layer,
                    "sum_rate_B": sr.detach().cpu(),
                })

        V = _per_ap_leq_norm_B(_mask_by_S_B(V, S_use), self.P_max)

        if layers_aux is not None:
            aux = {
                "S": {"S_given": S_use},
                "layers": layers_aux,
                "config": {"topology_source": "external_fixed_matching"},
            }
            return V, aux

        return V