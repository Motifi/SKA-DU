import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==================== Helpers ====================
# Shared tensor/GNN operations live in cf_mimo.physics.
from cf_mimo.physics import (
    _check_agg_mode,
    aggregate,
    scatter_softmax,
    aggregate_weighted,
    _mask_by_S_B,
    _per_ap_leq_norm_B,
)


# ==================== WMMSE closed form + local gradient features (Idea 1) ====================
def compute_wmmse_closed_form_and_grads(
    H: torch.Tensor,          # [B, M, N, K] complex, noise-normalized (noise_power=1.0)
    V: torch.Tensor,          # [B, M, N, K] complex, S-masked & power-projected
    alpha: Optional[torch.Tensor] = None,  # [B, K] or [K] real
    noise_power: float = 1.0,
):
    """
    Batch computation of the closed-form MMSE receiver u, weight w, and the
    per-(b,m,k) local WMMSE gradient features (Idea 1).

    IMPORTANT: H must be the RAW noise-normalized channel (noise_power=1.0).
    Do NOT pass H_scaled = H / h_power here: the extra per-sample scaling
    destroys the true SNR and the H/V power balance these formulas rely on.
    Normalization for MLP numerical stability happens at the feature level
    (callers divide edge features by a per-sample RMS), never before these
    inner products.

    Pure batched matrix ops, zero Python for-loops. Mirrors the math in
    cf_mimo/solvers/wmmse.py (frozen-G / Jacobi form): with G built from the
    current V,
      B_grad[b,m,:,k] = -c_k h_{m,k} + sum_l a_l G_{-m}[l,k] h_{m,l}.
    """
    B, M, N, K = H.shape
    dtype_r = H.real.dtype
    dtype_c = H.dtype
    device = H.device

    if alpha is None:
        mu = torch.ones(B, K, device=device, dtype=dtype_r)
    else:
        mu = alpha.to(device=device, dtype=dtype_r)
        if mu.dim() == 1:
            mu = mu.view(1, K).expand(B, K)

    # 1. Global effective channel G[b, k, l] = sum_m h_{b,m,k}^H v_{b,m,l}
    H_flat = H.reshape(B, M * N, K)
    V_flat = V.reshape(B, M * N, K)
    G = torch.bmm(H_flat.conj().transpose(1, 2), V_flat)  # [B, K, K]

    # 2. Closed-form u_k and w_k (scalar MMSE receiver)
    pow_mat = G.abs().pow(2)                              # [B, K, K]
    total_rx = pow_mat.sum(dim=2) + float(noise_power)    # [B, K]
    diag_G = torch.diagonal(G, dim1=1, dim2=2)            # [B, K] complex

    u_mmse = diag_G / total_rx.to(dtype_c)                # [B, K] complex
    # e_k = 1 - |G_{k,k}|^2 / total_rx
    e_mmse = (1.0 - (diag_G.abs().pow(2) / total_rx)).clamp_min(1e-6)  # [B, K]
    w_mmse = 1.0 / e_mmse                                 # [B, K]

    # 3. WMMSE coefficients a_k = mu_k * w_k * |u_k|^2, c_k = mu_k * w_k * u_k
    a_coeff = mu * w_mmse * (u_mmse.abs().pow(2))         # [B, K] real
    c_coeff = (mu * w_mmse).to(dtype_c) * u_mmse          # [B, K] complex

    # 4. Cross-AP residual interference gradient (vectorized wmmse.py AP update)
    # H_A[b, m, n, l] = H[b, m, n, l] * a_coeff[b, l]
    H_A = H * a_coeff.to(dtype_c).view(B, 1, 1, K)        # [B, M, N, K]
    # Global coupling: term_global[b, m, n, k] = sum_l H_A[b, m, n, l] * G[b, l, k]
    term_global = torch.einsum("bmnl,blk->bmnk", H_A, G)  # [B, M, N, K]
    # Local Gram Q_m[b, m, n, n'] = sum_l H_A[b, m, n, l] * conj(H[b, m, n', l])
    Q_local = torch.einsum("bmnl,bmjl->bmnj", H_A, H.conj())  # [B, M, N, N]
    term_self = torch.einsum("bmnj,bmjk->bmnk", Q_local, V)   # [B, M, N, K]

    # Residual interference gradient term2 = H_m A G_{-m}  -> [B, M, N, K]
    grad_interf = term_global - term_self                 # [B, M, N, K]
    # Signal gradient term1 = -H_m * c_k (wmmse.py term1, no conjugate)
    grad_signal = -H * c_coeff.to(dtype_c).view(B, 1, 1, K)   # [B, M, N, K]
    B_grad = grad_signal + grad_interf                    # [B, M, N, K]

    return {
        "u_mmse": u_mmse,         # [B, K] complex
        "w_mmse": w_mmse,         # [B, K] real
        "a_coeff": a_coeff,       # [B, K] real
        "c_coeff": c_coeff,       # [B, K] complex
        "Q_local": Q_local,       # [B, M, N, N] complex Hermitian
        "B_grad": B_grad,         # [B, M, N, K] complex
        "grad_interf": grad_interf,
        "total_rx": total_rx,     # [B, K] real
        "diag_G": diag_G,         # [B, K] complex
    }


# ==================== U_GNN (Receiver Update) ====================
class U_GNN(nn.Module):
    def __init__(self, N: int, hidden_edge=128, hidden_user=128, agg_mode="max", use_attn=False,
                 use_weights=False, phys_uw=False):
        super().__init__()
        self.agg_mode = agg_mode
        self.use_attn = use_attn
        self.N = N
        # R8: optionally append the per-UE weight alpha_k to every edge feature.
        # Default False keeps the historical 4N+1 input (legacy checkpoints and
        # bit-exact reproduction are unaffected).
        self.use_weights = bool(use_weights)
        # Idea 1: when True, the head predicts a multiplicative residual around
        # the closed-form u_mmse (passed as u_base) instead of the absolute u.
        # Default False keeps the historical direct prediction.
        self.phys_uw = bool(phys_uw)

        # Input Edge Feat: [Re(H), Im(H)] + [Re(V), Im(V)] + [S(m,k)] = 4N + 1
        # (+1 when use_weights: the per-UE weight alpha_k)
        d_in = 4 * N + 1 + (1 if self.use_weights else 0)
        self.edge_mlp = nn.Sequential(
            nn.Linear(d_in, hidden_edge), nn.GELU(),
            nn.Linear(hidden_edge, hidden_edge),
            nn.LayerNorm(hidden_edge)
        )

        if use_attn:
            self.att_gate = nn.Linear(hidden_edge, 1)

        self.user_mlp = nn.Sequential(
            nn.Linear(hidden_edge, hidden_user), nn.GELU(),
            nn.Linear(hidden_user, 2)  # Output Re(u), Im(u)
        )
        if self.phys_uw:
            # Modulation must start at exactly 1.0 so the network initially
            # trusts the closed-form u_mmse completely.
            nn.init.zeros_(self.user_mlp[-1].weight)
            nn.init.zeros_(self.user_mlp[-1].bias)

    def forward(self, H, V, prebuilt_graph, S_soft=None, alpha=None, u_base=None):
        # H, V: [B, M, N, K]
        # graph: AP-Node graph
        # u_base (Idea 1, phys_uw): closed-form u_mmse [B, K] complex. When the
        # head was built with phys_uw=True and u_base is given, user_mlp's
        # 2-dim output is interpreted as a complex residual Δu and the head
        # returns u_base * (1 + 0.5*tanh(Δu)) (identity at init). Otherwise
        # (legacy) the output is the absolute u.
        edge_index = prebuilt_graph["edge_index"]
        # src: AP, dst: UE
        src_ap, dst_ue = edge_index[0], edge_index[1]

        B = H.size(0)
        M, N, K = H.shape[1], H.shape[2], H.shape[3]
        MN = M * N
        nodes_per_batch = prebuilt_graph["nodes_per_batch"]  # M+K
        num_nodes_total = prebuilt_graph["num_nodes_total"]

        # 1. Gather Edge Features
        # Need to extract h_{mk} and v_{mk} for each edge
        # Calculate indices
        b_idx = src_ap // nodes_per_batch
        m_idx = src_ap - b_idx * nodes_per_batch  # [0..M-1]
        k_idx = dst_ue - b_idx * nodes_per_batch - M  # [0..K-1]

        h_vec = H[b_idx, m_idx, :, k_idx]  # [E, N]
        v_vec = V[b_idx, m_idx, :, k_idx]  # [E, N]

        h_flat = torch.view_as_real(h_vec).reshape(-1, 2 * N)
        v_flat = torch.view_as_real(v_vec).reshape(-1, 2 * N)

                # [NEW] Topology signal on each edge
        if S_soft is not None:
            s_val = S_soft[b_idx, m_idx, k_idx].unsqueeze(-1).to(h_flat.dtype)  # [E,1]
        else:
            s_val = torch.zeros((h_flat.size(0), 1), device=h_flat.device, dtype=h_flat.dtype)

        edge_feat = torch.cat([h_flat, v_flat, s_val], dim=-1)  # [E, 4N+1]
        if self.use_weights:
            # alpha_k broadcast onto every edge of UE k (R8)
            if alpha is None:
                a_val = torch.ones((h_flat.size(0), 1), device=h_flat.device, dtype=h_flat.dtype)
            else:
                a_val = alpha.to(h_flat.dtype)[b_idx, k_idx].unsqueeze(-1)  # [E,1]
            edge_feat = torch.cat([edge_feat, a_val], dim=-1)           # [E, 4N+2]

        # 2. Process Edges
        z_e = self.edge_mlp(edge_feat)

        # [learned pruning] gate messages by scorer output when provided
        p_e = prebuilt_graph.get("edge_score")
        if p_e is not None:
            z_e = z_e * p_e.unsqueeze(-1)

        # 3. Aggregate to UE (dst)
        if self.use_attn:
            score = self.att_gate(z_e).squeeze(-1)
            att = scatter_softmax(score, dst_ue, num_nodes_total)
            z_u_agg = aggregate_weighted(z_e, att, dst_ue, num_nodes_total)
        else:
            z_u_agg = aggregate(z_e, dst_ue, num_nodes_total, mode=self.agg_mode)

        # 4. Predict u (Extract UE nodes only)
        # We need to pick out the UE nodes from the aggregated array
        # Using batch_user_ptr is efficient
        all_ue_indices = []
        batch_user_ptr = prebuilt_graph["batch_user_ptr"]
        for b in range(B):
            s, e = batch_user_ptr[b]
            all_ue_indices.append(torch.arange(s, e, device=H.device))
        all_ue_indices = torch.cat(all_ue_indices)

        z_ue_final = z_u_agg[all_ue_indices]  # [B*K, hidden]

        u_out = self.user_mlp(z_ue_final)  # [B*K, 2]
        if self.phys_uw and u_base is not None:
            # Idea 1: multiplicative residual around the closed-form u_mmse.
            # user_mlp was zero-initialized, so at step 0 this is exactly u_base.
            d_re = u_out[:, 0]
            d_im = u_out[:, 1]
            factor = torch.complex(
                1.0 + 0.5 * torch.tanh(d_re),
                0.5 * torch.tanh(d_im),
            ).view(B, K).to(u_base.dtype)
            return u_base.to(factor.dtype) * factor
        u_cpx = torch.view_as_complex(u_out).view(B, K)

        return u_cpx


# ==================== W_DNN (Weight Update) ====================
class W_DNN(nn.Module):
    def __init__(self, hidden=128, use_weights=False, phys_uw=False):
        super().__init__()
        self.use_weights = bool(use_weights)
        # Idea 1: when True, the head predicts a multiplicative factor around
        # the closed-form w_mmse (passed as w_base) instead of the absolute w.
        # Default False keeps the historical direct prediction.
        self.phys_uw = bool(phys_uw)
        # Input u (2D) -> Output w (1D).  R8: optionally alpha_k joins u so the
        # learned weight can be conditioned on the true per-user weight, mirroring
        # WMMSE's mu entering the w-update.
        self.mlp = nn.Sequential(
            nn.Linear(2 + (1 if self.use_weights else 0), hidden), nn.GELU(),
            nn.Linear(hidden, 1),
            nn.Softplus()
        )
        if self.phys_uw:
            # Factor must start at exactly 1.0: Softplus(bias) == 1.0 <=>
            # bias == log(exp(1) - 1) == inv_softplus(1.0).
            nn.init.zeros_(self.mlp[2].weight)
            nn.init.constant_(self.mlp[2].bias, math.log(math.exp(1.0) - 1.0))

    def forward(self, u, alpha=None, w_base=None):
        # u: [B, K] complex
        # w_base (Idea 1, phys_uw): closed-form w_mmse [B, K] real. When the
        # head was built with phys_uw=True and w_base is given, the MLP output
        # is a positive factor (~1.0 at init) multiplying w_base. Otherwise
        # (legacy) the output is the absolute w.
        u_in = torch.stack([u.real, u.imag], dim=-1)
        if self.use_weights:
            if alpha is None:
                a_in = torch.ones_like(u.real).unsqueeze(-1)
            else:
                a_in = alpha.to(u.real.dtype).unsqueeze(-1)     # [B,K,1]
            u_in = torch.cat([u_in, a_in], dim=-1)
        out = self.mlp(u_in).squeeze(-1)
        if self.phys_uw and w_base is not None:
            return w_base.to(out.dtype) * out
        w = out
        return w + 1e-6


# ==================== V_GNN (Precoder Update) ====================
class V_GNN(nn.Module):
    def __init__(self, N: int, hidden_edge=128, hidden_node=128, agg_mode="max", use_attn=False, use_residual=True,
                 use_weights=False, phys_grad_feat=False, zero_init_residual=False):
        super().__init__()
        self.agg_mode = agg_mode
        self.use_attn = use_attn
        self.use_residual = use_residual
        self.N = N
        self.use_weights = bool(use_weights)
        # Idea 1: when True, append RMS-normalized B_grad (2N) + grad_interf (2N)
        # edge features from compute_wmmse_closed_form_and_grads. Default False
        # keeps the historical 4N+4(+1) input.
        self.phys_grad_feat = bool(phys_grad_feat)

        # Input Edge: [H(2N), S(1), V_prev(2N), u(2), w(1)] = 4N + 4
        # (+1 when use_weights: the per-UE weight alpha_k)
        # (+4N when phys_grad_feat: B_grad(2N) + grad_interf(2N))
        d_in = 4 * N + 4 + (1 if self.use_weights else 0) + (4 * N if self.phys_grad_feat else 0)

        self.edge_enc = nn.Sequential(
            nn.Linear(d_in, hidden_edge), nn.GELU(),
            nn.Linear(hidden_edge, hidden_edge),
            nn.LayerNorm(hidden_edge)
        )

        # [NEW] 增加可学习的节点 Embedding (对齐 WCGCN)
        # 即使是同一类 AP，有了 Embedding 后网络能学到更通用的特征变换
        self.ap_emb = nn.Parameter(torch.randn(1, hidden_node) * 0.01)
        # self.ue_emb = nn.Parameter(torch.randn(1, hidden_node) * 0.01) # V_GNN 不需要 UE 节点状态，它是汇聚到 AP

        if use_attn:
            self.att_gate = nn.Linear(hidden_edge, 1)

        # 输入维度增加了 hidden_node (来自初始 embedding)
        self.node_upd = nn.Sequential(
            nn.Linear(hidden_edge + hidden_node, hidden_node),  # [Agg_Msg, Self_Emb]
            nn.GELU(),
            nn.Linear(hidden_node, hidden_edge),
            nn.LayerNorm(hidden_edge)
        )

        self.edge_dec = nn.Sequential(
            nn.Linear(hidden_edge * 2, hidden_edge), nn.GELU(),
            nn.Linear(hidden_edge, 2 * N)
        )
        # Idea 2: when True, zero-initialize the last decoder layer and add a
        # learnable residual step size (init 0.1). At step 0 the head is then an
        # exact identity (V_out == V_prev on every edge), preserving a good
        # (e.g. RZF) initialization. Default False keeps historical behavior.
        if zero_init_residual:
            nn.init.zeros_(self.edge_dec[-1].weight)
            nn.init.zeros_(self.edge_dec[-1].bias)
            self.res_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, H, u, w, V_prev, prebuilt_graph, P_max, S_soft=None, alpha=None,
                  phys=None):
        # phys (Idea 1, optional): dict from compute_wmmse_closed_form_and_grads
        # holding "B_grad" and "grad_interf" [B, M, N, K] complex. Only read
        # when the head was built with phys_grad_feat=True; otherwise ignored
        # (legacy call sites pass nothing).
        edge_index = prebuilt_graph["edge_index"]
        src_ap, dst_ue = edge_index[0], edge_index[1]

        B = H.size(0)
        M, N, K = H.shape[1], H.shape[2], H.shape[3]
        nodes_per_batch = prebuilt_graph["nodes_per_batch"]
        num_nodes_total = prebuilt_graph["num_nodes_total"]

        # 1. Gather Edge Features (H, V, u, w)
        # ... (这部分 gathering 代码保持原样) ...
        # (请确保这里的 gathering 逻辑是正确的，参考之前给你的代码)
        b_idx = src_ap // nodes_per_batch
        m_idx = src_ap - b_idx * nodes_per_batch
        k_idx = dst_ue - b_idx * nodes_per_batch - M

        h_vec = H[b_idx, m_idx, :, k_idx]
        v_vec = V_prev[b_idx, m_idx, :, k_idx]
        u_val = u[b_idx, k_idx]
        w_val = w[b_idx, k_idx]

        h_flat = torch.view_as_real(h_vec).reshape(-1, 2 * N)
        v_flat = torch.view_as_real(v_vec).reshape(-1, 2 * N)
        u_flat = torch.stack([u_val.real, u_val.imag], dim=-1)
        w_flat = w_val.unsqueeze(-1)

        if S_soft is not None:
            s_val = S_soft[b_idx, m_idx, k_idx].unsqueeze(-1)  # [E, 1]
        else:
            s_val = torch.zeros_like(w_flat)

        edge_feat = torch.cat([h_flat, s_val, v_flat, u_flat, w_flat], dim=-1)
        if self.use_weights:
            if alpha is None:
                a_val = torch.ones((h_flat.size(0), 1), device=h_flat.device, dtype=h_flat.dtype)
            else:
                a_val = alpha.to(h_flat.dtype)[b_idx, k_idx].unsqueeze(-1)   # [E,1]
            edge_feat = torch.cat([edge_feat, a_val], dim=-1)                # [E, 4N+5]
        if self.phys_grad_feat and phys is not None:
            # Idea 1: RMS-normalized B_grad + grad_interf edge features.
            # The RMS is per-sample (over M,N,K) so cross-sample SNR variation
            # is preserved in the *relative* geometry while the MLP sees
            # unit-scale inputs.
            B_full = phys["B_grad"]
            I_full = phys["grad_interf"]
            rms = B_full.abs().pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1e-6)
            Bn = B_full / rms
            In = I_full / rms
            b_flat = torch.view_as_real(Bn[b_idx, m_idx, :, k_idx]).reshape(-1, 2 * N)
            i_flat = torch.view_as_real(In[b_idx, m_idx, :, k_idx]).reshape(-1, 2 * N)
            edge_feat = torch.cat([edge_feat, b_flat, i_flat], dim=-1)      # [E, 8N+5(+1)]

        # 2. Edge Encoder
        z_e = self.edge_enc(edge_feat)

        # [learned pruning] gate messages by scorer output when provided
        p_e = prebuilt_graph.get("edge_score")
        if p_e is not None:
            z_e = z_e * p_e.unsqueeze(-1)

        # 3. Aggregate to AP (src)
        if self.use_attn:
            score = self.att_gate(z_e).squeeze(-1)
            att = scatter_softmax(score, src_ap, num_nodes_total)
            z_ap_agg = aggregate_weighted(z_e, att, src_ap, num_nodes_total)
        else:
            z_ap_agg = aggregate(z_e, src_ap, num_nodes_total, mode=self.agg_mode)

        # 4. Update AP Node State
        # [NEW] 拼接 AP 自身的 Embedding
        # AP 节点索引是 src_ap，但在 dense 图里，AP 节点是连续的，
        # 简单起见，我们直接广播 parameter
        ap_emb_expanded = self.ap_emb.expand(num_nodes_total, -1)

        # 实际上 num_nodes_total 包含 UE，但我们只关心 AP 部分的 update
        # 不过 GNN 这里的实现是通用的，所以直接拼
        node_in = torch.cat([z_ap_agg, ap_emb_expanded], dim=-1)
        z_ap_new = self.node_upd(node_in)

        # 5. Update Edge (Distribute back)
        z_ap_mapped = z_ap_new[src_ap]
        z_combined = torch.cat([z_e, z_ap_mapped], dim=-1)

        # 6. Predict Delta V
        delta_v_flat = self.edge_dec(z_combined)
        delta_v = torch.view_as_complex(delta_v_flat.reshape(-1, N, 2))

        # 7. Update V (Residual)
        if self.use_residual:
            # Idea 2: learnable step size (identity at step 0 when
            # zero_init_residual=True). Legacy heads have no res_scale.
            scale = self.res_scale if hasattr(self, "res_scale") else 1.0
            V_new_vec = v_vec + scale * delta_v
        else:
            V_new_vec = delta_v

        # 8. Scatter back [B, M, N, K]
        V_out = torch.zeros_like(H)
        V_out[b_idx, m_idx, :, k_idx] = V_new_vec

        # 9. [CRITICAL] Output Masking
        # 虽然我们在全连接图上跑，但输出必须遵守 S 的约束
        if S_soft is not None:
            V_out = _mask_by_S_B(V_out, S_soft)

        V_out = _per_ap_leq_norm_B(V_out, P_max)

        return V_out


# ==================== V_GNN_Subproblem (Idea 3) ====================
# Supplemental component ablations, selected by the single string option
# s_cfg["supplement_ablation"]. Every value is FORWARD-ONLY: it changes no
# parameter and no state-dict key, so all arms share one checkpoint layout and a
# legacy checkpoint still loads with strict=True.
#   "none"          full model (default) -- required for the paper SKA_DU
#   "no_curvature"  force delta_log_a = 0 (drop the per-edge quadratic-weight
#                   correction; the rest of the subproblem is untouched)
#   "no_gradient"   force delta_B_full = 0 (drop the linear-term correction;
#                   every physical edge feature is still fed to the GNN)
#   "no_uw"         skip the learned U/W heads in every layer and feed the
#                   closed-form u_mmse / w_mmse to the V subproblem instead
#   "no_damping"    pin the damping step tau_m = 1 (lambda_m is kept)
# (The deep-supervision ablation is not a forward switch: use
# deep_supervision_weight=0 in the training entry point.)
SUPPLEMENT_ABLATIONS = (
    "none",
    "no_curvature",
    "no_gradient",
    "no_uw",
    "no_damping",
)


class V_GNN_Subproblem(nn.Module):
    """
    Idea 3: neural-assisted 4x4 closed-form subproblem solver head.

    The GNN no longer predicts Δv_{m,k} directly. Instead it predicts, per
    layer, three correction terms around the exact WMMSE subproblem:
      1) per-edge quadratic-weight scale  exp(Δlog_a)  applied to a_coeff;
      2) per-edge linear-term correction  ΔB            added to B_grad;
      3) per-AP diagonal loading λ_m (via Softplus head, replacing the
         eigh + 60-step bisection _waterfill_lambda) and damping τ_m.
    The corrected (Q_hat, B_hat) are then solved in one batched 4x4
    torch.linalg.solve (zero Python loops, differentiable).

    At init (zero-initialized edge_dec, ap_param_head bias [-2.3, 0.85]) the
    head trusts the physics completely: scale_a = 1, ΔB = 0,
    λ_m ≈ 0.1·tr(Q)/N, τ_m = sigmoid(0.85) ≈ 0.7 — i.e. a single damped
    Jacobi WMMSE sweep.

    `supplement_ablation` (see SUPPLEMENT_ABLATIONS) switches one correction
    term off for the supplement's component study. It is a forward-only flag:
    "none" reproduces the code above bit-exactly, and no value changes the
    parameter set.
    """

    def __init__(self, N: int, hidden_edge=128, hidden_node=128, agg_mode="mean",
                 supplement_ablation="none"):
        super().__init__()
        self.N = N
        self.agg_mode = agg_mode
        ablation = supplement_ablation
        if ablation not in SUPPLEMENT_ABLATIONS:
            raise ValueError(
                f"supplement_ablation must be one of {SUPPLEMENT_ABLATIONS}, "
                f"got {ablation!r}"
            )
        self.supplement_ablation = ablation

        # Edge input: [h(2N), v_prev(2N), B_grad(2N), grad_interf(2N),
        #              s(1), u(2), log_w(1), log_a(1), alpha(1)] = 8N + 6
        d_in = 8 * N + 6
        self.edge_enc = nn.Sequential(
            nn.Linear(d_in, hidden_edge), nn.GELU(),
            nn.Linear(hidden_edge, hidden_edge),
            nn.LayerNorm(hidden_edge),
        )
        self.ap_emb = nn.Parameter(torch.randn(1, hidden_node) * 0.01)
        self.node_upd = nn.Sequential(
            nn.Linear(hidden_edge + hidden_node, hidden_node), nn.GELU(),
            nn.Linear(hidden_node, hidden_edge),
            nn.LayerNorm(hidden_edge),
        )
        # AP-level head: log_lambda_m and logit_tau_m
        self.ap_param_head = nn.Linear(hidden_edge, 2)
        nn.init.zeros_(self.ap_param_head.weight)
        # init lambda ~0.1 (as a fraction of tr(Q)/N, see forward), tau ~0.7
        self.ap_param_head.bias.data.copy_(torch.tensor([-2.3, 0.85]))

        # Edge-level head: delta_B (2N) + delta_log_a (1)
        self.edge_dec = nn.Sequential(
            nn.Linear(hidden_edge * 2, hidden_edge), nn.GELU(),
            nn.Linear(hidden_edge, 2 * N + 1),
        )
        # Zero init: trust the physics B_grad / a_coeff completely at step 0.
        nn.init.zeros_(self.edge_dec[-1].weight)
        nn.init.zeros_(self.edge_dec[-1].bias)

    def forward(self, H, V_prev, phys_dict, prebuilt_graph, P_max, S_soft=None, alpha=None):
        # H: RAW noise-normalized channel [B,M,N,K] (NOT H_scaled — Q_hat needs
        # the true power scale); V_prev: current iterate; phys_dict: output of
        # compute_wmmse_closed_form_and_grads on (H, V_prev).
        B, M, N, K = H.shape
        device = H.device
        dtype_r = H.real.dtype
        dtype_c = H.dtype

        edge_index = prebuilt_graph["edge_index"]
        src_ap, dst_ue = edge_index[0], edge_index[1]
        nodes_per_batch = prebuilt_graph["nodes_per_batch"]
        num_nodes_total = prebuilt_graph["num_nodes_total"]

        b_idx = src_ap // nodes_per_batch
        m_idx = src_ap - b_idx * nodes_per_batch
        k_idx = dst_ue - b_idx * nodes_per_batch - M

        u = phys_dict["u_mmse"]              # [B, K] complex
        w = phys_dict["w_mmse"]              # [B, K] real
        a_coeff = phys_dict["a_coeff"]       # [B, K] real
        B_grad = phys_dict["B_grad"]         # [B, M, N, K] complex
        grad_interf = phys_dict["grad_interf"]

        # Feature-level RMS normalization only (physics above used raw H).
        h_rms = H.abs().pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1e-6)
        b_rms = B_grad.abs().pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1e-6)

        H_norm = H / h_rms
        B_norm = B_grad / b_rms
        I_norm = grad_interf / b_rms

        h_flat = torch.view_as_real(H_norm[b_idx, m_idx, :, k_idx]).reshape(-1, 2 * N)
        v_flat = torch.view_as_real(V_prev[b_idx, m_idx, :, k_idx]).reshape(-1, 2 * N)
        b_flat = torch.view_as_real(B_norm[b_idx, m_idx, :, k_idx]).reshape(-1, 2 * N)
        i_flat = torch.view_as_real(I_norm[b_idx, m_idx, :, k_idx]).reshape(-1, 2 * N)

        if S_soft is not None:
            s_val = S_soft[b_idx, m_idx, k_idx].unsqueeze(-1).to(dtype_r)
        else:
            s_val = torch.ones((h_flat.size(0), 1), device=device, dtype=dtype_r)
        u_val = u[b_idx, k_idx]
        u_flat = torch.stack([u_val.real, u_val.imag], dim=-1)
        log_w = w[b_idx, k_idx].clamp_min(1e-6).log().unsqueeze(-1)
        log_a = a_coeff[b_idx, k_idx].clamp_min(1e-6).log().unsqueeze(-1)
        if alpha is None:
            a_usr = torch.ones_like(s_val)
        else:
            a_usr = alpha.to(dtype_r)[b_idx, k_idx].unsqueeze(-1)

        edge_feat = torch.cat([
            h_flat, v_flat, b_flat, i_flat, s_val, u_flat, log_w, log_a, a_usr
        ], dim=-1)

        z_e = self.edge_enc(edge_feat)

        # [learned pruning] gate messages by scorer output when provided
        p_e = prebuilt_graph.get("edge_score")
        if p_e is not None:
            z_e = z_e * p_e.unsqueeze(-1)

        z_ap_agg = aggregate(z_e, src_ap, num_nodes_total, mode=self.agg_mode)
        ap_emb_exp = self.ap_emb.expand(num_nodes_total, -1)
        z_ap_new = self.node_upd(torch.cat([z_ap_agg, ap_emb_exp], dim=-1))

        # AP node rows: batch b owns rows [b*(M+K), b*(M+K)+M+K); APs first.
        ap_idx = (torch.arange(B, device=device).view(B, 1) * nodes_per_batch
                  + torch.arange(M, device=device).view(1, M)).reshape(-1)
        ap_nodes = z_ap_new[ap_idx].view(B, M, -1)       # [B, M, hidden]
        ap_params = self.ap_param_head(ap_nodes)          # [B, M, 2]

        # Edge decode
        z_combined = torch.cat([z_e, z_ap_new[src_ap]], dim=-1)
        edge_out = self.edge_dec(z_combined)              # [E, 2N + 1]
        delta_b_norm = torch.view_as_complex(edge_out[:, :2 * N].contiguous().reshape(-1, N, 2))
        delta_log_a = edge_out[:, 2 * N].clamp(-3.0, 3.0)
        if self.supplement_ablation == "no_curvature":
            # Ablation: remove the per-edge quadratic-weight correction only.
            # exp(0) == 1.0 exactly, so a_eff below reduces to the physical
            # a_coeff while everything else keeps its learned correction.
            delta_log_a = torch.zeros_like(delta_log_a)

        # Corrected quadratic weights: default = physics a_coeff on every (m,k),
        # edges only carry a multiplicative correction.
        scale_a_mat = torch.ones(B, M, K, device=device, dtype=dtype_r)
        scale_a_mat[b_idx, m_idx, k_idx] = torch.exp(delta_log_a)
        a_eff = a_coeff.unsqueeze(1) * scale_a_mat        # [B, M, K]

        H_A_eff = H * a_eff.to(dtype_c).unsqueeze(2)      # [B, M, N, K]
        Q_hat = torch.einsum("bmnk,bmjk->bmnj", H_A_eff, H.conj())  # [B, M, N, N]

        # Corrected linear term: default = physics B_grad, edges add ΔB.
        b_scale = b_rms.view(B, 1, 1, 1)[b_idx, 0, 0, 0]  # [E]
        delta_B_full = torch.zeros_like(B_grad)
        if self.supplement_ablation != "no_gradient":
            # "no_gradient" keeps every physical edge feature (b_flat / i_flat
            # above are untouched) and only drops this additive correction.
            delta_B_full[b_idx, m_idx, :, k_idx] = delta_b_norm * b_scale.view(-1, 1).to(dtype_c)
        B_hat = B_grad + delta_B_full                     # [B, M, N, K]

        if S_soft is not None:
            S_mask = (S_soft > 0.5).to(dtype_c).unsqueeze(2)  # [B, M, 1, K]
        else:
            S_mask = torch.ones(B, M, 1, K, device=device, dtype=dtype_c)
        B_hat_active = B_hat * S_mask

        # AP-adaptive diagonal loading, scale-invariant via tr(Q)/N.
        tr_Q = torch.diagonal(Q_hat, dim1=-2, dim2=-1).real.mean(dim=-1).clamp_min(1e-6)  # [B, M]
        lam_m = F.softplus(ap_params[..., 0]) * tr_Q + 1e-6   # [B, M]
        tau_m = torch.sigmoid(ap_params[..., 1]).view(B, M, 1, 1)

        eye_N = torch.eye(N, device=device, dtype=dtype_c).view(1, 1, N, N)
        Q_reg = Q_hat + lam_m.view(B, M, 1, 1).to(dtype_c) * eye_N  # [B, M, N, N]

        # One batched 4x4 solve: Q_reg @ V_solve = -B_hat_active
        V_solve = torch.linalg.solve(Q_reg, -B_hat_active)  # [B, M, N, K]
        V_solve = V_solve * S_mask
        V_solve = _per_ap_leq_norm_B(V_solve, P_max)

        # Damped convex combination + final projection
        if self.supplement_ablation == "no_damping":
            # Ablation: pin the damping step to 1, i.e. take the subproblem
            # solution directly. The AP diagonal loading lambda_m above is kept.
            V_out = V_solve
        else:
            V_out = (1.0 - tau_m) * V_prev + tau_m * V_solve
        V_out = _per_ap_leq_norm_B(_mask_by_S_B(V_out, S_soft), P_max)
        return V_out