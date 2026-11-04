"""GNN scatter/aggregate ops and batched graph construction.

Moved verbatim from ``Communication_System/attachment.py``.  The 4-tuple /
5-tuple return contract of ``build_graph_batched`` is unchanged.
"""

from __future__ import annotations

import torch


def _check_agg_mode(mode: str):
    if mode not in ("sum", "mean", "max"):
        raise ValueError(f"agg_mode must be 'sum' | 'mean' | 'max', got {mode}")


def aggregate(z_e: torch.Tensor, index: torch.Tensor, dim_size: int, mode: str = "max") -> torch.Tensor:
    """
    z_e: [E, F], index: [E] -> out: [dim_size, F]
    """
    if mode == "max":
        out = z_e.new_full((dim_size, z_e.size(-1)), -1e9)
        if hasattr(out, "scatter_reduce_"):
            idx_exp = index.unsqueeze(-1).expand_as(z_e)
            out.scatter_reduce_(0, idx_exp, z_e, reduce="amax", include_self=False)
        else:
            out.index_reduce_(0, index, z_e, reduce="amax", include_self=False)
        # 非原位 (out-of-place) 处理未覆盖节点，保留 autograd 图
        out = torch.where(out == -1e9, torch.zeros_like(out), out)
        return out

    elif mode == "mean":
        out = z_e.new_zeros(dim_size, z_e.size(-1))
        out.index_add_(0, index, z_e)
        deg = z_e.new_zeros(dim_size, 1)
        deg.index_add_(0, index, torch.ones(z_e.size(0), 1, device=z_e.device, dtype=z_e.dtype))
        return out / deg.clamp_min(1.0)

    else:  # sum
        out = z_e.new_zeros(dim_size, z_e.size(-1))
        out.index_add_(0, index, z_e)
        return out


def scatter_softmax(logits: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """
    logits: [E], index: [E] -> att: [E] softmax within each group defined by index
    """
    logits32 = logits.float()
    max_val = torch.full((dim_size,), -1e9, device=logits.device, dtype=logits32.dtype)

    if hasattr(max_val, "index_reduce_"):
        max_val.index_reduce_(0, index, logits32, "amax", include_self=False)
    else:
        max_val.scatter_reduce_(0, index, logits32, reduce="amax", include_self=False)

    max_per_edge = max_val[index]
    scores = torch.exp(logits32 - max_per_edge)

    valid_mask = (max_per_edge > -1e9)
    scores = torch.where(valid_mask, scores, torch.zeros_like(scores))

    denom = torch.zeros(dim_size, device=logits.device, dtype=scores.dtype)
    denom.index_add_(0, index, scores)

    att = scores / (denom[index] + 1e-12)
    return att.to(logits.dtype)


def aggregate_weighted(z_e: torch.Tensor, att: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = z_e.new_zeros(dim_size, z_e.size(-1))
    out.index_add_(0, index, z_e * att.unsqueeze(-1))
    return out


def build_graph_batched(cf_network, H_B, S_soft_B=None, device=None, prune_by_S: bool = False, edge_mask_B=None, return_edge_bmk: bool = False):
    """
    [Strategy]: 邻居稀疏图 (Neighbor-Sparse Graph)
    保留 "潜在的强连接" 而不仅仅是 "服务连接"。

    Args:
        cf_network: object with attributes M, N, K, (optional) AP_limit
        H_B: [B,M,N,K] complex
        S_soft_B: [B,M,K] (optional) used ONLY as edge feature S_val
        prune_by_S: keep legacy behavior (TopC(|h|^2) ∪ {S>thr}) when edge_mask_B is None
        edge_mask_B: [B,M,K] bool mask. If provided, it OVERRIDES the internal mask construction.
    """
    device = device or H_B.device
    B = H_B.size(0)
    M, N, K = cf_network.M, cf_network.N, cf_network.K
    nodes_per_batch = M + K

    # --- 1. 计算链路强度 (Large Scale Fading Proxy) ---
    # Power: [B, M, K]
    power_bmk = (H_B.real ** 2 + H_B.imag ** 2).sum(dim=2)

    # --- 2. 生成稀疏 Mask ---
    if edge_mask_B is not None:
        # 外部传入的动态候选集（优先级最高）
        if edge_mask_B.shape != (B, M, K):
            raise ValueError(f"edge_mask_B shape mismatch. Expected {(B, M, K)}, got {tuple(edge_mask_B.shape)}")
        mask = edge_mask_B.to(device=device, dtype=torch.bool)

    elif prune_by_S and (S_soft_B is not None):
        # 策略：保留 Top-C 强的边 + 所有 S>0 的边
        ap_limit = getattr(cf_network, 'AP_limit', max(1, M // 3))
        C_neighbor = min(M, 3 * ap_limit)

        # 找到每个 UE 的 Top-C 强 AP: [B,K,C]
        _, topk_indices = torch.topk(power_bmk.transpose(1, 2), k=C_neighbor, dim=2)

        mask = torch.zeros(B, M, K, device=device, dtype=torch.bool)

        # 填充 Top-C
        b_idx_exp = torch.arange(B, device=device).view(B, 1, 1).expand(B, K, C_neighbor)
        k_idx_exp = torch.arange(K, device=device).view(1, K, 1).expand(B, K, C_neighbor)
        mask[b_idx_exp, topk_indices, k_idx_exp] = True

        # 强制包含 S > 0 的边 (服务边)
        mask = mask | (S_soft_B > 0.01)

    else:
        # 全连接
        mask = torch.ones(B, M, K, device=device, dtype=torch.bool)

    # --- 3. 生成索引 (Vectorized) ---
    indices = torch.nonzero(mask, as_tuple=False)  # [E, 3] (b, m, k)
    b_idx, m_idx, k_idx = indices[:, 0], indices[:, 1], indices[:, 2]

    # 全局节点索引
    batch_offset = b_idx * nodes_per_batch
    src_ap_global = batch_offset + m_idx
    dst_ue_global = batch_offset + M + k_idx
    edge_index_all = torch.stack([src_ap_global, dst_ue_global], dim=0)

    # --- 4. 提取特征 ---
    h_vec = H_B[b_idx, m_idx, :, k_idx]  # [E, N]
    h_real = torch.view_as_real(h_vec).reshape(-1, 2 * N)

    if S_soft_B is not None:
        s_val = S_soft_B[b_idx, m_idx, k_idx].unsqueeze(-1)  # [E, 1]
    else:
        s_val = torch.zeros(h_real.size(0), 1, device=device)

    edge_feat_all = torch.cat([h_real, s_val], dim=-1)  # 2N+1

    # 辅助索引
    batch_idx = torch.arange(B, device=device)
    u_start = batch_idx * nodes_per_batch + M
    u_end = u_start + K
    batch_user_ptr = torch.stack([u_start, u_end], dim=1)

    if return_edge_bmk:
        return edge_index_all, edge_feat_all, batch_user_ptr, nodes_per_batch, indices
    return edge_index_all, edge_feat_all, batch_user_ptr, nodes_per_batch
