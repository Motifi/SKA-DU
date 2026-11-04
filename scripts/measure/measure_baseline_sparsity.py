# -*- coding: utf-8 -*-
"""
Baseline measurement: how sparse is Sparse unfolding's CURRENT heuristic dynamic mask?

Replicates SparseUnfoldingBeamformer._dynamic_edge_mask (defaults: C_h_mul=3, C_eff_mul=3,
s_thr=0.01, cand_mask=None) at the canonical scenario (M=50, N=4, hotspot
True/3/50.0/0.8, AP_limit=8, UE_limit=4), first-layer mask (V = MRT init).

Reports per-UE kept-edge statistics for K in {10,20,30,40,50}.
"""
from __future__ import annotations

import math

import torch

from cf_mimo.physics import NetWorkConfig, gen_model
from cf_mimo.physics import gen_channel, init_v_mrt_B
from cf_mimo.solvers import select_topk_association

M, N = 50, 4
AP_LIMIT, UE_LIMIT = 8, 4
P_MAX = 0.2
NOISE_POWER = 6.3e-14
C_H_MUL, C_EFF_MUL, S_THR = 3, 3, 0.01

N_TOPO, N_FADE = 10, 5


def make_cfg(K: int, seed: int) -> NetWorkConfig:
    return NetWorkConfig(
        M=M, N=N, K=K, P_max=P_MAX, AP_limit=AP_LIMIT, UE_limit=UE_LIMIT,
        area_size=650.0, min_ap_distance=20.0, seed=seed,
        use_hotspot=True, num_hotspots=3, hotspot_radius=50.0,
        hotspot_ratio=0.8,
    )


def heuristic_mask(H: torch.Tensor, V: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    """Mirror of SparseUnfoldingBeamformer._dynamic_edge_mask with default multipliers."""
    B, M_, _, K = H.shape
    device = H.device
    C_h = min(M_, max(1, C_H_MUL * AP_LIMIT))
    C_eff = min(M_, max(1, C_EFF_MUL * AP_LIMIT))

    power = (H.real ** 2 + H.imag ** 2).sum(dim=2)           # [B,M,K]
    _, idx_h = torch.topk(power.transpose(1, 2), k=C_h, dim=2)
    mask = torch.zeros(B, M_, K, device=device, dtype=torch.bool)
    b_idx = torch.arange(B, device=device).view(B, 1, 1).expand(B, K, C_h)
    k_idx = torch.arange(K, device=device).view(1, K, 1).expand(B, K, C_h)
    mask[b_idx, idx_h, k_idx] = True

    # cross-user interference sum_{i != k} |h_{m,k}^H v_{m,i}|^2 (matches the fixed
    # SparseUnfoldingBeamformer._dynamic_edge_mask; the old diagonal |h_{m,k}^H v_{m,k}|^2 was a no-op)
    A = torch.einsum("bmnk,bmni->bmki", H.conj(), V)       # [B,M,K,K]: A[m,k,i]=h_{m,k}^H v_{m,i}
    eff_all = A.abs().pow(2)
    diag = torch.diagonal(eff_all, dim1=2, dim2=3)          # [B,M,K]
    eff = eff_all.sum(dim=3) - diag                          # [B,M,K] total interference m->k
    _, idx_e = torch.topk(eff.transpose(1, 2), k=C_eff, dim=2)
    b_idx = torch.arange(B, device=device).view(B, 1, 1).expand(B, K, C_eff)
    k_idx = torch.arange(K, device=device).view(1, K, 1).expand(B, K, C_eff)
    mask[b_idx, idx_e, k_idx] = True

    mask |= (S > S_THR)
    return mask


def main():
    torch.manual_seed(2026)
    scale = 1.0 / math.sqrt(NOISE_POWER)

    print(f"scenario: M={M}, N={N}, AP_limit={AP_LIMIT}, UE_limit={UE_LIMIT}, "
          f"C_h={C_H_MUL}*AP_limit={C_H_MUL*AP_LIMIT}, "
          f"C_eff={C_EFF_MUL}*AP_limit={C_EFF_MUL*AP_LIMIT}, s_thr={S_THR}")
    print(f"first-layer mask (V=MRT init), {N_TOPO} topologies x {N_FADE} fades each")
    print(f"{'K':>4} | {'edges/UE mean':>13} | {'min':>5} | {'max':>5} | "
          f"{'density':>7} | {'S edges/UE':>10} | {'union|TopC|':>11}")

    for K in (10, 20, 30, 40, 50):
        kept_all, sall, nonS_all = [], [], []
        for topo in range(N_TOPO):
            cfg = make_cfg(K, seed=1_000_000 + topo)
            net = gen_model(cfg)
            H_list = []
            for _ in range(N_FADE):
                H_list.append(gen_channel(net))
            H = torch.stack(H_list, dim=0).to(torch.complex64)          # [B,M,N,K]
            H_scaled = (H * scale).to(torch.complex64)

            S = select_topk_association(H, ap_limit=AP_LIMIT, ue_limit=UE_LIMIT).to(torch.float32)
            V = init_v_mrt_B(H_scaled, P_MAX, S)
            mask = heuristic_mask(H_scaled, V, S)

            kept = mask.sum(dim=1).float()          # [B,K] edges per UE
            s_cnt = (S > 0).sum(dim=1).float()      # [B,K] service edges per UE
            nonS = (mask & (S <= 0)).sum(dim=1).float()
            kept_all.append(kept.reshape(-1))
            sall.append(s_cnt.reshape(-1))
            nonS_all.append(nonS.reshape(-1))

        kept_all = torch.cat(kept_all)
        sall = torch.cat(sall)
        nonS_all = torch.cat(nonS_all)
        print(f"{K:>4} | {kept_all.mean().item():>13.2f} | "
              f"{kept_all.min().item():>5.0f} | {kept_all.max().item():>5.0f} | "
              f"{kept_all.mean().item()/M:>7.1%} | {sall.mean().item():>10.2f} | "
              f"{nonS_all.mean().item():>11.2f}")

    print("\n(density = kept edges / M possible per UE; "
          "'union|TopC|' = mean non-service edges kept by the two Top-C terms)")


if __name__ == "__main__":
    main()
