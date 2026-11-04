# -*- coding: utf-8 -*-
"""
Result audit: parameter counts and VRAM/edge figures behind Table III.

The plan requires checking whether DenseGraphUnfolding's "additional 1,280 parameters"
actually participate in the computation, and whether the reported parameter
counts in Table III can be reproduced from the current code.

Instantiate every compared family with the canonical scenario and the SAME
module hyperparameters, then count trainable parameters twice:
  (a) as declared by the module tree, and
  (b) restricted to tensors that actually receive a gradient / are read during a
      real forward pass.

Run: .venv/bin/python audit_param_counts.py
"""
from __future__ import annotations

import sys

import torch

from cf_mimo.physics import NetWorkConfig, gen_model
from cf_mimo.physics import gen_channel, init_v_mrt_B
from cf_mimo.solvers import select_topk_association
from cf_mimo.models.ska_du import SparseUnfoldingBeamformer
from cf_mimo.models.ska_du import DenseGraphUnfolding

M, N, K = 50, 4, 30
AP_LIMIT, UE_LIMIT, P_MAX = 8, 4, 0.2
NOISE_POWER = 6.3e-14

# Table III figures to check against. The serving row below is the generic
# sparse model configured with a serving graph, not ServingOnlyUnfolding.
# The numbers are historical Table III references, not results of these builds.
TABLE_III = {
    "Dense graph unfolding":   {"wsr": 110.93, "params": 140_555, "edges": 50.0},
    "Sparse unfolding (serving graph)": {"wsr": 102.23, "params": 139_275, "edges": 6.0},
    "Sparse unfolding":        {"wsr": 110.95, "params": 139_275, "edges": 30.4},
}

MODULE_CFG = {
    "u_hidden_edge": 128, "u_hidden_user": 128, "v_hidden_edge": 128,
    "v_hidden_node": 128, "w_hidden": 64, "u_agg": "max", "v_agg": "max",
}


def count_params(model):
    """(declared, actually-used) trainable parameter counts.

    'actually-used' = tensors that receive a gradient in a real forward+backward
    pass, which is the honest definition of "participates in the computation".
    """
    declared = sum(p.numel() for p in model.parameters() if p.requires_grad)
    for p in model.parameters():
        p.grad = None

    torch.manual_seed(0)
    cfg = NetWorkConfig(
        M=M, N=N, K=K, P_max=P_MAX, AP_limit=AP_LIMIT, UE_limit=UE_LIMIT,
        area_size=650.0, min_ap_distance=20.0, seed=1,
        use_hotspot=True, num_hotspots=3, hotspot_radius=50.0, hotspot_ratio=0.8,
    )
    net = gen_model(cfg)
    Hs = [gen_channel(net) for _ in range(4)]
    H = torch.stack(Hs, dim=0).to(torch.complex64)
    import math
    H = (H * (1.0 / math.sqrt(NOISE_POWER))).to(torch.complex64)
    S = select_topk_association(H, ap_limit=AP_LIMIT, ue_limit=UE_LIMIT).to(torch.float32)

    from cf_mimo.physics import cal_weighted_sum_rate
    model.train()
    V = model(H, S=S, user_weights=None, return_aux=False)
    loss = -cal_weighted_sum_rate(net, H, V, S, alpha=None, noise_power=1.0).mean()
    loss.backward()

    used, unused = 0, []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is not None and p.grad.abs().sum().item() > 0.0:
            used += p.numel()
        elif p.grad is not None:
            # touched but zero gradient: still part of the graph, count separately
            unused.append((name, p.numel(), "zero-grad"))
        else:
            unused.append((name, p.numel(), "no-grad"))
    return declared, used, unused


def main():
    print(f"scenario M={M} N={N} K={K} AP_limit={AP_LIMIT}\n")
    print(f"{'family':<34} {'declared':>10} {'grad-touched':>13}   Table III")
    print("-" * 58)

    rows = {}
    for name, fn in (
        ("Sparse unfolding", lambda: SparseUnfoldingBeamformer(
            cf_network=type("CF", (), dict(M=M, N=N, K=K, P_max=P_MAX,
                                           AP_limit=AP_LIMIT, UE_limit=UE_LIMIT))(),
            n_layers=4, s_cfg=dict(MODULE_CFG, prune_mode="heuristic",
                                   graph_edge_mode="physics"), noise_power=1.0)),
        ("Sparse unfolding (serving graph)", lambda: SparseUnfoldingBeamformer(
            cf_network=type("CF", (), dict(M=M, N=N, K=K, P_max=P_MAX,
                                           AP_limit=AP_LIMIT, UE_limit=UE_LIMIT))(),
            n_layers=4, s_cfg=dict(MODULE_CFG, prune_mode="heuristic",
                                   graph_C_h_mul=0, graph_C_eff_mul=0,
                                   graph_edge_mode="physics"), noise_power=1.0)),
        ("Dense graph unfolding", lambda: DenseGraphUnfolding(
            cf_network=type("CF", (), dict(M=M, N=N, K=K, P_max=P_MAX,
                                           AP_limit=AP_LIMIT, UE_limit=UE_LIMIT))(),
            n_layers=4, s_cfg=dict(MODULE_CFG), noise_power=1.0)),
    ):
        model = fn()
        declared, used, unused = count_params(model)
        ref = TABLE_III.get(name, {}).get("params")
        rows[name] = (declared, used)
        flag = ""
        if ref is not None:
            flag = "MATCH" if declared == ref else f"DIFF (paper {ref})"
        print(f"{name:<34} {declared:>10,} {used:>13,}   {flag}")
        for n, c, why in unused:
            print(f"      unused: {n} ({c:,}) [{why}]")

    print()
    d_decl = rows["Dense graph unfolding"][0] - rows["Sparse unfolding"][0]
    d_used = rows["Dense graph unfolding"][1] - rows["Sparse unfolding"][1]
    print(f"dense - Sparse unfolding : declared {d_decl:+,}   grad-touched {d_used:+,}")
    print(f"paper claims dense has +1,280 graph-construction parameters")
    if d_decl == 0 and d_used == 0:
        print("  -> NOT REPRODUCED: the two families now have identical parameter counts.")
        print("     The two index-embedding layers that used to account for 16*(M+K)")
        print(f"     = 16*({M}+{K}) = {16*(M+K):,} params were removed from BOTH families,")
        print("     so Table III's 1,280 delta and the dense-graph 140,555 entry are stale.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
