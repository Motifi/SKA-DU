# -*- coding: utf-8 -*-
"""Quick sanity for prune_mode=gated_topk: forward + mask size + grad flow."""
from __future__ import annotations
import torch
from cf_mimo.models.ska_du import SparseUnfoldingBeamformer
from cf_mimo.physics import NetWorkConfig
from cf_mimo.physics import _mask_by_S_B, _per_ap_leq_norm_B, cal_weighted_sum_rate

cfg = NetWorkConfig(M=30, N=2, K=6, P_max=0.2, AP_limit=4, UE_limit=4,
                    area_size=650.0, min_ap_distance=20.0, seed=0,
                    use_hotspot=True, num_hotspots=3, hotspot_radius=50.0, hotspot_ratio=0.8)
model = SparseUnfoldingBeamformer(cf_network=cfg, n_layers=2, s_cfg={
    "u_hidden_edge": 32, "u_hidden_user": 32, "u_agg": "max", "w_hidden": 32,
    "v_hidden_edge": 32, "v_hidden_node": 32, "v_agg": "max",
    "prune_mode": "gated_topk", "gate_hidden": 32, "gate_topk_C": 8,
}, noise_power=1.0)
assert model.prune_mode == "gated_topk" and hasattr(model, "gate_net")

g = torch.Generator().manual_seed(0)
H = torch.view_as_complex(torch.randn(2, cfg.M, cfg.N, cfg.K, 2, generator=g)).to(torch.complex64)
S = torch.zeros(2, cfg.M, cfg.K)
pw = (H.abs() ** 2).sum(dim=2)
for b in range(2):
    for k in range(cfg.K):
        S[b, pw[b, :, k].topk(2).indices, k] = 1.0

model.train()
V = model(H, S, return_aux=False)
print("V shape", tuple(V.shape), "finite", bool(torch.isfinite(V.real).all()))

mask = model.last_edge_mask
service = S > 0
edges_per_ue = (mask.sum(dim=1).float().mean()).item()
print("edges/UE (expect ~ C + service, ~<=10):", round(edges_per_ue, 2))
print("service edges kept:", bool((mask | ~service).all()))

Vp = _per_ap_leq_norm_B(_mask_by_S_B(V, S), cfg.P_max)
wsr = cal_weighted_sum_rate(cfg, H, Vp, S, alpha=None, noise_power=1.0).sum()
(-wsr).backward()
grad_ok = all(p.grad is not None and bool((p.grad.abs() > 0).any()) for p in model.gate_net.parameters())
print("gate_net grad flows:", grad_ok)
