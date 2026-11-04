# -*- coding: utf-8 -*-
"""
Measure the efficiency effect of graph-refresh frequency (refresh=1 vs 2 vs 4)
for Sparse unfolding (heuristic, C=24) at the canonical scenario (M=50, N=4, K=30).

Reports: inference latency (GPU), peak inference VRAM, and edges/UE.
The latency gap between refresh=1 and refresh=4 directly reveals the
graph-construction (selector) overhead that "build once" eliminates.
"""
from __future__ import annotations

import time

import torch

from cf_mimo.physics import NetWorkConfig
from cf_mimo.models.ska_du import SparseUnfoldingBeamformer
from cf_mimo.evaluation import build_topk_association_batch

M, N, K = 50, 4, 30
BATCH = 64
P_MAX = 0.2
WARMUP, RUNS = 5, 20


def make_cfg() -> NetWorkConfig:
    return NetWorkConfig(
        M=M, N=N, K=K, P_max=P_MAX, AP_limit=8, UE_limit=4,
        area_size=650.0, min_ap_distance=20.0, seed=42,
        use_hotspot=True, num_hotspots=3, hotspot_radius=50.0, hotspot_ratio=0.8,
    )


def make_model(cf: NetWorkConfig, refresh: int, device) -> SparseUnfoldingBeamformer:
    s_cfg = {
        "u_hidden_edge": 128, "u_hidden_user": 128, "u_agg": "max",
        "w_hidden": 64, "v_hidden_edge": 128, "v_hidden_node": 128, "v_agg": "max",
        "prune_mode": "heuristic",
        "graph_C_h_mul": 3, "graph_C_eff_mul": 3,
        "graph_refresh_every": refresh,
        "enable_nan_guard": False, "enable_layer_aux": False,
    }
    return SparseUnfoldingBeamformer(cf_network=cf, n_layers=4, s_cfg=s_cfg, noise_power=1.0).to(device)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] device = {device}, M={M}, N={N}, K={K}, batch={BATCH}")
    cf = make_cfg()

    H = torch.randn(BATCH, M, N, K, dtype=torch.cfloat, device=device)
    S = build_topk_association_batch(H.detach().cpu(), cf).to(device=device, dtype=H.real.dtype)
    w = torch.ones(BATCH, K, device=device)

    print(f"{'refresh':>8} | {'inf_lat(ms)':>11} | {'inf_vram(MB)':>12} | {'edges/UE':>9}")
    for refresh in [1, 2, 4]:
        # ---- inference latency ----
        model = make_model(cf, refresh, device)
        model.eval()
        with torch.no_grad():
            for _ in range(WARMUP):
                _ = model(H, S=S, user_weights=w, return_aux=False)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(RUNS):
                _ = model(H, S=S, user_weights=w, return_aux=False)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        lat_ms = (t1 - t0) * 1000.0 / RUNS
        edges = model.last_edge_stats["edges_per_ue"]
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # ---- peak inference VRAM (reset BEFORE model setup, per profile script) ----
        torch.cuda.reset_peak_memory_stats(device)
        model = make_model(cf, refresh, device)
        model.eval()
        with torch.no_grad():
            _ = model(H, S=S, user_weights=w, return_aux=False)
        torch.cuda.synchronize()
        vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        del model
        torch.cuda.empty_cache()

        print(f"{refresh:>8} | {lat_ms:>11.3f} | {vram_mb:>12.1f} | {edges:>9.2f}")

    print("\n(latency gap refresh=1 vs 4 = 3x per-rebuild graph-construction cost)")


if __name__ == "__main__":
    main()
