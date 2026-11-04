# -*- coding: utf-8 -*-
"""Measure per-method efficiency for the paper's efficiency table.

At M=50, N=4, K=30, AP_limit=8, batch=64 (canonical scenario):
  - Params            (torch numel)
  - avg edges/UE      (graph sparsity; drives FLOPs)
  - peak VRAM (inference / training)
  - CPU inference latency (single-thread, ms/sample)

Methods: Dense graph unfolding, Serving-only unfolding, Sparse unfolding (build-once).
"""
from __future__ import annotations

import time

import torch

from cf_mimo.physics import NetWorkConfig
from cf_mimo.models.ska_du import SparseUnfoldingBeamformer
from cf_mimo.models.ska_du import DenseGraphUnfolding
from cf_mimo.models.ska_du import ServingOnlyUnfolding
from cf_mimo.physics import _per_ap_leq_norm_B, _mask_by_S_B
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


def build_models(cf):
    s_cfg = {
        "u_hidden_edge": 128, "u_hidden_user": 128, "u_agg": "max",
        "w_hidden": 64, "v_hidden_edge": 128, "v_hidden_node": 128, "v_agg": "max",
        "enable_nan_guard": False, "enable_layer_aux": False,
        "prune_mode": "heuristic", "graph_C_h_mul": 3, "graph_C_eff_mul": 3,
        "graph_refresh_every": 4,
    }
    return {
        "Dense graph unfolding": DenseGraphUnfolding(cf, n_layers=4, s_cfg=s_cfg, noise_power=1.0),
        "Serving-only unfolding": ServingOnlyUnfolding(cf, n_layers=4, s_cfg=s_cfg, noise_power=1.0),
        "Sparse unfolding": SparseUnfoldingBeamformer(cf, n_layers=4, s_cfg=s_cfg, noise_power=1.0),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cf = make_cfg()
    H = torch.randn(BATCH, M, N, K, dtype=torch.cfloat, device=device)
    S = build_topk_association_batch(H.detach().cpu(), cf).to(device=device, dtype=H.real.dtype)
    w = torch.ones(BATCH, K, device=device)

    print(f"{'method':>16} | {'params':>8} | {'edges/UE':>8} | {'inf_VRAM':>8} | {'train_VRAM':>10} | {'lat_ms':>7}")
    for name, model in build_models(cf).items():
        model = model.to(device).eval()
        n_params = sum(p.numel() for p in model.parameters())

        # --- edges/UE + a forward for stats ---
        with torch.no_grad():
            if isinstance(model, SparseUnfoldingBeamformer):
                model(H, S=S, user_weights=w, return_aux=False)
                edges = model.last_edge_stats["edges_per_ue"]
            elif isinstance(model, ServingOnlyUnfolding):
                model(H, S=S, user_weights=w, return_aux=False)
                edges = float((S > 0.01).sum(dim=1).float().mean().item())
            elif isinstance(model, DenseGraphUnfolding):
                edges = float(M)  # fully connected M x K

        # --- CPU latency (single-thread) ---
        torch.set_num_threads(1)
        def fwd():
            with torch.no_grad():
                V = model(H, S=S, user_weights=w, return_aux=False)
                return _per_ap_leq_norm_B(_mask_by_S_B(V, S), P_MAX)
        for _ in range(WARMUP):
            fwd()
        t0 = time.perf_counter()
        for _ in range(RUNS):
            fwd()
        t1 = time.perf_counter()
        lat_ms = (t1 - t0) * 1000.0 / RUNS / BATCH

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # --- peak VRAM (inference + training) ---
        torch.cuda.reset_peak_memory_stats(device)
        m2 = build_models(cf)[name].to(device)
        m2.eval()
        with torch.no_grad():
            V = m2(H, S=S, user_weights=w, return_aux=False)
            _ = _per_ap_leq_norm_B(_mask_by_S_B(V, S), P_MAX)
        torch.cuda.synchronize()
        inf_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        del m2
        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats(device)
        m3 = build_models(cf)[name].to(device)
        m3.train()
        V = m3(H, S=S, user_weights=w, return_aux=False)
        out = _per_ap_leq_norm_B(_mask_by_S_B(V, S), P_MAX)
        out.abs().mean().backward()
        torch.cuda.synchronize()
        train_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        del m3
        torch.cuda.empty_cache()

        print(f"{name:>16} | {n_params:>8} | {edges:>8.1f} | {inf_vram:>8.1f} | {train_vram:>10.1f} | {lat_ms:>7.2f}")


if __name__ == "__main__":
    main()
