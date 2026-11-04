# -*- coding: utf-8 -*-
from __future__ import annotations

import time
import argparse

import pandas as pd
import torch

from cf_mimo.paths import PROJECT_ROOT as project_root

from cf_mimo.physics import NetWorkConfig
from cf_mimo.models.ska_du import SparseUnfoldingBeamformer
from cf_mimo.models.ska_du import DenseGraphUnfolding
from cf_mimo.physics import _per_ap_leq_norm_B, _mask_by_S_B

from cf_mimo.evaluation import build_topk_association_batch


def measure_latency_inference(model_setup_func, forward_func, warmup=5, runs=20):
    model = model_setup_func()
    model.eval()

    for _ in range(warmup):
        with torch.no_grad():
            _ = forward_func(model)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(runs):
        with torch.no_grad():
            _ = forward_func(model)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    return (t1 - t0) * 1000.0 / runs


def measure_latency_training(model_setup_func, forward_func, warmup=3, runs=10):
    model = model_setup_func()
    model.train()

    for _ in range(warmup):
        model.zero_grad(set_to_none=True)
        out = forward_func(model)
        loss = out.abs().mean()
        loss.backward()

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(runs):
        model.zero_grad(set_to_none=True)
        out = forward_func(model)
        loss = out.abs().mean()
        loss.backward()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    return (t1 - t0) * 1000.0 / runs


def measure_peak_vram_inference(model_setup_func, forward_func, device):
    if device.type != "cuda":
        return float("nan")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = model_setup_func()
    model.eval()

    with torch.no_grad():
        _ = forward_func(model)

    torch.cuda.synchronize()
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    del model
    torch.cuda.empty_cache()
    return peak_mb


def measure_peak_vram_training(model_setup_func, forward_func, device):
    if device.type != "cuda":
        return float("nan")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = model_setup_func()
    model.train()

    out = forward_func(model)
    loss = out.abs().mean()
    loss.backward()

    torch.cuda.synchronize()
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    del model
    torch.cuda.empty_cache()
    return peak_mb


def run_profile():
    parser = argparse.ArgumentParser()
    parser.add_argument("--M", type=int, default=30)
    parser.add_argument("--N", type=int, default=4)
    parser.add_argument("--K", type=int, default=30)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--ue_limit", type=int, default=4)
    parser.add_argument("--ap_limit_list", type=int, nargs="+", default=[2, 4, 6, 8, 10, 12])
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--graph_C_h_mul", type=int, default=1)
    parser.add_argument("--graph_C_eff_mul", type=int, default=1)
    parser.add_argument("--graph_refresh_every", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda:0")
        print(f"[Info] Using GPU: {torch.cuda.get_device_name(device)}")
    else:
        device = torch.device("cpu")
        print("[Info] Using CPU")

    M = args.M
    N = args.N
    K = args.K
    P_max = 0.2
    batch_size = args.batch

    print(f"[Info] M={M}, N={N}, K={K}, batch={batch_size}")
    print(f"[Info] AP_limit sweep: {args.ap_limit_list}")

    results = []

    for ap_limit in args.ap_limit_list:
        print(f"\n--- Profiling AP_limit={ap_limit} ---")

        cf = NetWorkConfig(
            M=M,
            N=N,
            K=K,
            P_max=P_max,
            AP_limit=ap_limit,
            UE_limit=args.ue_limit,
            area_size=650.0,
            min_ap_distance=20.0,
            seed=42,
            use_hotspot=True,
            num_hotspots=3,
            hotspot_radius=50.0,
            hotspot_ratio=0.8,
        )

        H = torch.randn(batch_size, M, N, K, dtype=torch.cfloat, device=device)
        S_match = build_topk_association_batch(H.detach().cpu(), cf).to(
            device=device, dtype=H.real.dtype
        )
        user_weights = torch.ones(batch_size, K, device=device)

        s_cfg = {
            "u_hidden_edge": 128,
            "u_hidden_user": 128,
            "u_agg": "max",
            "w_hidden": 64,
            "v_hidden_edge": 128,
            "v_hidden_node": 128,
            "v_agg": "max",
            "graph_C_h_mul": args.graph_C_h_mul,
            "graph_C_eff_mul": args.graph_C_eff_mul,
            "graph_refresh_every": args.graph_refresh_every,
            "graph_s_thr": 0.01,
            "enable_nan_guard": False,
            "enable_layer_aux": False,
        }

        def setup_sparse():
            return SparseUnfoldingBeamformer(
                cf_network=cf,
                n_layers=args.n_layers,
                s_cfg=s_cfg,
                noise_power=1.0,
            ).to(device)

        def setup_dense():
            return DenseGraphUnfolding(
                cf_network=cf,
                n_layers=args.n_layers,
                s_cfg=s_cfg,
                noise_power=1.0,
            ).to(device)

        def forward_sparse(model):
            V = model(
                H,
                S=S_match,
                user_weights=user_weights,
                return_aux=False,
            )
            return _per_ap_leq_norm_B(_mask_by_S_B(V, S_match), cf.P_max)

        def forward_dense(model):
            V = model(
                H,
                S=S_match,
                user_weights=user_weights,
                return_aux=False,
            )
            return _per_ap_leq_norm_B(_mask_by_S_B(V, S_match), cf.P_max)

        # ---- Sparse unfolding ----
        as_inf_ms = measure_latency_inference(setup_sparse, forward_sparse)
        as_train_ms = measure_latency_training(setup_sparse, forward_sparse)
        as_inf_vram = measure_peak_vram_inference(setup_sparse, forward_sparse, device)
        as_train_vram = measure_peak_vram_training(setup_sparse, forward_sparse, device)

        print(f"  Sparse unfolding : inf_lat={as_inf_ms:.3f} ms | train_lat={as_train_ms:.3f} ms | "
              f"inf_vram={as_inf_vram:.2f} MB | train_vram={as_train_vram:.2f} MB")

        # ---- Dense graph unfolding ----
        du_inf_ms = measure_latency_inference(setup_dense, forward_dense)
        du_train_ms = measure_latency_training(setup_dense, forward_dense)
        du_inf_vram = measure_peak_vram_inference(setup_dense, forward_dense, device)
        du_train_vram = measure_peak_vram_training(setup_dense, forward_dense, device)

        print(f"  Dense graph      : inf_lat={du_inf_ms:.3f} ms | train_lat={du_train_ms:.3f} ms | "
              f"inf_vram={du_inf_vram:.2f} MB | train_vram={du_train_vram:.2f} MB")

        results.append({
            "AP_limit": ap_limit,
            "ADAPTIVE_UNFOLDING_Inf_Latency_ms": as_inf_ms,
            "ADAPTIVE_UNFOLDING_Train_Latency_ms": as_train_ms,
            "ADAPTIVE_UNFOLDING_Inf_VRAM_MB": as_inf_vram,
            "ADAPTIVE_UNFOLDING_Train_VRAM_MB": as_train_vram,
            "DENSE_UNFOLDING_Inf_Latency_ms": du_inf_ms,
            "DENSE_UNFOLDING_Train_Latency_ms": du_train_ms,
            "DENSE_UNFOLDING_Inf_VRAM_MB": du_inf_vram,
            "DENSE_UNFOLDING_Train_VRAM_MB": du_train_vram,
        })

        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_dir = project_root / "compare" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "aplimit_latency_vram_profile.csv"
    pd.DataFrame(results).to_csv(csv_path, index=False)
    print(f"\n[Done] Saved results to: {csv_path}")


if __name__ == "__main__":
    run_profile()