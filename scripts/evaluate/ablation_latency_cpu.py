# -*- coding: utf-8 -*-
import argparse
import time
from types import SimpleNamespace

import pandas as pd
import torch

from cf_mimo.paths import PROJECT_ROOT as project_root

from cf_mimo.models.ska_du import SparseUnfoldingBeamformer
from cf_mimo.models.ska_du import DenseGraphUnfolding

from cf_mimo.evaluation import build_topk_association_batch
from cf_mimo.physics import _per_ap_leq_norm_B, _mask_by_S_B


def measure_latency_cpu(func, num_runs=20, warmup=5):
    for _ in range(warmup):
        func()

    t0 = time.perf_counter()
    for _ in range(num_runs):
        func()
    t1 = time.perf_counter()

    return (t1 - t0) * 1000.0 / num_runs  # ms


def run_final_profile(args):
    torch.set_num_threads(1)
    device = torch.device("cpu")

    M = int(args.M)
    N = int(args.N)
    AP_limit = int(args.AP_limit)
    UE_limit = int(args.UE_limit)
    P_max = float(args.P_max)
    batch_size = int(args.batch_size)
    K_list = list(args.K_list)

    print(f"=== Latency Profile (CPU 1-Thread, Batch={batch_size}, M={M}, N={N}) ===")
    results = []

    for K in K_list:
        print(f"\n--- Profiling K={K} ---")

        cf = SimpleNamespace(M=M, N=N, K=K, P_max=P_max, AP_limit=AP_limit, UE_limit=UE_limit)

        H = torch.randn(batch_size, M, N, K, dtype=torch.cfloat, device=device)
        S_match = build_topk_association_batch(H.cpu(), cf).to(device=device, dtype=H.real.dtype)
        user_weights = torch.ones(batch_size, K, device=device)

        s_cfg = {
            "u_hidden_edge": 128,
            "u_hidden_user": 128,
            "u_agg": "max",
            "w_hidden": 64,
            "v_hidden_edge": 128,
            "v_hidden_node": 128,
            "v_agg": "max",
            "enable_nan_guard": False,
            "enable_layer_aux": False,
            "graph_refresh_every": args.graph_refresh_every,
        }

        model_sparse = SparseUnfoldingBeamformer(cf_network=cf, n_layers=4, s_cfg=s_cfg, noise_power=1.0).to(device).eval()
        model_dense = DenseGraphUnfolding(cf_network=cf, n_layers=4, s_cfg=s_cfg, noise_power=1.0).to(device).eval()

        def run_sparse():
            with torch.no_grad():
                V = model_sparse(H, S=S_match, user_weights=user_weights, return_aux=False)
                _ = _per_ap_leq_norm_B(_mask_by_S_B(V, S_match), cf.P_max)

        def run_dense():
            with torch.no_grad():
                V = model_dense(H, S=S_match, user_weights=user_weights, return_aux=False)
                _ = _per_ap_leq_norm_B(_mask_by_S_B(V, S_match), cf.P_max)

        print("  Running sparse unfolding...")
        t_as_sample = measure_latency_cpu(run_sparse, num_runs=20, warmup=5) / batch_size
        print("  Running dense graph unfolding...")
        t_dense_sample = measure_latency_cpu(run_dense, num_runs=20, warmup=5) / batch_size

        print(f"  Sparse unfolding: {t_as_sample:.3f} ms/sample")
        print(f"  Dense graph      : {t_dense_sample:.3f} ms/sample")

        results.append({"K": K, "ADAPTIVE_UNFOLDING": t_as_sample,
                        "DENSE_UNFOLDING": t_dense_sample})

    out_dir = project_root / "compare" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "latency_cpu_comparison_v4.csv"
    pd.DataFrame(results).to_csv(csv_path, index=False)
    print(f"\n[Done] Results saved to {csv_path}")


def build_parser():
    p = argparse.ArgumentParser(description="CPU single-thread inference latency profiling.")
    p.add_argument("--M", type=int, default=30)
    p.add_argument("--N", type=int, default=4)
    p.add_argument("--AP_limit", type=int, default=8)
    p.add_argument("--UE_limit", type=int, default=4)
    p.add_argument("--P_max", type=float, default=0.2)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--K_list", type=int, nargs="+", default=[10, 20, 30, 40, 50])
    p.add_argument("--graph_refresh_every", type=int, default=1)
    return p


if __name__ == "__main__":
    run_final_profile(build_parser().parse_args())