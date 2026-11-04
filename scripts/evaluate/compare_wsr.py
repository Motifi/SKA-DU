# -*- coding: utf-8 -*-
"""
Compare Top-K association baselines on cell-free beamforming (WSR metric).

Typical usage:
  python compare_wsr.py --K_list 30
  python compare_wsr.py --K_list 10 20 30 40 50 --algorithms all
  python compare_wsr.py --K_list 30 --run_sparse_unfolding 1 --run_deepfp_cf 1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# -------------------- project path --------------------
from cf_mimo.paths import PROJECT_ROOT

# -------------------- shared evaluation infra --------------------
from cf_mimo.evaluation import (
    set_seed,
    device_select,
    make_persistent_pool,
    EvalConfig,
    ALGO_REGISTRY,
    PAPER_ALGO_REGISTRY,
    reserve_paper_outputs,
    validate_paper_selection,
    load_all_models,
    eval_all_metrics,
    generate_test_set,
    make_base_cfg,
    wsr_metric,
)
from cf_mimo.physics import gen_model


def _needs_solver_pool(algorithms) -> bool:
    """Only WMMSE-family heads use the persistent solver pool."""
    return "all" in algorithms or any(
        a in ("topk_wmmse", "topk_grwmmse") for a in algorithms)


def run_comparison(cfg: EvalConfig):
    validate_paper_selection(cfg.algorithms)
    set_seed(cfg.seed)
    device = device_select()
    print(f"\n[System] Device: {device}")

    cfg.resolve_paths(PROJECT_ROOT)
    if "topk_ska_du" in cfg.algorithms:
        reserve_paper_outputs(cfg.save_csv, Path(cfg.save_csv).parent / "detailed_wsr_per_sample_allK.csv")
    pool = None
    if _needs_solver_pool(cfg.algorithms):
        _, pool = make_persistent_pool(cfg.workers, cfg.threads_per_worker, cfg.maxtasksperchild)

    try:
        csv_path = Path(cfg.save_csv)
        cols = ["K", "Algorithm", "Mean WSR", "Time (s)"]
        if csv_path.exists():
            try:
                full_df = pd.read_csv(csv_path)
                if not all(c in full_df.columns for c in cols):
                    full_df = pd.DataFrame(columns=cols)
            except Exception:
                full_df = pd.DataFrame(columns=cols)
        else:
            full_df = pd.DataFrame(columns=cols)

        detailed_rows = []

        algo_order = list(ALGO_REGISTRY.keys()) if "all" in cfg.algorithms else list(cfg.algorithms)

        for K in cfg.K_list:
            print(f"\n{'=' * 72}")
            print(f"### Evaluating M={cfg.M}, K={K} | maps={cfg.num_maps} | fades/map={cfg.test_size}")
            print(f"### Algorithms: {algo_order}")
            print(f"{'=' * 72}")

            scenario = f"M{cfg.M}_K{K}"
            cf_net0 = gen_model(make_base_cfg(cfg, K))
            models = load_all_models(cfg, scenario, cf_net0, device)

            eval_cfg = EvalConfig(**vars(cfg))
            eval_cfg.algorithms = algo_order

            metrics_acc = {}
            for map_idx in range(cfg.num_maps):
                cf_net, H_set_cpu = generate_test_set(cfg, K, map_idx)

                det, time_info = eval_all_metrics(cf_net, H_set_cpu, models, eval_cfg, device, pool, wsr_metric)

                for algo_label, wsr_t in det.items():
                    if algo_label not in metrics_acc:
                        metrics_acc[algo_label] = {"wsr": 0.0, "time": 0.0}
                    metrics_acc[algo_label]["wsr"] += float(wsr_t.mean().item())
                    metrics_acc[algo_label]["time"] += float(time_info[algo_label])

                for algo_label, wsr_list in det.items():
                    for fade_idx, v in enumerate(wsr_list):
                        detailed_rows.append({
                            "K": int(K),
                            "map_idx": int(map_idx),
                            "fade_idx": int(fade_idx),
                            "sample_id": int(map_idx * cfg.test_size + fade_idx),
                            "Algorithm": algo_label,
                            "WSR": float(v),
                        })

                line = " | ".join([f"{k}: {v['wsr']:.2f}" for k, v in metrics_acc.items()])
                print(f"[Map {map_idx + 1:03d}/{cfg.num_maps}] {line}")

            print(f"\n>>> Final Averaged Results for K={K}:")
            out_rows = []
            for algo_label, sums in metrics_acc.items():
                avg_wsr = sums["wsr"] / float(cfg.num_maps)
                avg_time = sums["time"] / float(cfg.num_maps)
                out_rows.append({"K": int(K), "Algorithm": algo_label, "Mean WSR": avg_wsr, "Time (s)": avg_time})
                print(f"  {algo_label:<28}: WSR={avg_wsr:.4f} | Time={avg_time:.6f}s")

            for r in out_rows:
                mask = (full_df["K"] == r["K"]) & (full_df["Algorithm"] == r["Algorithm"])
                if mask.any():
                    full_df.loc[mask, "Mean WSR"] = r["Mean WSR"]
                    full_df.loc[mask, "Time (s)"] = r["Time (s)"]
                else:
                    full_df = pd.concat([full_df, pd.DataFrame([r])], ignore_index=True)

            full_df.sort_values(by=["K", "Algorithm"], inplace=True)
            full_df.to_csv(csv_path, index=False)
            print(f"  -> Summary saved to {csv_path}")

        detailed_csv = Path(cfg.save_csv).parent / "detailed_wsr_per_sample_allK.csv"
        if detailed_rows:
            pd.DataFrame(detailed_rows).to_csv(detailed_csv, index=False)
            print(f"\n[Saved] Detailed per-sample WSR -> {detailed_csv}")
            print("         Columns: K, map_idx, fade_idx, sample_id, Algorithm, WSR")

    finally:
        if pool is not None:
            pool.close()
            pool.join()
            print("[System] Persistent pool closed.")


# =========================================================
# CLI
# =========================================================
def build_parser():
    p = argparse.ArgumentParser()

    p.add_argument("--M", type=int, default=50)
    p.add_argument("--N", type=int, default=4)
    p.add_argument("--K_list", type=int, nargs="+", default=[10, 20, 30, 40, 50])

    p.add_argument("--AP_limit", type=int, default=8)
    p.add_argument("--UE_limit", type=int, default=4)
    p.add_argument("--P_max", type=float, default=0.2)

    p.add_argument("--area_size", type=float, default=650.0)
    p.add_argument("--min_ap_distance", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--use_hotspot", action="store_true")
    p.add_argument("--num_hotspots", type=int, default=3)
    p.add_argument("--hotspot_radius", type=float, default=50.0)
    p.add_argument("--hotspot_ratio", type=float, default=0.8)

    p.add_argument("--run_sparse_unfolding", "--run_dugnn", "--run_ska_du",
                   dest="run_sparse_unfolding", type=int, default=1)
    p.add_argument("--run_sparse_unfolding_name", "--run_dugnn_name", "--run_ska_du_name",
                   dest="run_sparse_unfolding_name", type=str, default="")
    p.add_argument("--run_deepfp_cf", type=int, default=1)
    p.add_argument("--run_deepfp_cf_name", type=str, default="")

    p.add_argument("--root_sparse_unfolding", "--root_dugnn", "--root_ska_du",
                   dest="root_sparse_unfolding", type=str, default="runs/as_dugnn_v2")
    p.add_argument("--root_deepfp_cf", type=str, default="runs/deepfp_cf")

    p.add_argument("--save_dir", type=str, default="compare/results")
    p.add_argument("--save_csv", type=str, default="comparison_metrics_all_K.csv")
    p.add_argument(
        "--algorithms",
        type=str,
        nargs="+",
        default=["topk_sparse_unfolding", "topk_deepfp_cf", "topk_wmmse", "topk_grwmmse"],
        choices=list(ALGO_REGISTRY.keys()) + list(PAPER_ALGO_REGISTRY.keys()) + ["all", "topk_dugnn"],
        help="Use topk_ska_du for strictly validated paper checkpoints and fresh CSV outputs.",
    )
    p.add_argument("--num_maps", type=int, default=100)
    p.add_argument("--test_size", type=int, default=10)

    p.add_argument("--wmmse_it_fixedS", type=int, default=100)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--threads_per_worker", type=int, default=1)
    p.add_argument("--maxtasksperchild", type=int, default=50)

    return p


def main():
    args = build_parser().parse_args()
    # Normalize the historical CLI spelling before constructing EvalConfig.
    args.algorithms = ["topk_sparse_unfolding" if key == "topk_dugnn" else key
                       for key in args.algorithms]
    validate_paper_selection(args.algorithms)
    args.algorithms = list(dict.fromkeys(args.algorithms))

    cfg = EvalConfig(
        M=args.M, N=args.N, K_list=list(args.K_list),
        AP_limit=args.AP_limit, UE_limit=args.UE_limit, P_max=args.P_max,
        area_size=args.area_size, min_ap_distance=args.min_ap_distance, seed=args.seed,
        use_hotspot=args.use_hotspot, num_hotspots=args.num_hotspots,
        hotspot_radius=args.hotspot_radius, hotspot_ratio=args.hotspot_ratio,
        num_maps=args.num_maps, test_size=args.test_size,
        wmmse_it_fixedS=args.wmmse_it_fixedS,
        workers=args.workers, threads_per_worker=args.threads_per_worker,
        maxtasksperchild=args.maxtasksperchild,
        algorithms=list(args.algorithms),
        run_sparse_unfolding=args.run_sparse_unfolding,
        run_sparse_unfolding_name=args.run_sparse_unfolding_name,
        run_deepfp_cf=args.run_deepfp_cf, run_deepfp_cf_name=args.run_deepfp_cf_name,
        root_sparse_unfolding=args.root_sparse_unfolding, root_deepfp_cf=args.root_deepfp_cf,
        save_dir=args.save_dir, save_csv=args.save_csv,
    )

    run_comparison(cfg)


if __name__ == "__main__":
    try:
        import torch.multiprocessing as mp
        mp.set_start_method("spawn", force=True)
    except Exception:
        pass
    main()