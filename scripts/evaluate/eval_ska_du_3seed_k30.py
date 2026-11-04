# -*- coding: utf-8 -*-
"""Task 3.2: 3-seed (42/43/44) K=30 stability check for SKA-DU.

Evaluates three paper-v2 SKA-DU checkpoints on the SAME canonical 1000-sample K=30
test set (test seed 42, M=50, K=30, N=4, hotspot ON, 100 maps x 10 fades) and
writes the per-seed + across-seed summary to
``compare/results/baseline_v3/as_dugnn_3seed_K30.json``.

Only the learned ``topk_sparse_unfolding`` head is used: no WMMSE / G-R-WMMSE solver is
constructed or called (the persistent solver pool is never created).
"""

from __future__ import annotations

import os

# Single-threaded, like the other evaluation scripts (set before numpy/torch).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from cf_mimo.paths import PROJECT_ROOT, RESULTS_ROOT
from cf_mimo.evaluation import (
    EvalConfig,
    device_select,
    eval_all_metrics,
    generate_test_set,
    load_all_models,
    make_base_cfg,
    set_seed,
    wsr_metric,
)
from cf_mimo.physics import gen_model


def _ckpt_path(root: str, run: int, scenario: str) -> Path:
    return PROJECT_ROOT / root / f"run_{run}" / scenario / "best.pt"


def _read_best_val_wsr(ckpt: Path) -> tuple[float, int]:
    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    return float(raw.get("best_val_wsr", float("nan"))), int(raw.get("step", -1))


def evaluate_seed(root: str, run: int, cfg: EvalConfig, device, K: int):
    scenario = f"M{cfg.M}_K{K}"
    eval_cfg = EvalConfig(**vars(cfg))
    eval_cfg.algorithms = ["topk_sparse_unfolding"]
    eval_cfg.root_sparse_unfolding = str(PROJECT_ROOT / root)

    cf_net0 = gen_model(make_base_cfg(eval_cfg, K))
    models = load_all_models(eval_cfg, scenario, cf_net0, device)
    model = models["sparse_unfolding"]
    if model is None:
        raise RuntimeError(f"SKA-DU checkpoint not found for root={root} run={run}")

    per_sample = []
    t0 = time.perf_counter()
    for map_idx in range(cfg.num_maps):
        cf_net, H_set_cpu = generate_test_set(cfg, K, map_idx)
        det, _ = eval_all_metrics(
            cf_net, H_set_cpu, {"sparse_unfolding": model}, eval_cfg, device, None, wsr_metric)
        label = "TopK Association + Sparse Unfolding"
        per_sample.extend(float(v) for v in det[label])
        if (map_idx + 1) % 10 == 0 or map_idx == cfg.num_maps - 1:
            print(f"    [map {map_idx + 1:03d}/{cfg.num_maps}] "
                  f"running mean={statistics.fmean(per_sample):.4f} "
                  f"({time.perf_counter() - t0:.1f}s)")

    elapsed = time.perf_counter() - t0
    n = len(per_sample)
    mean_wsr = statistics.fmean(per_sample)
    std_ddof0 = statistics.pstdev(per_sample)
    std_ddof1 = statistics.stdev(per_sample) if n > 1 else 0.0
    return {
        "n_samples": n,
        "test_wsr_mean": mean_wsr,
        "test_wsr_std": std_ddof0,
        "test_wsr_std_ddof0": std_ddof0,
        "test_wsr_std_ddof1": std_ddof1,
        "eval_seconds": elapsed,
        "_per_sample": per_sample,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--M", type=int, default=50)
    p.add_argument("--N", type=int, default=4)
    p.add_argument("--K", type=int, default=30)
    p.add_argument("--num_maps", type=int, default=100)
    p.add_argument("--test_size", type=int, default=10)
    p.add_argument("--seed", type=int, default=42, help="test-set seed (canonical)")
    p.add_argument("--out", type=str,
                   default=str(RESULTS_ROOT / "baseline_v3" / "as_dugnn_3seed_K30.json"))
    args = p.parse_args()

    cfg = EvalConfig(
        M=args.M, N=args.N, K_list=[args.K],
        seed=args.seed, use_hotspot=True,
        num_maps=args.num_maps, test_size=args.test_size,
    )

    device = device_select()
    print(f"[System] device={device}")
    print(f"[Protocol] M={cfg.M} K={args.K} N={cfg.N} hotspot={cfg.use_hotspot} "
          f"maps={cfg.num_maps} x fades={cfg.test_size} = {cfg.num_maps * cfg.test_size} samples, "
          f"test_seed={cfg.seed}")

    # (run root, run index, training seed).  The config of seed_43/44 differs
    # ONLY in --seed and --run_dir from runs/as_dugnn_v2/run_1.
    runs = [
        ("runs/as_dugnn_v2", 1, 42),
        ("runs/as_dugnn_v2_seeds/seed_43", 1, 43),
        ("runs/as_dugnn_v2_seeds/seed_44", 1, 44),
    ]

    set_seed(cfg.seed)
    seeds = {}
    for root, run, train_seed in runs:
        scenario = f"M{cfg.M}_K{args.K}"
        ckpt = _ckpt_path(root, run, scenario)
        if not ckpt.exists():
            raise FileNotFoundError(f"missing checkpoint: {ckpt}")
        best_val, step = _read_best_val_wsr(ckpt)
        print(f"\n=== seed={train_seed} | {ckpt.relative_to(PROJECT_ROOT)} | "
              f"step={step} best_val_wsr={best_val:.4f} ===")
        res = evaluate_seed(root, run, cfg, device, args.K)
        res.pop("_per_sample", None)
        res.update({
            "training_seed": train_seed,
            "checkpoint": str(ckpt.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "step": step,
            "best_val_wsr": best_val,
        })
        seeds[str(train_seed)] = res
        print(f"  -> seed {train_seed}: test WSR mean={res['test_wsr_mean']:.4f} "
              f"std={res['test_wsr_std']:.4f}")

    val_list = [r["best_val_wsr"] for r in seeds.values()]
    test_list = [r["test_wsr_mean"] for r in seeds.values()]
    summary = {
        "task": "Task 3.2 K=30 3-seed training stability verification",
        "protocol": {
            "M": cfg.M, "N": cfg.N, "K": args.K, "AP_limit": cfg.AP_limit,
            "UE_limit": cfg.UE_limit, "P_max": cfg.P_max, "area_size": cfg.area_size,
            "min_ap_distance": cfg.min_ap_distance, "use_hotspot": cfg.use_hotspot,
            "num_hotspots": cfg.num_hotspots, "hotspot_radius": cfg.hotspot_radius,
            "hotspot_ratio": cfg.hotspot_ratio,
            "num_maps": cfg.num_maps, "test_size": cfg.test_size,
            "num_samples": cfg.num_maps * cfg.test_size,
            "test_seed": cfg.seed, "head": "topk_sparse_unfolding",
            "note": "same fixed test set for every seed; no WMMSE/G-R-WMMSE solver run",
        },
        "seeds": seeds,
        "across_seed": {
            "n_seeds": len(seeds),
            "best_val_wsr_mean": statistics.fmean(val_list),
            "best_val_wsr_std": statistics.stdev(val_list) if len(val_list) > 1 else 0.0,
            "test_wsr_mean_mean": statistics.fmean(test_list),
            "test_wsr_mean_std": statistics.stdev(test_list) if len(test_list) > 1 else 0.0,
            "std_definition": "sample std (ddof=1) across the 3 training seeds",
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[Saved] {out}")
    print(json.dumps({k: v for k, v in summary.items() if k != "protocol"}, indent=2))


if __name__ == "__main__":
    # The learned heads do not need the spawn start method, but keep the same
    # guard convention as the other evaluation entry points.
    try:
        import torch.multiprocessing as mp
        mp.set_start_method("spawn", force=True)
    except Exception:
        pass
    main()
