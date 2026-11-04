# -*- coding: utf-8 -*-
"""P0 / R1+R2: per-user rate vs user weight (alpha), and weighted vs unweighted gap.

For one test set built with the compare_wsr.py protocol (hotspot ON, seed 42,
``num_maps`` topologies x ``test_size`` fades) this script:

  * computes the beamformer V of every requested algorithm on the SAME channels
    and the SAME Top-K association,
  * derives the per-user SINR (hence rate = log2(1+SINR)),
  * re-scores each V twice: once with the official weights ``alpha``
    (``1/sqrt(per-user energy)`` normalised to mean 1) and once with ``alpha=1``.

Why: one hypothesis is that the evaluated sparse model never sees ``alpha``.
R1 asks whether the *high-alpha* (weak)
users are systematically under-served; R2 asks how much of the gap to WMMSE
disappears when the metric is the plain unweighted sum rate.

Performance note: the whole test set is collected first and every WMMSE /
G-R-WMMSE iteration count is then dispatched to the pool ONCE over all samples.
Per-map dispatches (5 samples at a time) plus ``maxtasksperchild=50`` make the
spawn pool recycle its workers constantly on Windows, which is ~15x slower.

Outputs (under --out-dir):
  peruser_K{K}.csv    one row per (sample, user, algorithm)
  summary_K{K}.csv    one row per algorithm: weighted WSR, unweighted sum rate
  quintiles_K{K}.json within-sample alpha quintiles: mean rate per algorithm

Usage:
  python scripts/evaluate/alpha_gap_analysis.py --K 30 --num_maps 20 --test_size 5 \
      --wmmse_iters 1 5 100 --grwmmse_iters 1 100 --out-dir compare/results/alpha_gap
"""
from __future__ import annotations

import argparse
import json
import math
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cf_mimo.paths import PROJECT_ROOT

from cf_mimo.evaluation import (  # noqa: E402
    ALGO_REGISTRY,
    EvalConfig,
    GPU_HEADS,
    _get_noise_power,
    _prepare_weights,
    _sync_if_cuda,
    build_topk_association_batch,
    device_select,
    generate_test_set,
    load_all_models,
    make_base_cfg,
    make_persistent_pool,
    run_grwmmse_pool_returnV,
    run_wmmse_pool_returnV,
    set_seed,
    sinr_metric,
)
from cf_mimo.physics import gen_model  # noqa: E402


def _per_user_rates(cf, H_unscaled, V, S, noise) -> torch.Tensor:
    """[B,M,N,K] -> [B,K] rate = log2(1+SINR), computed in float64."""
    one = torch.ones(H_unscaled.size(0), H_unscaled.size(3),
                     dtype=torch.float64, device=H_unscaled.device)
    sinr = sinr_metric(cf, H_unscaled.to(torch.complex128),
                       V.to(torch.complex128), S, one, float(noise))
    return torch.log2(1.0 + sinr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--M", type=int, default=50)
    ap.add_argument("--N", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num_maps", type=int, default=20)
    ap.add_argument("--test_size", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--algorithms", type=str, nargs="+",
                    default=["topk_sparse_unfolding", "topk_mrt", "topk_rzf"])
    ap.add_argument("--wmmse_iters", type=int, nargs="*", default=[1, 5, 100])
    ap.add_argument("--grwmmse_iters", type=int, nargs="*", default=[1, 100])
    ap.add_argument("--run_sparse_unfolding", "--run_dugnn", dest="run_sparse_unfolding", type=int, default=1)
    ap.add_argument("--out-dir", type=str, default="compare/results/alpha_gap")
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    out_dir = Path(PROJECT_ROOT) / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = EvalConfig(M=args.M, N=args.N, K_list=[args.K], seed=args.seed,
                     use_hotspot=True, num_maps=args.num_maps, test_size=args.test_size,
                     workers=args.workers, algorithms=list(args.algorithms),
                     run_sparse_unfolding=args.run_sparse_unfolding)
    cfg.resolve_paths(PROJECT_ROOT)

    set_seed(cfg.seed)
    device = device_select()
    print(f"[alpha_gap] device={device} K={args.K} maps={args.num_maps} "
          f"fades={args.test_size} algs={args.algorithms} "
          f"wmmse_iters={args.wmmse_iters} grwmmse_iters={args.grwmmse_iters}", flush=True)

    scenario = f"M{cfg.M}_K{args.K}"
    cf_net0 = gen_model(make_base_cfg(cfg, args.K))
    models = load_all_models(cfg, scenario, cf_net0, device)

    # ---------- phase 1: collect the whole test set + GPU-head beamformers ----
    maps = []          # per-map dict: cf, H_cpu, S_cpu, w_cpu, noise, V dict
    H_flat, S_flat, w_flat = [], [], []

    wanted_gpu = [k for k in args.algorithms
                  if ALGO_REGISTRY[k]["head"] not in ("wmmse", "grwmmse")
                  and (not ALGO_REGISTRY[k]["needs"]
                       or all(models.get(n) is not None for n in ALGO_REGISTRY[k]["needs"]))]

    for map_idx in range(cfg.num_maps):
        cf_net, H_set_cpu = generate_test_set(cfg, args.K, map_idx)
        noise = _get_noise_power(cf_net)
        wB_cpu = _prepare_weights(H_set_cpu * (1.0 / math.sqrt(noise)))
        S_cpu = build_topk_association_batch(H_set_cpu, cf_net)
        B = H_set_cpu.size(0)

        S_gpu = S_cpu.to(device=device, dtype=torch.float32)
        H_gpu = H_set_cpu.to(device)
        H_scaled = (H_gpu * (1.0 / math.sqrt(noise))).to(torch.complex64)
        ctx = {"cf": cf_net, "cfg": cfg, "device": device, "models": models,
               "H_set_cpu": H_set_cpu, "H_gpu": H_gpu, "H_scaled": H_scaled,
               "wB_cpu": wB_cpu, "wB_gpu": wB_cpu.to(device=device, dtype=torch.float32),
               "real_noise": noise, "cache": {}}

        V_map = {}
        for key in wanted_gpu:
            spec = ALGO_REGISTRY[key]
            _sync_if_cuda(device)
            V_map[spec["label"]] = GPU_HEADS[spec["head"]](ctx, S_gpu)
            _sync_if_cuda(device)
        del H_gpu, H_scaled, S_gpu
        if device.type == "cuda":
            torch.cuda.empty_cache()

        maps.append({"cf": cf_net, "H": H_set_cpu, "S": S_cpu, "w": wB_cpu,
                     "noise": noise, "V": V_map})
        for j in range(B):
            H_flat.append(H_set_cpu[j].contiguous())
            S_flat.append(S_cpu[j].contiguous())
            w_flat.append(wB_cpu[j].contiguous())
        print(f"[collect {map_idx + 1:03d}/{cfg.num_maps}] gpu_heads={len(V_map)}", flush=True)

    Btot = len(H_flat)
    print(f"[collect] {Btot} samples total", flush=True)

    # ---------- phase 2: solver frontier, ONE dispatch per iteration count ----
    solver_Vs = {}
    run_w = "topk_wmmse" in args.algorithms or "all" in args.algorithms
    run_gr = "topk_grwmmse" in args.algorithms or "all" in args.algorithms
    if run_w or run_gr:
        _, pool = make_persistent_pool(args.workers, 1, 10 ** 9)
        try:
            if run_w:
                for it in args.wmmse_iters:
                    V_list = run_wmmse_pool_returnV(pool, maps[0]["cf"], H_flat, S_flat,
                                                    w_flat, maps[0]["noise"], int(it))
                    V0 = torch.zeros((maps[0]["cf"].M, maps[0]["cf"].N, maps[0]["cf"].K),
                                     dtype=torch.complex128)
                    V_list = [v if v is not None else V0 for v in V_list]
                    solver_Vs[f"TopK Association + WMMSE@{it}"] = torch.stack(V_list, 0)
                    print(f"[solver] WMMSE@{it} done ({len(V_list)} samples)", flush=True)
            if run_gr:
                for it in args.grwmmse_iters:
                    V_list = run_grwmmse_pool_returnV(pool, maps[0]["cf"], H_flat, S_flat,
                                                      w_flat, maps[0]["noise"], int(it))
                    if any(v is None for v in V_list):
                        print(f"[warn] G-R-WMMSE@{it} returned None; skipping", flush=True)
                        continue
                    solver_Vs[f"TopK Association + G-R-WMMSE@{it}"] = torch.stack(V_list, 0)
                    print(f"[solver] G-R-WMMSE@{it} done ({len(V_list)} samples)", flush=True)
        finally:
            pool.close()
            pool.join()

    # ---------- phase 3: per-user rates for every algorithm -------------------
    rows = []
    summary = {}
    start = 0
    for map_idx, mp in enumerate(maps):
        B = mp["H"].size(0)
        sl = slice(start, start + B)
        H_dev = mp["H"].to(device)
        S_dev = mp["S"].to(device)
        alpha = mp["w"].to(torch.float64).to(device)

        Vs = dict(mp["V"])
        for label, V_all in solver_Vs.items():
            Vs[label] = V_all[sl].to(device)

        for label, V in Vs.items():
            rate = _per_user_rates(mp["cf"], H_dev, V, S_dev, mp["noise"])   # [B,K]
            wsr_w = (rate * alpha).sum(dim=1)
            sr_u = rate.sum(dim=1)
            rec = summary.setdefault(label, {"wsr_w": [], "sr_u": []})
            rec["wsr_w"].append(wsr_w.detach().cpu())
            rec["sr_u"].append(sr_u.detach().cpu())

            r_np = rate.detach().cpu().numpy()
            a_np = alpha.detach().cpu().numpy()
            for j in range(B):
                sid = map_idx * args.test_size + j
                for k in range(args.K):
                    rows.append((sid, map_idx, j, k, float(a_np[j, k]), float(r_np[j, k]), label))
        start += B
        print(f"[score {map_idx + 1:03d}/{len(maps)}] algs={len(Vs)}", flush=True)

    suffix = f"_{args.tag}" if args.tag else ""
    df = pd.DataFrame(rows, columns=["sample_id", "map_idx", "fade_idx", "user_k",
                                     "alpha", "rate", "algo"])
    df.to_csv(out_dir / f"peruser_K{args.K}{suffix}.csv", index=False)

    sum_rows = []
    for label, rec in summary.items():
        wsr_w = torch.cat(rec["wsr_w"]).numpy()
        sr_u = torch.cat(rec["sr_u"]).numpy()
        sum_rows.append({"algo": label, "n_samples": len(wsr_w),
                         "wsr_weighted": float(wsr_w.mean()),
                         "sumrate_unweighted": float(sr_u.mean())})
    sdf = pd.DataFrame(sum_rows).sort_values("wsr_weighted", ascending=False)
    sdf.to_csv(out_dir / f"summary_K{args.K}{suffix}.csv", index=False)

    df["q"] = df.groupby(["algo", "sample_id"])["alpha"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=[0, 1, 2, 3, 4]).astype(int))
    quint = df.groupby(["algo", "q"])["rate"].mean().unstack("q").round(3)

    df["qabs"] = pd.qcut(df["alpha"].rank(method="first"), 5, labels=[0, 1, 2, 3, 4]).astype(int)
    quint_abs = df.groupby(["algo", "qabs"])["rate"].mean().unstack("qabs").round(3)

    payload = {
        "K": args.K, "num_maps": args.num_maps, "test_size": args.test_size,
        "summary": sdf.to_dict(orient="records"),
        "quintile_within_sample_mean_rate": quint.to_dict(orient="index"),
        "quintile_absolute_alpha_mean_rate": quint_abs.to_dict(orient="index"),
    }
    (out_dir / f"quintiles_K{args.K}{suffix}.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== summary ===")
    print(sdf.to_string(index=False))
    print("\n=== mean rate by within-sample alpha quintile (0=strong ... 4=weak) ===")
    print(quint.to_string())
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    try:
        import torch.multiprocessing as mp
        mp.set_start_method("spawn", force=True)
    except Exception:
        pass
    main()
