# -*- coding: utf-8 -*-
"""R4: WMMSE iteration sweep with a SINGLE-THREAD latency that is actually usable.

The original ``wmmse_iter_sweep.py`` timed the 8-worker throughput pool and
divided the wall clock by the number of samples, i.e. it reported roughly
``single_thread_latency / 8``.  That number cannot be put next to a batch=1
single-thread model latency (the requirements doc flags this explicitly).

This script keeps the *WSR* sweep on the fast pool (WSR does not depend on the
worker count) and adds a second phase that re-runs the same solver on a small
sample subset with ``--time_workers 1`` so the reported milliseconds are a real
per-sample latency.

Output: ``<out>/wmmse_iter_sweep_v2_K{K}.csv`` with columns

    algo, iter, wsr, ms_per_sample_parallel, ms_per_sample_single

Usage:
  python scripts/evaluate/wmmse_iter_sweep_v2.py --K 30
"""
from __future__ import annotations

import argparse
import math
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import time
from pathlib import Path

import pandas as pd
import torch

from cf_mimo.paths import PROJECT_ROOT

from cf_mimo.evaluation import (  # noqa: E402
    EvalConfig,
    _get_noise_power,
    _prepare_weights,
    build_topk_association_batch,
    generate_test_set,
    make_persistent_pool,
    run_grwmmse_pool_returnV,
    run_wmmse_pool_returnV,
    wsr_metric,
)

WMMSE_ITERS = [1, 2, 3, 5, 10, 20, 50, 100]
GR_ITERS = [1, 3, 10, 100]


def _collect(cfg, K):
    H_list, S_list, w_list = [], [], []
    cf_net = None
    real_noise = None
    for map_idx in range(cfg.num_maps):
        cf_net, H_set = generate_test_set(cfg, K, map_idx)
        if real_noise is None:
            real_noise = _get_noise_power(cf_net)
        wB = _prepare_weights(H_set * (1.0 / math.sqrt(real_noise)))
        S = build_topk_association_batch(H_set, cf_net)
        for j in range(H_set.size(0)):
            H_list.append(H_set[j].contiguous())
            S_list.append(S[j].contiguous())
            w_list.append(wB[j].contiguous())
    return cf_net, real_noise, H_list, S_list, w_list


def _wsr_of(cf_net, real_noise, H_list, S_list, w_list, V_list, dtype=torch.complex128):
    H_B = torch.stack(H_list, 0).to(dtype)
    S_B = torch.stack(S_list, 0).to(torch.float32)
    V_B = torch.stack(V_list, 0).to(dtype)
    w64 = torch.stack([w.to(torch.float64) for w in w_list], 0)
    return float(wsr_metric(cf_net, H_B, V_B, S_B, w64, real_noise).mean().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num_maps", type=int, default=100)
    ap.add_argument("--test_size", type=int, default=10)
    ap.add_argument("--parallel_workers", type=int, default=8)
    ap.add_argument("--time_workers", type=int, default=1)
    ap.add_argument("--time_samples", type=int, default=20,
                    help="samples used for the single-worker latency phase")
    ap.add_argument("--out", type=str, default="compare/results")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--wmmse_iters", nargs="+", type=int, default=None,
                    help="override WMMSE_ITERS; values <= 0 are dropped, "
                         "an empty result skips WMMSE entirely")
    ap.add_argument("--gr_iters", nargs="+", type=int, default=None,
                    help="override GR_ITERS; values <= 0 are dropped, "
                         "an empty result skips G-R-WMMSE entirely")
    args = ap.parse_args()

    # None keeps the module-level ladder (default behaviour).  Explicit values
    # replace it; 0 acts as the "none" sentinel so the CLI can skip an
    # algorithm, which leaves an empty list that the loops below tolerate.
    wmmse_iters = WMMSE_ITERS if args.wmmse_iters is None else [i for i in args.wmmse_iters if i > 0]
    gr_iters = GR_ITERS if args.gr_iters is None else [i for i in args.gr_iters if i > 0]

    out_dir = Path(PROJECT_ROOT) / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = EvalConfig(K_list=[args.K], seed=args.seed, use_hotspot=True,
                     num_maps=args.num_maps, test_size=args.test_size)

    print(f"[R4] K={args.K} WSR set = {cfg.num_maps}x{cfg.test_size} "
          f"(hotspot ON, seed {cfg.seed}); latency phase workers={args.time_workers} "
          f"n={args.time_samples}")

    cf_net, real_noise, H_list, S_list, w_list = _collect(cfg, args.K)
    Btot = len(H_list)
    print(f"[R4] collected {Btot} samples")

    # ---------------- phase 1: WSR on the parallel pool --------------------
    _, pool = make_persistent_pool(args.parallel_workers, 1, 10000)
    wsr_tab = {}
    try:
        for algo, iters, fn in (("WMMSE", wmmse_iters, run_wmmse_pool_returnV),
                                ("G-R-WMMSE", gr_iters, run_grwmmse_pool_returnV)):
            for it in iters:
                t0 = time.perf_counter()
                V_list = fn(pool, cf_net, H_list, S_list, w_list, real_noise, int(it))
                dt = time.perf_counter() - t0
                if algo == "WMMSE":
                    V0 = torch.zeros((cf_net.M, cf_net.N, cf_net.K), dtype=torch.complex128)
                    V_list = [v if v is not None else V0 for v in V_list]
                elif any(v is None for v in V_list):
                    raise RuntimeError(f"{algo}@{it} returned None")
                wsr_tab[(algo, it)] = (float(_wsr_of(cf_net, real_noise, H_list, S_list, w_list, V_list)),
                                       dt / Btot * 1000.0)
                print(f"  {algo:<11}{it:>4}  WSR={wsr_tab[(algo, it)][0]:8.2f}  "
                      f"parallel={wsr_tab[(algo, it)][1]:8.3f} ms")
    finally:
        pool.close()
        pool.join()

    # ---------------- phase 2: single-thread latency, IN-PROCESS -------------
    # Calling through the pool would add the IPC round trip (the returned V is
    # M*N*K complex128 = 9.6 MB at M=50,N=4,K=30), which is not part of the
    # solver's cost and would inflate it by tens of ms.  The learned-model
    # latency in measure_learned_latency.py is measured in-process too, so this
    # keeps the two sides comparable.
    from cf_mimo.solvers import grwmmse_solver_fixedS, wmmse_solver_fixedS_jt

    torch.set_num_threads(1)
    n = min(args.time_samples, Btot)
    Hs, Ss, ws = H_list[:n], S_list[:n], w_list[:n]

    def _solve(algo, it, H, S, w):
        if algo == "WMMSE":
            return wmmse_solver_fixedS_jt(
                H=H, S=S, P_max=float(cf_net.P_max), noise=float(real_noise),
                max_iter=int(it), user_weights=w, V_init=None, delta=1e-6,
                return_trace=False)
        return grwmmse_solver_fixedS(
            H=H, S=S, P_max=float(cf_net.P_max), noise=float(real_noise),
            max_iter=int(it), user_weights=w, V_init=None, delta=1e-6,
            rho_tilde=None, mode="parallel", return_trace=False)

    single = {}
    for algo, iters in (("WMMSE", wmmse_iters), ("G-R-WMMSE", gr_iters)):
        for it in iters:
            H0 = Hs[0].to(torch.complex128)
            S0 = Ss[0].to(torch.float32)
            w0 = ws[0].to(torch.float64)
            _solve(algo, it, H0, S0, w0)          # warm-up
            t0 = time.perf_counter()
            for j in range(n):
                Hj = Hs[j].to(torch.complex128)
                Sj = Ss[j].to(torch.float32)
                wj = ws[j].to(torch.float64)
                _solve(algo, it, Hj, Sj, wj)
            dt = time.perf_counter() - t0
            single[(algo, it)] = dt / n * 1000.0
            print(f"  [in-proc 1-thread] {algo:<11}{it:>4}  {single[(algo, it)]:9.3f} ms/sample",
                  flush=True)

    rows = []
    for (algo, it), (wsr, ms_par) in wsr_tab.items():
        rows.append({"algo": algo, "iter": it, "wsr": wsr,
                     "ms_per_sample_parallel": ms_par,
                     "ms_per_sample_single": single.get((algo, it)),
                     "parallel_workers": args.parallel_workers,
                     "time_workers": args.time_workers,
                     "time_samples": n})
    suffix = f"_{args.tag}" if args.tag else ""
    if rows:
        df = pd.DataFrame(rows).sort_values(["algo", "iter"])
    else:
        # Both ladders empty: keep a stable header instead of crashing.
        df = pd.DataFrame(columns=["algo", "iter", "wsr", "ms_per_sample_parallel",
                                   "ms_per_sample_single", "parallel_workers",
                                   "time_workers", "time_samples"])
    out_csv = out_dir / f"wmmse_iter_sweep_v2_K{args.K}{suffix}.csv"
    df.to_csv(out_csv, index=False)
    print("\n" + df.to_string(index=False))
    print(f"\nwrote {out_csv}")


if __name__ == "__main__":
    try:
        import torch.multiprocessing as mp
        mp.set_start_method("spawn", force=True)
    except Exception:
        pass
    main()
