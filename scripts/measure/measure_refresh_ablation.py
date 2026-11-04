# -*- coding: utf-8 -*-
"""
measure_refresh_ablation.py

Re-measure Fig. 9(b): per-sample CPU latency for per-layer rebuild versus
build-once graph construction, as a function of K.

WHY: the published figure's two latency series are HARDCODED literals in
plots/plot_pruning_week_figures.py:73-74:
    lat_refresh1 = [11.562, 21.233, 33.452, 45.135, 60.980]
    lat_refresh4 = [10.736, 19.613, 29.718, 40.694, 51.208]
Only the K=30 entry of the second series is traceable (it equals Table III's
Sparse unfolding latency); the other four values appear nowhere else in the repository,
and the two series may not even share a batch size. The reported "11% at K=30,
16% at K=50" is arithmetically consistent with those literals but rests on data
whose provenance cannot be established.

METHOD: one checkpoint per K is loaded ONCE and evaluated twice, with
`graph_refresh_every` overridden in s_cfg between runs. SparseUnfoldingBeamformer reads that key
inside forward(), so no model rebuild is needed and the two measurements differ
in exactly one thing -- the rebuild frequency. Everything else (weights,
channels, batch, thread count, warm-up) is identical by construction.

The refresh-frequency WSR panel of the figure is NOT touched here: it comes from
runs/prune_week (run_6/10/9), which are real, verified runs.

Usage:
  .venv/Scripts/python.exe measure_refresh_ablation.py --out refresh.json
"""
from __future__ import annotations

import argparse, json, math, statistics, sys, time
from pathlib import Path

import torch

from cf_mimo.paths import PROJECT_ROOT, resolve_run_arg   # noqa: E402

_ROOT = PROJECT_ROOT

from cf_mimo.evaluation import (                      # noqa: E402
    EvalConfig, build_multi_map_test_set, load_sparse_unfolding, _get_noise_power, make_base_cfg,
)
from cf_mimo.training import build_topk_batch           # noqa: E402
from cf_mimo.physics import (          # noqa: E402
    _mask_by_S_B, _per_ap_leq_norm_B,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=str, default="runs/as_dugnn_v2/run_1")
    ap.add_argument("--K-list", type=int, nargs="+", default=[10, 20, 30, 40, 50])
    ap.add_argument("--num-maps", type=int, default=20)
    ap.add_argument("--test-size", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--timed", type=int, default=300)
    ap.add_argument("--latency-batch", type=int, default=64)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    lb = max(1, args.latency_batch)

    print(f"Sparse unfolding latency: rebuild-every-layer (refresh=1) vs build-once (refresh=4)")
    print(f"latency batch={lb}, threads=1, warmup={args.warmup} calls, "
          f"timed={args.timed} calls; physical test set\n")
    print(f"{'K':>4} {'refresh=1':>11} {'refresh=4':>11} {'saving':>9}")
    print("-" * 40)

    rows = []
    for K in args.K_list:
        rd = resolve_run_arg(args.run_root) / f"M50_K{K}"
        cfg = EvalConfig(num_maps=args.num_maps, test_size=args.test_size, seed=42)
        cf, H_un, S_cpu = build_multi_map_test_set(cfg, K)
        B = H_un.shape[0]
        noise = _get_noise_power(cf)
        scale = 1.0 / math.sqrt(noise)
        base_cfg = make_base_cfg(cfg, K)
        model = load_sparse_unfolding(rd, base_cfg, dev)
        if model is None:
            print(f"{K:>4}   (no checkpoint at {rd})")
            continue
        model.eval()

        measured = {}
        for re_ in (1, 4):
            model.s_cfg["graph_refresh_every"] = re_
            lat = []
            with torch.inference_mode():
                for it in range(args.warmup + args.timed):
                    i0 = (it * lb) % max(1, B - lb)
                    hb = (H_un[i0:i0 + lb] * scale).to(torch.complex64).to(dev)
                    sb = build_topk_batch(H_un[i0:i0 + lb], base_cfg).to(
                        device=dev, dtype=hb.real.dtype)
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    t0 = time.perf_counter()
                    v = model(hb, S=sb, user_weights=None, return_aux=False)
                    v = _per_ap_leq_norm_B(_mask_by_S_B(v, sb), float(base_cfg.P_max))
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    if it >= args.warmup:
                        lat.append((time.perf_counter() - t0) / lb)
            measured[re_] = statistics.fmean(lat) * 1e3

        saving = 100.0 * (1.0 - measured[4] / measured[1])
        rows.append({"K": K, "refresh_1_ms": measured[1],
                     "refresh_4_ms": measured[4], "saving_pct": saving})
        print(f"{K:>4} {measured[1]:>10.4f} {measured[4]:>10.4f} {saving:>8.2f}%")
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if rows:
        print(f"\nmean saving over K: "
              f"{statistics.fmean(r['saving_pct'] for r in rows):+.2f}%")
        print("The published figure claims ~11% at K=30 and ~16% at K=50.")
    if args.out:
        Path(args.out).write_text(json.dumps({
            "protocol": {"latency_batch": lb, "threads": 1,
                         "warmup_calls": args.warmup, "timed_calls": args.timed,
                         "channel": "physical hotspot model",
                         "method": "one checkpoint per K, s_cfg override between runs"},
            "rows": rows}, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
