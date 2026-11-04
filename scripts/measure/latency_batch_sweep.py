# -*- coding: utf-8 -*-
"""
latency_batch_sweep.py

Does the claimed latency saving from graph sparsification survive a change of
batch size?

The protocol measurement (measure_efficiency_protocol.py, batch=1) produced a
puzzling ordering: Sparse unfolding with 52.9% of dense's edges was NOT faster than
dense (22.8 vs 20.8 ms), and serving-only Serving-only unfolding with 9.6% of the edges was
slower still. That points at per-call fixed overhead dominating at batch 1, in
which case the saving would only appear once the batch amortises that overhead.

This script measures PER-SAMPLE latency at several batch sizes so the
batch-dependence of the conclusion is visible instead of being assumed. It does
not decide which batch is "right" -- it shows what each choice implies.
"""
from __future__ import annotations

import argparse, json, math, statistics, sys, time
from pathlib import Path

import torch

from cf_mimo.paths import PROJECT_ROOT   # noqa: E402

_ROOT = PROJECT_ROOT

from cf_mimo.evaluation import (                      # noqa: E402
    EvalConfig, build_multi_map_test_set, load_sparse_unfolding, load_dense_graph,
    load_serving_only, _get_noise_power, make_base_cfg,
)
from cf_mimo.physics import (          # noqa: E402
    _mask_by_S_B, _per_ap_leq_norm_B,
)

METHODS = [
    ("Dense graph unfolding",   "runs/dugnn_dense/run_1/M50_K30", load_dense_graph),
    ("Serving-only unfolding", "runs/dusgnn/run_2/M50_K30",      load_serving_only),
    ("Sparse unfolding",        "runs/as_dugnn_v2/run_1/M50_K30", load_sparse_unfolding),
]


def make_caller(label, P_max):
    def call(m, hb, sb):
        return m(hb, S=sb, user_weights=None, return_aux=False)
    return call, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--num-maps", type=int, default=20)
    ap.add_argument("--test-size", type=int, default=10)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 64])
    ap.add_argument("--reps", type=int, default=50, help="timed BATCHES per setting")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = EvalConfig(num_maps=args.num_maps, test_size=args.test_size, seed=42)
    K = args.K
    cf, H_un, S_cpu = build_multi_map_test_set(cfg, K)
    B = H_un.shape[0]
    noise = _get_noise_power(cf)
    scale = 1.0 / math.sqrt(noise)
    H = (H_un * scale).to(torch.complex64)
    S = S_cpu.to(torch.float32)
    base_cfg = make_base_cfg(cfg, K)
    P_max = float(base_cfg.P_max)
    torch.set_num_threads(1)

    print(f"per-sample CPU latency (threads=1, device={dev}); test={B} samples")
    print(f"batches={args.batches}  reps={args.reps} timed batches each\n")
    hdr = "method".ljust(17) + "".join(f"b={b:<8d}" for b in args.batches)
    print(hdr); print("-" * len(hdr))

    out = {}
    for label, rundir, loader in METHODS:
        m = loader(Path(rundir), base_cfg, dev)
        if m is None:
            print(f"{label:17s} (no checkpoint)"); continue
        m.eval()
        call, needs_proj = make_caller(label, P_max)
        per_batch = {}
        for bs in args.batches:
            n = min(bs, B)
            hb = H[:n].to(dev); sb = S[:n].to(dev)
            with torch.inference_mode():
                for _ in range(5):                       # warmup
                    v = call(m, hb, sb)
                    if needs_proj:
                        v = _per_ap_leq_norm_B(_mask_by_S_B(v, sb), P_max)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                ts = []
                for _ in range(args.reps):
                    t0 = time.perf_counter()
                    v = call(m, hb, sb)
                    if needs_proj:
                        v = _per_ap_leq_norm_B(_mask_by_S_B(v, sb), P_max)
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    ts.append((time.perf_counter() - t0) / n)   # PER SAMPLE
            per_batch[bs] = statistics.fmean(ts) * 1e3
        out[label] = per_batch
        print(label.ljust(17) + "".join(f"{per_batch[b]:<10.3f}" for b in args.batches))
        del m
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    print("\nms per sample. If the ordering reverses with batch size, the claimed")
    print("saving is a property of the measurement protocol, not of the model.")
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
