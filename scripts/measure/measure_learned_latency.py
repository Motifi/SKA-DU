# -*- coding: utf-8 -*-
"""Protocol-compliant per-sample latency for the three compared learned models.

``measure_timing_protocol.py`` supports sparse unfolding and dense-graph checkpoints.  This companion script keeps the *methodology* identical --
batch=1, torch threads=1, real checkpoint, physical test set, explicit
warmup/timed counts, torch.cuda.synchronize around every timed region,
end-to-end = assoc + model forward + the family's own feasibility projection --
and only changes which model is built and how it is called.

This is not a replacement for ``measure_timing_protocol.py``; for Sparse unfolding the
two must agree within noise (the stage decomposition there is the canonical
one).

Usage:
  .venv/Scripts/python.exe scripts/measure/measure_learned_latency.py \
      --model sparse  --run-dir runs/as_dugnn_v2/run_1 --K 30 --device cpu \
      --out compare/results/latency_learned_sparse_K30_cpu.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch

from cf_mimo.paths import PROJECT_ROOT, resolve_run_arg

from cf_mimo.evaluation import (                      # noqa: E402
    EvalConfig,
    _get_noise_power,
    build_multi_map_test_set,
    load_checkpoint,
    load_dense_graph,
    load_sparse_unfolding,
    make_base_cfg,
    extract_args,
)
from cf_mimo.training import build_topk_batch           # noqa: E402
from cf_mimo.physics import (                          # noqa: E402
    _mask_by_S_B,
    _per_ap_leq_norm_B,
)

LOADERS = {"sparse": load_sparse_unfolding, "dense": load_dense_graph}


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _forward(model, kind, H1, S1, P_max):
    """Run the model and apply the family's historical feasibility convention."""
    if kind in ("sparse", "dense"):
        V = model(H1, S=S1, user_weights=None, return_aux=False)
        return _per_ap_leq_norm_B(_mask_by_S_B(V, S1), P_max)
    raise ValueError(kind)


def summarise(xs):
    xs = sorted(xs)
    n = len(xs)
    return {"n": n,
            "mean_ms": statistics.fmean(xs) * 1e3,
            "std_ms": (statistics.stdev(xs) * 1e3) if n > 1 else 0.0,
            "p50_ms": xs[n // 2] * 1e3,
            "p95_ms": xs[min(n - 1, int(round(0.95 * (n - 1))))] * 1e3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="sparse", choices=list(LOADERS))
    ap.add_argument("--run-dir", type=str, required=True)
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--num-maps", type=int, default=100)
    ap.add_argument("--test-size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--timed", type=int, default=500)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    device = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available())
                          else "cpu")
    torch.set_num_threads(1)

    cfg = EvalConfig(num_maps=args.num_maps, test_size=args.test_size, seed=args.seed)
    cf_ref, H_unscaled, _S = build_multi_map_test_set(cfg, args.K)
    noise = _get_noise_power(cf_ref)
    scale = 1.0 / math.sqrt(noise)

    need = args.warmup + args.timed
    if H_unscaled.shape[0] < need:
        raise SystemExit(f"test set has {H_unscaled.shape[0]} samples, need {need}")

    base_cfg = make_base_cfg(cfg, args.K)
    run_dir = resolve_run_arg(args.run_dir)
    if not any(run_dir.glob("*.pt")):
        cand = run_dir / f"M{base_cfg.M}_K{args.K}"
        if cand.exists():
            run_dir = cand
    model = LOADERS[args.model](run_dir, base_cfg, device)
    if model is None:
        raise SystemExit(f"no checkpoint under {run_dir}")
    model.eval()

    payload, _ = load_checkpoint(run_dir)
    ck_args = extract_args(payload, run_dir)
    P_max = float(getattr(model, "P_max", base_cfg.P_max))

    full = []
    with torch.inference_mode():
        for i in range(need):
            H1 = (H_unscaled[i:i + 1] * scale).to(torch.complex64).to(device)
            t0 = time.perf_counter()
            S1 = build_topk_batch(H_unscaled[i:i + 1], base_cfg).to(
                device=device, dtype=H1.real.dtype)
            _sync(device)
            t_a = time.perf_counter() - t0

            t0 = time.perf_counter()
            V = _forward(model, args.model, H1, S1, P_max)
            _sync(device)
            t_f = time.perf_counter() - t0
            if i >= args.warmup:
                full.append(t_a + t_f)

    out = {
        "model": args.model,
        "run_dir": str(args.run_dir),
        "K": args.K,
        "device": str(device),
        "torch_threads": torch.get_num_threads(),
        "batch_size": 1,
        "warmup_samples": args.warmup,
        "timed_samples": args.timed,
        "full_pipeline": summarise(full),
        "checkpoint_args_subset": {k: ck_args.get(k) for k in ("n_layers", "seed", "steps")},
    }
    s = out["full_pipeline"]
    print(f"[{args.model}] K={args.K} device={device} threads=1  "
          f"full={s['mean_ms']:.4f} ms  p50={s['p50_ms']:.4f}  p95={s['p95_ms']:.4f}")
    if args.out:
        Path(PROJECT_ROOT, args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(PROJECT_ROOT, args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
