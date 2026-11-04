# -*- coding: utf-8 -*-
"""
measure_timing_protocol.py

Protocol-compliant timing harness. Replaces the measurement path in
`scripts/measure/measure_efficiency_table.py` /
`scripts/evaluate/ablation_latency_cpu.py`, whose timing
was audited and found unusable:

  measure_efficiency_table.py : warmup 5, timed 20, batch 64 then DIVIDED by 64,
                                never torch.cuda.synchronize(), random-init
                                weights (no checkpoint load), torch.randn channel
  ablation_latency_cpu.py     : batch 16 (paper never states a Fig. 8 batch)

Without CUDA synchronization, the earlier CUDA timings could measure kernel
launch rather than completed computation. Different batch sizes, synthetic
channels and random weights also prevent a like-for-like latency comparison.

WHAT THIS SCRIPT DOES INSTEAD
-----------------------------
  * batch = 1 (per-sample latency, as reported in the paper)
  * torch.set_num_threads(1); CPU wall clock via time.perf_counter
  * real checkpoint weights, real physical test-set channels and associations
  * warmup and timed-sample counts are explicit and default to the protocol
    values (100 / 1000); they are RECORDED in the output so the paper can state
    them
  * torch.cuda.synchronize() around every timed region when on GPU

COMPONENT DECOMPOSITION
-----------------------
The paper reports a single "inference latency" without saying what it covers.
This script separates the stages so the claim can be made precisely:

  assoc   : AP--UE association (build_topk_batch)
  graph   : message-passing graph construction, measured by wrapping the model's
            own `_select_edge_mask` -- i.e. the graph the model ACTUALLY built,
            not a recomputation that could disagree with it
  net     : the remaining forward/backward-free network computation
            (full - graph, as a residual)
  project : association masking + per-AP power projection
  full    : assoc + graph + net + project, end to end

`graph` is the stage whose frequency the paper's refresh ablation varies, so it
is the one that must be measured rather than inferred.

Usage:
  .venv/Scripts/python.exe scripts/measure/measure_timing_protocol.py \
      --run-dir runs/as_dugnn_v2/run_1 --K 30 --out timing_K30.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch

from cf_mimo.paths import PROJECT_ROOT, resolve_run_arg   # noqa: E402

_ROOT = PROJECT_ROOT

from cf_mimo.evaluation import (                      # noqa: E402
    EvalConfig, build_multi_map_test_set, load_sparse_unfolding, load_dense_graph,
    load_checkpoint, extract_args, make_base_cfg, _get_noise_power,
)
from cf_mimo.training import build_topk_batch           # noqa: E402
from cf_mimo.physics import (          # noqa: E402
    _mask_by_S_B, _per_ap_leq_norm_B,
)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def summarise(xs):
    xs = sorted(xs)
    n = len(xs)
    return {
        "n": n,
        "mean_ms": statistics.fmean(xs) * 1e3,
        "std_ms": (statistics.stdev(xs) * 1e3) if n > 1 else 0.0,
        "p50_ms": xs[n // 2] * 1e3,
        "p95_ms": xs[min(n - 1, int(round(0.95 * (n - 1))))] * 1e3,
        "min_ms": xs[0] * 1e3,
        "max_ms": xs[-1] * 1e3,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=str, required=True)
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--num-maps", type=int, default=100)
    ap.add_argument("--test-size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--timed", type=int, default=1000,
                    help="number of timed SAMPLES (batch=1 => this many forwards)")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--dense", action="store_true",
                    help="load the run-dir as a DenseGraphUnfolding checkpoint")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    device = torch.device(args.device if (
        args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    torch.set_num_threads(1)

    # ---- real test set: physical channels, not torch.randn -----------------
    cfg = EvalConfig(num_maps=args.num_maps, test_size=args.test_size, seed=args.seed)
    cf_ref, H_unscaled, S_cpu = build_multi_map_test_set(cfg, args.K)
    noise = _get_noise_power(cf_ref)
    scale = 1.0 / math.sqrt(noise)

    n_have = H_unscaled.shape[0]
    need = args.warmup + args.timed
    if n_have < need:
        raise SystemExit(
            f"test set has {n_have} samples but {need} are required "
            f"(--warmup {args.warmup} + --timed {args.timed}); "
            f"increase --num-maps/--test-size."
        )

    base_cfg = make_base_cfg(cfg, args.K)
    loader = load_dense_graph if args.dense else load_sparse_unfolding

    # Accept either the run root (runs_x/run_1) or the scenario dir
    # (runs_x/run_1/M50_K30); the checkpoint lives in the latter.
    run_dir = resolve_run_arg(args.run_dir)
    if not any(run_dir.glob("*.pt")):
        cand = run_dir / f"M{base_cfg.M}_K{args.K}"
        if cand.exists():
            run_dir = cand
    model = loader(run_dir, base_cfg, device)
    if model is None:
        raise SystemExit(f"no checkpoint found under {args.run_dir} "
                         f"(also tried {run_dir})")
    model.eval()

    payload, _ = load_checkpoint(run_dir)
    ckpt_args = extract_args(payload, run_dir)
    code_version = (payload or {}).get("code_version") if isinstance(payload, dict) else None

    # ---- wrap the model's OWN graph construction ---------------------------
    graph_times: list[float] = []
    orig_select = getattr(model, "_select_edge_mask", None)
    if orig_select is not None:
        def timed_select(*a, **kw):
            _sync(device)
            t0 = time.perf_counter()
            out = orig_select(*a, **kw)
            _sync(device)
            graph_times.append(time.perf_counter() - t0)
            return out
        model._select_edge_mask = timed_select      # type: ignore[assignment]

    assoc_times: list[float] = []
    net_times: list[float] = []
    proj_times: list[float] = []
    full_times: list[float] = []
    graph_only: list[float] = []

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    with torch.inference_mode():
        for i in range(need):
            H1 = (H_unscaled[i:i + 1] * scale).to(torch.complex64).to(device)

            t0 = time.perf_counter()
            # build_topk_batch takes the UNSCALED CHANNEL, not the association:
            # signature is build_topk_batch(H_unscaled, cfg) -> S. Passing S here
            # raises "selected index k out of range" inside torch.topk.
            S1 = build_topk_batch(H_unscaled[i:i + 1], base_cfg).to(
                device=device, dtype=H1.real.dtype)
            _sync(device)
            t_assoc = time.perf_counter() - t0

            graph_times.clear()
            t0 = time.perf_counter()
            V = model(H1, S=S1, user_weights=None, return_aux=False)
            _sync(device)
            t_fwd = time.perf_counter() - t0
            t_graph = sum(graph_times)

            t0 = time.perf_counter()
            V = _per_ap_leq_norm_B(_mask_by_S_B(V, S1), float(model.P_max))
            _sync(device)
            t_proj = time.perf_counter() - t0

            if i >= args.warmup:
                assoc_times.append(t_assoc)
                graph_only.append(t_graph)
                # residual: forward minus the graph construction measured inside it
                net_times.append(max(t_fwd - t_graph, 0.0))
                proj_times.append(t_proj)
                full_times.append(t_assoc + t_fwd + t_proj)

    peak_alloc = peak_reserved = None
    if device.type == "cuda":
        peak_alloc = torch.cuda.max_memory_allocated(device) / 1024 ** 2
        peak_reserved = torch.cuda.max_memory_reserved(device) / 1024 ** 2

    out = {
        "run_dir": str(args.run_dir),
        "K": args.K,
        "device": str(device),
        "torch_threads": torch.get_num_threads(),
        "batch_size": 1,
        "warmup_samples": args.warmup,
        "timed_samples": args.timed,
        "channel": "physical test set (build_multi_map_test_set), NOT torch.randn",
        "weights": "loaded checkpoint",
        "code_version": code_version,
        "checkpoint_args_subset": {
            k: ckpt_args.get(k) for k in
            ("graph_edge_mode", "graph_C_h_mul", "graph_C_eff_mul",
             "graph_refresh_every", "n_layers", "seed", "steps")
        },
        "association": summarise(assoc_times),
        "graph_construction": summarise(graph_only) if graph_only else None,
        "network_residual": summarise(net_times),
        "power_projection": summarise(proj_times),
        "full_pipeline": summarise(full_times),
        "peak_vram_alloc_mb": peak_alloc,
        "peak_vram_reserved_mb": peak_reserved,
        "n_edges_per_ue": float(getattr(model, "last_edge_stats", {}).get(
            "edges_per_ue", float("nan"))) if getattr(model, "last_edge_stats", None) else None,
    }

    print(f"\n=== timing (K={args.K}, batch=1, threads=1, device={device}) ===")
    for k in ("association", "graph_construction", "network_residual",
              "power_projection", "full_pipeline"):
        s = out[k]
        if s is None:
            print(f"  {k:20s} (not measured)")
            continue
        print(f"  {k:20s} mean {s['mean_ms']:8.4f} ms   "
              f"p50 {s['p50_ms']:8.4f}   p95 {s['p95_ms']:8.4f}   "
              f"std {s['std_ms']:7.4f}")
    if peak_alloc is not None:
        print(f"  peak VRAM: alloc {peak_alloc:.1f} MB, reserved {peak_reserved:.1f} MB")

    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
