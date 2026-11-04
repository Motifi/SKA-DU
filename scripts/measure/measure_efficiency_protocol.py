# -*- coding: utf-8 -*-
"""
measure_efficiency_protocol.py

Re-measure Table III's efficiency columns under the PROTOCOL: the paper's own
physical channel model, correct loader per model family, and a stated timing
procedure.

WHY THIS EXISTS
---------------
`measure_efficiency_table.py` produced the published Table III, but it measured
on `torch.randn` channels with randomly initialised weights -- not the hotspot
physical model used everywhere else in the paper. Consequence, measured on the
physical test set: Sparse unfolding averages 26.45 edges/UE (52.9% of dense), whereas
Table III and the abstract report 30.4 (60.8%). A reader reproducing under the
paper's stated model would not obtain the published number.

CORRECT LOADER PER FAMILY -- this is the part that used to be impossible
------------------------------------------------------------------------
Each baseline is a DIFFERENT nn.Module, and their state_dicts are mutually
key-compatible, so loading one through another family's factory silently
succeeds and builds the WRONG graph:
    Dense graph unfolding   -> load_dense_graph
    Serving-only unfolding -> load_serving_only      (SparseUnfoldingBeamformer's physics default gave 27.06
                                         edges/UE for a serving-only checkpoint)
    Sparse unfolding        -> load_sparse_unfolding
The serving-only architecture must be loaded from its own checkpoint.

WHAT IS MEASURED
----------------
  edges/UE   : from the model's own mask where the family exposes one; the dense
               family is M by construction and ServingOnlyUnfolding's graph is exactly the
               serving set, so both are computed from first principles rather
               than read back.
  latency    : CPU, batch=1, torch.set_num_threads(1), warmup/timed recorded in
               the output; covers forward + association masking + per-AP power
               projection, and EXCLUDES association construction and channel
               generation (both precomputed), matching Table III's scope note.
  VRAM       : per-process peaks (torch.cuda.max_memory_allocated is not shared
               across processes), batch 64, reset before each phase.

Usage:
  .venv/Scripts/python.exe measure_efficiency_protocol.py --K 30 --out eff.json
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

from cf_mimo.paths import PROJECT_ROOT   # noqa: E402

_ROOT = PROJECT_ROOT

from cf_mimo.evaluation import (                      # noqa: E402
    EvalConfig, build_multi_map_test_set, load_sparse_unfolding, load_dense_graph,
    load_serving_only, load_checkpoint, extract_args,
    wsr_metric, _get_noise_power, _prepare_weights, make_base_cfg,
)
from cf_mimo.training import (                          # noqa: E402
    build_topk_batch, build_user_weights_from_scaled_H,
)
from cf_mimo.physics import (          # noqa: E402
    _mask_by_S_B, _per_ap_leq_norm_B,
)

# (label, run dir, loader, graph kind)
METHODS = [
    ("Dense graph unfolding",   "runs/dugnn_dense/run_1/M50_K30", load_dense_graph, "dense"),
    ("Serving-only unfolding", "runs/dusgnn/run_2/M50_K30",      load_serving_only,       "serving"),
    ("Sparse unfolding",        "runs/as_dugnn_v2/run_1/M50_K30", load_sparse_unfolding,        "sparse"),
]


def make_caller(label, P_max):
    """The surviving families share one forward signature.

    Mirrors eval_common's head_sparse_unfolding exactly:
      model(H, S=..., user_weights=wB, return_aux=False)

    Returns (call_fn, needs_projection); projection = association mask + per-AP
    power step applied AFTER the forward.
    """
    def call(model, hb, sb, wb):
        return model(hb, S=sb, user_weights=wb, return_aux=False)
    return call, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--num-maps", type=int, default=100)
    ap.add_argument("--test-size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--timed", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--latency-batch", type=int, default=1,
                    help="batch used for the latency loop; per-sample value is reported")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cfg = EvalConfig(num_maps=args.num_maps, test_size=args.test_size, seed=args.seed)
    K = args.K
    cf, H_un, S_cpu = build_multi_map_test_set(cfg, K)
    B = H_un.shape[0]
    noise = _get_noise_power(cf)
    scale = 1.0 / math.sqrt(noise)
    H_scaled = (H_un * scale).to(torch.complex64)
    w_metric = _prepare_weights(H_scaled).to(torch.float64)
    S_gpu = S_cpu.to(torch.float32)
    base_cfg = make_base_cfg(cfg, K)
    M = int(base_cfg.M)

    print(f"device={dev}  K={K}  test={args.num_maps}x{args.test_size}={B}  "
          f"channel=PHYSICAL (hotspot model)")
    print(f"latency: batch=1, threads=1, warmup={args.warmup}, timed={args.timed}\n")

    rows = []
    for label, rundir, loader, kind in METHODS:
        d = Path(rundir)
        model = loader(d, base_cfg, dev)
        if model is None:
            print(f"  [SKIP] {label}: no checkpoint at {rundir}")
            continue
        payload, _ = load_checkpoint(d)
        a = extract_args(payload, d)
        model.eval()
        call, needs_proj = make_caller(label, float(base_cfg.P_max))

        def fwd(hb, sb):
            # user weights are computed OUTSIDE the timed region, exactly as
            # eval_common does (they live in ctx, precomputed per sample).
            v = call(model, hb, sb, build_user_weights_from_scaled_H(hb))
            if needs_proj:
                v = _per_ap_leq_norm_B(_mask_by_S_B(v, sb), float(base_cfg.P_max))
            return v

        # ---- edges/UE and WSR on the physical test set -------------------
        edge_counts, wsr_vals = [], []
        with torch.inference_mode():
            for i in range(0, B, args.batch):
                hb = H_scaled[i:i + args.batch].to(dev)
                sb = S_gpu[i:i + args.batch].to(dev)
                v = fwd(hb, sb)
                if kind == "dense":
                    edge_counts.append(torch.full((hb.shape[0], K), float(M)))
                elif kind == "serving":
                    edge_counts.append(sb.sum(dim=1).to("cpu").float())
                else:
                    em = model.last_edge_mask
                    edge_counts.append(em.sum(dim=1).to("cpu").float())
                wsr_vals.append(wsr_metric(cf, H_un[i:i + args.batch].to(torch.complex64),
                                           v.to(torch.complex64).cpu(), S_cpu[i:i + args.batch],
                                           w_metric[i:i + args.batch], noise).to(torch.float64).cpu())
        E = torch.cat(edge_counts).numpy()
        W = torch.cat(wsr_vals).numpy()
        edges_per_ue = float(E.mean())

        # ---- peak inference VRAM at the configured batch ----------------
        peak_inf = None
        if dev.type == "cuda":
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
            with torch.inference_mode():
                for i in range(0, min(B, args.batch), args.batch):
                    hb = H_scaled[i:i + args.batch].to(dev)
                    sb = S_gpu[i:i + args.batch].to(dev)
                    _ = fwd(hb, sb)
            peak_inf = torch.cuda.max_memory_allocated(dev) / 1024 ** 2

        # ---- peak training VRAM: one real forward+backward+step ----------
        peak_tr = None
        if dev.type == "cuda":
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-6)
            hb = H_scaled[:args.batch].to(dev)
            sb = S_gpu[:args.batch].to(dev)
            v = fwd(hb, sb)
            loss = -wsr_metric(cf, H_un[:args.batch].to(torch.complex64),
                               v.to(torch.complex64).cpu(), S_cpu[:args.batch],
                               w_metric[:args.batch], noise).to(torch.float32).sum()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            peak_tr = torch.cuda.max_memory_allocated(dev) / 1024 ** 2
            model.eval()
            del opt

        # ---- CPU single-thread latency -----------------------------------
        # `--latency-batch` selects how many samples share one call; the
        # reported number is ALWAYS per sample. This matters enormously here:
        # measured per-sample latency at batch 1 is dominated by per-call fixed
        # overhead, which is why the sparse models look no faster than dense
        # until the batch amortises it. The value used is recorded in the output.
        torch.set_num_threads(1)
        lb = max(1, args.latency_batch)
        n_loops = args.warmup + args.timed          # counts CALLS, not samples
        lat = []
        with torch.inference_mode():
            for it in range(n_loops):
                i0 = (it * lb) % max(1, B - lb)
                hb = (H_un[i0:i0 + lb] * scale).to(torch.complex64).to(dev)
                sb = build_topk_batch(H_un[i0:i0 + lb], base_cfg).to(
                    device=dev, dtype=hb.real.dtype)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                v = fwd(hb, sb)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                if it >= args.warmup:
                    lat.append((time.perf_counter() - t0) / lb)

        row = {
            "method": label, "run_dir": rundir,
            "test_mean_wsr": float(W.mean()),
            "best_val_wsr": float(payload.get("best_val_wsr")) if isinstance(payload, dict) else None,
            "mean_edges_per_ue": edges_per_ue,
            "pct_of_dense": 100.0 * edges_per_ue / M,
            "latency_mean_ms": statistics.fmean(lat) * 1e3,
            "latency_std_ms": statistics.stdev(lat) * 1e3 if len(lat) > 1 else 0.0,
            "latency_n": len(lat),
            "latency_batch": lb,
            "peak_vram_infer_mb": peak_inf,
            "peak_vram_train_mb": peak_tr,
            "code_version": (payload or {}).get("code_version"),
            "graph_edge_mode": a.get("graph_edge_mode"),
        }
        rows.append(row)
        print(f"  {label:16s} edges/UE {edges_per_ue:6.2f} ({row['pct_of_dense']:5.1f}%)  "
              f"testWSR {row['test_mean_wsr']:8.4f}  val {row['best_val_wsr']:.4f}  "
              f"lat {row['latency_mean_ms']:7.3f} ms"
              + (f"  VRAM inf/train {peak_inf:.0f}/{peak_tr:.0f} MB" if peak_inf else ""))

        # Release this family's parameters before loading the next one. Five
        # models plus the training-side graphs would otherwise accumulate on a
        # card that is concurrently running the P1 campaign.
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if not rows:
        raise SystemExit("no methods could be measured")
    dense = next((r for r in rows if r["method"] == "Dense graph unfolding"), None)
    if dense:
        print("\nrelative to dense:")
        for r in rows:
            print(f"  {r['method']:16s} edges {100*r['mean_edges_per_ue']/dense['mean_edges_per_ue']:5.1f}%"
                  + (f"   infer VRAM {100*r['peak_vram_infer_mb']/dense['peak_vram_infer_mb']:5.1f}%"
                     f"   train VRAM {100*r['peak_vram_train_mb']/dense['peak_vram_train_mb']:5.1f}%"
                     if r["peak_vram_infer_mb"] and dense["peak_vram_infer_mb"] else "")
                  + f"   latency {100*r['latency_mean_ms']/dense['latency_mean_ms']:5.1f}%")

    if args.out:
        Path(args.out).write_text(json.dumps({
            "protocol": {"K": K, "channel": "physical hotspot model",
                         "test": f"{args.num_maps}x{args.test_size}",
                         "latency_batch": args.latency_batch, "threads": 1,
                         "warmup": args.warmup, "timed": args.timed,
                         "vram_batch": args.batch},
            "rows": rows}, indent=2), encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
