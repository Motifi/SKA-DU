# -*- coding: utf-8 -*-
"""
measure_p3_cost_protocol.py

The two P3 cost quantities that compare/p3_analyze.py does NOT record:

    graph-construction time  and  peak inference VRAM

p3_analyze.py records edges/UE, WSR and the FULL forward latency. The P3
protocol also requires the graph-construction cost and the memory, and the
paper's central cost claim ("sparsification removes work from message passing
but adds a graph-construction step whose cost does not shrink with the edge
count") is precisely about the split between those two, so they must be
measured rather than argued.

WHERE THE CONFIGURATIONS COME FROM -- and why not a second PLAN list:

    This script reads the (label, K, C, tag) rows from p3_tradeoff.json, i.e.
    from the SAME source p3_analyze.py produced. An earlier defect in this
    project came from two scripts each building run-directory names by hand;
    both were self-consistent and only the seam was wrong, so the failure mode
    was a silent skip. Reading the tags removes the seam entirely.

HOW THE SPLIT IS MEASURED:

    Every module-level reference to `build_graph_batched` and the
    `_select_edge_mask` method are wrapped with a timing shim for the duration
    of the run, so the numbers come from the model's REAL forward pass rather
    than from a re-implementation of it. Reported per sample:

        init_ms           network initialisation (beamformer seeding) -- NOT
                          counted as graph construction
        mask_select_ms    score computation + Top-C selection
        graph_assemble_ms build_graph_batched
        graph_total_ms    mask_select_ms + graph_assemble_ms
        forward_total_ms  full forward + masking + power projection
        graph_share_pct   100 * graph_total_ms / forward_total_ms

    Dense has no selection step by construction, so its mask_select_ms is
    None; its assembly time is still measured from its real forward pass.

Protocol: batch 1, single CPU thread, warmup + timed counts recorded in the
output, identical to the latency column of Table V so the ratio is meaningful.
Peak VRAM is measured at batch 64 on the GPU, matching Table V.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

from cf_mimo.paths import PROJECT_ROOT as _ROOT

from cf_mimo.evaluation import (          # noqa: E402
    EvalConfig, build_multi_map_test_set, load_sparse_unfolding, load_dense_graph,
    make_base_cfg, _get_noise_power,
)
from cf_mimo.physics import (   # noqa: E402
    _mask_by_S_B, _per_ap_leq_norm_B,
)


class Recorder:
    """Accumulated wall time per stage, filled by the timing shims."""

    def __init__(self):
        self.acc = {}

    def add(self, key, dt):
        self.acc[key] = self.acc.get(key, 0.0) + dt

    def reset(self):
        self.acc.clear()


REC = Recorder()


def _timing_wrapper(fn, key):
    def wrapper(*a, **kw):
        t0 = time.perf_counter()
        try:
            return fn(*a, **kw)
        finally:
            REC.add(key, time.perf_counter() - t0)
    wrapper._is_timing_shim = True
    return wrapper


def install_shims():
    """Wrap every module-level reference to build_graph_batched.

    The name is imported into more than one module; each call reaches exactly
    one of them, so patching all references counts each call once.
    """
    targets = []
    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        fn = getattr(mod, "build_graph_batched", None)
        if fn is None or not callable(fn) or getattr(fn, "_is_timing_shim", False):
            continue
        setattr(mod, "build_graph_batched", _timing_wrapper(fn, "graph_assemble"))
        targets.append(name)
    return targets


def install_mask_shim():
    """Wrap SparseUnfoldingBeamformer._select_edge_mask on the class itself."""
    try:
        from cf_mimo.models.ska_du import SparseUnfoldingBeamformer
    except Exception as exc:                      # pragma: no cover
        print(f"[warn] cannot import SparseUnfoldingBeamformer: {exc}")
        return False
    orig = getattr(SparseUnfoldingBeamformer, "_select_edge_mask", None)
    if orig is None or getattr(orig, "_is_timing_shim", False):
        return False
    SparseUnfoldingBeamformer._select_edge_mask = _timing_wrapper(orig, "mask_select")
    return True


def resolve_scenario(root: Path, tag: str, K: int, M: int = 50) -> Path:
    d = root / tag
    direct = d / f"M{M}_K{K}"
    if direct.exists():
        return direct
    for pat in (f"run_*/M{M}_K{K}", f"**/M{M}_K{K}"):
        c = sorted(d.glob(pat))
        if c:
            return c[-1]
    return direct


def summarise(xs):
    xs = sorted(xs)
    n = len(xs)
    return {
        "n": n,
        "mean_ms": statistics.fmean(xs) * 1e3,
        "std_ms": (statistics.stdev(xs) * 1e3) if n > 1 else 0.0,
        "p50_ms": xs[n // 2] * 1e3,
        "p95_ms": xs[min(n - 1, int(round(0.95 * (n - 1))))] * 1e3,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=str, default=".")
    ap.add_argument("--tradeoff-json", type=str, required=True,
                    help="p3_tradeoff.json -- the single source of truth for tags")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--num-maps", type=int, default=100)
    ap.add_argument("--test-size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--timed", type=int, default=1000)
    ap.add_argument("--vram-batch", type=int, default=64)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    root = Path(args.runs_dir).resolve()
    trade = json.loads(Path(args.tradeoff_json).read_text())
    rows_in = trade.get("rows", [])
    if not rows_in:
        raise SystemExit(f"no rows in {args.tradeoff_json}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"device={device}  rows={len(rows_in)}  "
          f"protocol: warmup={args.warmup} timed={args.timed} threads=1 batch=1")
    print(f"tags taken from {args.tradeoff_json} (no second PLAN list)")

    modules = install_shims()
    mask_ok = install_mask_shim()
    print(f"timing shims installed: build_graph_batched in {len(modules)} module(s), "
          f"_select_edge_mask={'yes' if mask_ok else 'not available'}")

    out_rows = []
    cache = {}
    for r in rows_in:
        K, C, label, tag = int(r["K"]), int(r["C"]), r["label"], r["tag"]
        sd = resolve_scenario(root, tag, K)
        if not any(sd.glob("*.pt")):
            print(f"[skip] {label}: no checkpoint under {sd}")
            continue
        is_dense = "dense" in tag

        if K not in cache:
            cfg = EvalConfig(num_maps=args.num_maps, test_size=args.test_size,
                             seed=args.seed)
            cf_ref, H_unscaled, S_cpu = build_multi_map_test_set(cfg, K)
            cache[K] = (cf_ref, H_unscaled, S_cpu,
                        make_base_cfg(cfg, K), _get_noise_power(cf_ref))
        cf_ref, H_unscaled, S_cpu, base_cfg, noise = cache[K]
        scale = 1.0 / (noise ** 0.5)
        B = H_unscaled.shape[0]

        model = (load_dense_graph if is_dense else load_sparse_unfolding)(sd, base_cfg, device)
        if model is None:
            print(f"[skip] {label}: load failed")
            continue
        model.eval()

        # ---------- graph-construction / forward timing (CPU, 1 thread) ----
        timed = []
        torch.set_num_threads(1)
        cpu_model = model.to("cpu")
        with torch.inference_mode():
            for i in range(args.warmup + args.timed):
                hb = (H_unscaled[i:i + 1] * scale).to(torch.complex64)
                sb = S_cpu[i:i + 1].to(torch.float32)
                REC.reset()
                t0 = time.perf_counter()
                v = cpu_model(hb, S=sb, user_weights=None, return_aux=False)
                v = _per_ap_leq_norm_B(_mask_by_S_B(v, sb), float(cpu_model.P_max))
                dt = time.perf_counter() - t0
                if i >= args.warmup:
                    timed.append((dt, dict(REC.acc)))
        fwd = summarise([t[0] for t in timed])
        def acc(key):
            return [t[1].get(key, 0.0) for t in timed]
        mask_s = summarise(acc("mask_select")) if mask_ok else None
        asm_s = summarise(acc("graph_assemble"))
        graph_ms = (mask_s["mean_ms"] if mask_s else 0.0) + asm_s["mean_ms"]
        if is_dense:
            mask_s = None

        # ---------- peak inference VRAM at batch 64 (GPU) ------------------
        peak = None
        if device.type == "cuda":
            model.to(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            with torch.inference_mode():
                for i in range(0, B, args.vram_batch):
                    hb = (H_unscaled[i:i + args.vram_batch] * scale).to(
                        torch.complex64).to(device)
                    sb = S_cpu[i:i + args.vram_batch].to(
                        device=device, dtype=torch.float32)
                    v = model(hb, S=sb, user_weights=None, return_aux=False)
                    v = _per_ap_leq_norm_B(_mask_by_S_B(v, sb), float(model.P_max))
            peak = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

        row = {
            "label": label, "K": K, "C": C, "tag": tag, "run_dir": str(sd),
            "is_dense": is_dense,
            "code_version": r.get("code_version"),
            "mean_edges_per_ue": r.get("mean_edges_per_ue"),
            "peak_infer_vram_mb": peak,
            "init_ms": None,
            "mask_select_ms": mask_s["mean_ms"] if mask_s else None,
            "graph_assemble_ms": asm_s["mean_ms"],
            "graph_total_ms": graph_ms,
            "forward_total_ms": fwd["mean_ms"],
            "graph_share_pct": (100.0 * graph_ms / fwd["mean_ms"]) if fwd["mean_ms"] else None,
            "n_timed": fwd["n"],
        }
        out_rows.append(row)
        print(f"  {label:16s} edges {row['mean_edges_per_ue'] or float('nan'):6.2f}"
              f"  mask {row['mask_select_ms'] if row['mask_select_ms'] is None else round(row['mask_select_ms'], 3)}"
              f"  asm {asm_s['mean_ms']:6.3f}  graph {graph_ms:7.3f} ms"
              f"  fwd {fwd['mean_ms']:7.3f} ms  share {row['graph_share_pct']:5.1f}%"
              f"  VRAM {None if peak is None else round(peak)} MB")

    payload = {
        "protocol": {
            "batch_size": 1, "threads": 1,
            "warmup": args.warmup, "timed": args.timed,
            "vram_batch": args.vram_batch,
            "timed_stages": ["graph construction (score+topC+assemble)",
                             "full forward + masking + power projection"],
            "note": "graph construction is timed from the model's real forward "
                    "pass via timing shims, not from a re-implementation",
        },
        "source_tradeoff_json": args.tradeoff_json,
        "rows": out_rows,
    }
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {outp}")

    if out_rows:
        g = [r for r in out_rows if not r["is_dense"]]
        if g:
            print("\nsparse arms: graph construction is "
                  f"{min(r['graph_share_pct'] for r in g):.1f}-"
                  f"{max(r['graph_share_pct'] for r in g):.1f}% of the forward pass")


if __name__ == "__main__":
    main()
