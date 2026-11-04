# -*- coding: utf-8 -*-
"""
P3 analysis: the performance--cost tradeoff across edge budget and user load.

Produces the two curves the paper needs, and keeps them clearly separated:

  (a) MAIN curve, RETRAINED -- each point is a model TRAINED at that budget.
      K=30 at C in {8, 16, 24}; K=10 and K=50 endpoints at C=24.
      Only this curve supports "at budget C the method attains X".
      NOTE: the K=30 / C=24 point is the SAME configuration as P1's physics arm,
      so it is read from runs/p1_phys_s* rather than retrained.

  (b) SENSITIVITY curve -- one model, budget overridden at eval time. Produced
      by scripts/evaluate/p3_budget_sweep.py, NOT here. Never mix (a) and (b) in one
      panel without labelling them differently.

Endpoints: dense (complete graph) and serving-only are included so the tradeoff
has both ends anchored.

Latency uses batch=1, one CPU thread, checkpoint weights and physical channels;
warmup and timed counts are recorded in the output. Timing covers model forward
(including graph construction) and masking/power projection, but excludes
association and channel transfer. CUDA is synchronized after these operations.
Timing is skipped if there are fewer samples than warmup + timed.

C=24 for K=10/50 is read from the P3 runs; C=24 for K=30 from P1. If a run is
missing the point is skipped with a warning rather than silently interpolated.

Usage:
  python scripts/evaluate/p3_analyze.py --runs-dir . --out-dir docs/experiments/p3
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

from cf_mimo.paths import PROJECT_ROOT as _ROOT

from cf_mimo.evaluation import (          # noqa: E402
    EvalConfig, build_multi_map_test_set, load_sparse_unfolding, load_dense_graph,
    load_checkpoint, extract_args, wsr_metric, _get_noise_power,
    _prepare_weights, make_base_cfg,
)
from cf_mimo.training import build_topk_batch           # noqa: E402
from cf_mimo.physics import (          # noqa: E402
    _mask_by_S_B, _per_ap_leq_norm_B,
)

AP_LIMIT = 8          # C = c_mul * AP_LIMIT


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


def resolve_scenario(root: Path, tag: str, K: int, M: int) -> Path:
    d = root / tag
    direct = d / f"M{M}_K{K}"
    if direct.exists():
        return direct
    for pat in (f"run_*/M{M}_K{K}", f"**/M{M}_K{K}"):
        c = sorted(d.glob(pat))
        if c:
            return c[-1]
    return direct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=str, default=".")
    ap.add_argument("--out-dir", type=str, default="docs/experiments/p3")
    ap.add_argument("--num-maps", type=int, default=100)
    ap.add_argument("--test-size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--timed", type=int, default=1000)
    ap.add_argument("--skip-timing", action="store_true",
                    help="WSR/edges only; timing is the slow part")
    args = ap.parse_args()

    run_root = Path(args.runs_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # (K, C, tag-pattern, label). K=30/C=24 reuses P1's physics arm -- the SAME
    # configuration, so retraining it would waste 3 runs and risk a code-version
    # difference between the two points of the same curve.
    PLAN = []
    for cmul, C in ((1, 8), (2, 16)):
        for s in args.seeds:
            # TAG USES THE BUDGET C, NOT THE MULTIPLIER cmul. The driver does
            # rd="runs/p3_$tag" with tags c8_k30_s42 / c16_k30_s42, so using
            # cmul here looked for runs/p3_c1_k30_s42 and silently skipped BOTH
            # of the K=30 budget-sweep points -- i.e. the entire reason P3 runs.
            # Caught by a dry run before the campaign finished; the tag must
            # use the historical run directory names.
            PLAN.append((30, C, f"runs/p3_c{C}_k30_s{s}", f"K30_C{C}_s{s}"))
    for s in args.seeds:
        PLAN.append((30, 24, f"runs/p1_phys_s{s}", f"K30_C24_s{s}"))
    for K in (10, 50):
        for s in args.seeds:
            PLAN.append((K, 24, f"runs/p3_k{K}_s{s}", f"K{K}_C24_s{s}"))
    # endpoints
    for s in args.seeds:
        PLAN.append((30, 50, f"runs/p1_dense_s{s}", f"K30_dense_s{s}"))
        PLAN.append((30, 5, f"runs/p1_serv_s{s}", f"K30_serving_s{s}"))

    rows, missing = [], []
    # Per-sample WSR per K, so the P3 record has the same granularity as P1/P2
    # (p1_per_sample_K30.csv / p2_per_sample_K30.csv). Without it the P3 points
    # could only be compared through their means, and a paired per-topology
    # comparison between budgets would be impossible after the fact.
    per_sample = {}
    for K, C, tag, label in PLAN:
        sd = resolve_scenario(run_root, tag, K, 50)
        cfg = EvalConfig(num_maps=args.num_maps, test_size=args.test_size, seed=args.seed)
        if not any(sd.glob("*.pt")):
            missing.append(f"{label} ({sd})")
            continue

        cf_ref, H_unscaled, S_cpu = build_multi_map_test_set(cfg, K)
        B = H_unscaled.shape[0]
        topo_of = np.repeat(np.arange(args.num_maps), args.test_size)
        noise = _get_noise_power(cf_ref)
        scale = 1.0 / math.sqrt(noise)
        H_scaled = (H_unscaled * scale).to(torch.complex64)
        w_metric = _prepare_weights(H_scaled).to(torch.float64)
        S_gpu = S_cpu.to(torch.float32)
        base_cfg = make_base_cfg(cfg, K)
        is_dense = "dense" in tag

        model = (load_dense_graph if is_dense else load_sparse_unfolding)(sd, base_cfg, device)
        if model is None:
            missing.append(f"{label} (load failed)")
            continue

        edges, wsr = [], []
        model.eval()
        with torch.inference_mode():
            for i in range(0, B, 64):
                hb = H_scaled[i:i + 64].to(device)
                sb = S_gpu[i:i + 64].to(device)
                v = model(hb, S=sb, user_weights=None, return_aux=False)
                v = _per_ap_leq_norm_B(_mask_by_S_B(v, sb), float(model.P_max))
                if is_dense:
                    edges.append(torch.full((hb.shape[0], K), float(hb.shape[1])))
                else:
                    em = model.last_edge_mask
                    edges.append(em.sum(dim=1).to("cpu").float())
                wsr.append(wsr_metric(cf_ref, H_unscaled[i:i + 64].to(torch.complex64),
                                      v.to(torch.complex64).cpu(), S_cpu[i:i + 64],
                                      w_metric[i:i + 64], noise).to(torch.float64).cpu())
        E = torch.cat(edges).numpy()
        W = torch.cat(wsr).numpy()
        per_sample.setdefault(K, {})[label] = np.asarray(W, dtype=float)

        lat = None
        if not args.skip_timing and args.warmup + args.timed <= B:
            torch.set_num_threads(1)
            full = []
            with torch.inference_mode():
                for i in range(args.warmup + args.timed):
                    hb = (H_unscaled[i:i + 1] * scale).to(torch.complex64).to(device)
                    sb = build_topk_batch(H_unscaled[i:i + 1], base_cfg).to(
                        device=device, dtype=hb.real.dtype)
                    t0 = time.perf_counter()
                    v = model(hb, S=sb, user_weights=None, return_aux=False)
                    v = _per_ap_leq_norm_B(_mask_by_S_B(v, sb), float(model.P_max))
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    if i >= args.warmup:
                        full.append(time.perf_counter() - t0)
            lat = summarise(full)

        payload, _ = load_checkpoint(sd)
        a = extract_args(payload, sd)
        rows.append({
            "label": label, "K": K, "C": C, "tag": tag,
            "graph_C_h_mul": a.get("graph_C_h_mul"),
            "graph_edge_mode": a.get("graph_edge_mode"),
            "code_version": (payload or {}).get("code_version"),
            "mean_wsr": float(W.mean()),
            "wsr_std_across_samples": float(W.std(ddof=1)),
            "mean_edges_per_ue": float(E.mean()),
            "latency_mean_ms": lat["mean_ms"] if lat else None,
            "latency_p50_ms": lat["p50_ms"] if lat else None,
            "latency_n": lat["n"] if lat else None,
        })
        print(f"  {label:16s} C={C:3d}  edges/UE {E.mean():6.2f}  WSR {W.mean():8.4f}"
              + (f"  lat {lat['mean_ms']:7.3f} ms" if lat else ""))

    if missing:
        print("\n[WARN] missing runs (points skipped, NOT interpolated):")
        for m in missing:
            print(f"   {m}")

    csv_path = out_dir / "p3_tradeoff.csv"
    if rows:
        with csv_path.open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        print(f"\nwrote {csv_path}")
    (out_dir / "p3_tradeoff.json").write_text(
        json.dumps({"rows": rows, "missing": missing,
                    "timing_protocol": {"batch_size": 1, "threads": 1,
                                        "warmup": args.warmup, "timed": args.timed},
                    "curve_type": "MAIN (retrained per budget). The eval-time "
                                  "sensitivity curve comes from p3_budget_sweep.py "
                                  "and must be labelled separately."},
                   indent=2), encoding="utf-8")
    print(f"wrote {out_dir / 'p3_tradeoff.json'}")

    # Per-sample CSVs, one per K because the sample sets differ across K.
    # Column order follows PLAN (budget sweep first, then the endpoints).
    for K, cols in sorted(per_sample.items()):
        labels = list(cols.keys())
        n = max(len(v) for v in cols.values())
        topo = np.repeat(np.arange(args.num_maps), args.test_size)[:n]
        ps_path = out_dir / f"p3_per_sample_K{K}.csv"
        with ps_path.open("w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["sample_idx", "topology_idx"] + labels)
            for i in range(n):
                row = [i, int(topo[i])]
                for lab in labels:
                    v = cols[lab]
                    row.append(f"{v[i]:.6f}" if i < len(v) else "")
                wr.writerow(row)
        print(f"wrote {ps_path}  ({len(labels)} point(s), {n} samples)")
    print("\nThese points are curve type (a): models TRAINED at each budget. "
          "Do not mix with the eval-time sensitivity sweep.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
