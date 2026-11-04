# -*- coding: utf-8 -*-
"""
P1 analysis: does the PHYSICS edge-selection rule beat an equal-edge-count
RANDOM control, once both are given the same per-UE edge budget?

Four arms under the same test protocol:
  1. serving  -- service edges only (serving-only endpoint)
  2. random   -- all service edges + a uniform draw of non-serving edges,
                 matched PER SAMPLE and PER UE to the number the physics rule kept
  3. physics  -- the joint rule: TopC_h(|h|^2) u TopC_eff(interference) u S
  4. dense    -- the complete AP--UE graph

The competing explanation this script exists to kill is:
    "the gain is just from having MORE edges, not from choosing the RIGHT ones."

Statistics (fixed before seeing any result):
  1. aggregate fading WITHIN a topology first;
  2. bootstrap by resampling TOPOLOGIES (the independent unit);
  3. graph-seed repeats are NOT independent channel samples -- they are
     averaged within (checkpoint, sample) BEFORE any comparison;
  4. training-seed spread is reported SEPARATELY from the bootstrap interval.

Usage:
  python scripts/evaluate/p1_analyze.py --runs-dir . --out-dir docs/experiments/p1 --K 30
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from cf_mimo.paths import PROJECT_ROOT as _ROOT

from cf_mimo.evaluation import (          # noqa: E402
    EvalConfig, build_multi_map_test_set, load_sparse_unfolding, load_dense_graph,
    load_checkpoint, extract_args, wsr_metric, _get_noise_power,
    _prepare_weights, make_base_cfg,
)
from cf_mimo.physics import (   # noqa: E402
    _mask_by_S_B, _per_ap_leq_norm_B,
)

ARMS = ["serving", "random", "physics", "dense"]

# Default run-dir patterns. {seed} is the TRAINING seed.
DEFAULT_TAGS = {
    "serving": "runs/p1_serv_s{seed}",
    "random":  "runs/p1_rand_s{seed}",
    "physics": "runs/p1_phys_s{seed}",
    "dense":   "runs/p1_dense_s{seed}",
}


def infer_with_edges(model, H_scaled, S_gpu, device, batch=64, graph_seed=None,
                     is_dense=False):
    """Batched inference.

    Returns (V [B,M,N,K] on CPU, edges_per_ue [B,K] on CPU).

    edges_per_ue comes from the model's own `last_edge_mask`, so the REPORTED
    edge count is the graph the model actually used, not a recomputation that
    could silently disagree with it. For the dense arm every AP is connected,
    so the count is M by construction.
    """
    if graph_seed is not None and hasattr(model, "graph_random_seed"):
        # The sparse model re-seeds its graph generator on every forward pass in eval
        # mode, so setting the attribute fully determines the
        # graph for that pass. Graph-seed repeats are averaged per sample.
        model.graph_random_seed = int(graph_seed)

    outs, edges = [], []
    model.eval()
    with torch.inference_mode():
        for i in range(0, H_scaled.shape[0], batch):
            hb = H_scaled[i:i + batch].to(device)
            sb = S_gpu[i:i + batch].to(device)
            v = model(hb, S=sb, user_weights=None, return_aux=False)
            v = _per_ap_leq_norm_B(_mask_by_S_B(v, sb), float(model.P_max))
            outs.append(v.to("cpu"))

            if is_dense:
                b = hb.shape[0]
                edges.append(torch.full((b, hb.shape[3]), float(hb.shape[1])))
            else:
                em = getattr(model, "last_edge_mask", None)
                if em is None:
                    raise RuntimeError(
                        f"{type(model).__name__} did not set last_edge_mask; "
                        "cannot report actual edges/UE for this arm."
                    )
                edges.append(em.sum(dim=1).to("cpu").float())   # [b, K]

    return torch.cat(outs, dim=0), torch.cat(edges, dim=0)


def resolve_arm_dir(run_root: Path, tag: str, K: int, M: int) -> Path:
    """resolve_run_root auto-increments to <tag>/run_N, so accept both layouts."""
    tag_dir = run_root / tag
    direct = tag_dir / f"M{M}_K{K}"
    if direct.exists():
        return direct
    cands = sorted(tag_dir.glob(f"run_*/M{M}_K{K}"))
    if cands:
        return cands[-1]
    any_c = sorted(tag_dir.glob(f"**/M{M}_K{K}"))
    if any_c:
        return any_c[-1]
    return direct


def topo_bootstrap(t_delta: np.ndarray, boot: int, rng: np.random.Generator):
    """Percentile bootstrap over topologies."""
    n = t_delta.shape[0]
    idx = rng.integers(0, n, size=(boot, n))
    draws = t_delta[idx].mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi), float(draws.std(ddof=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=str, default=".")
    ap.add_argument("--out-dir", type=str, default="docs/experiments/p1")
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--num-maps", type=int, default=100)
    ap.add_argument("--test-size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44],
                    help="training seeds; every arm must exist for each")
    ap.add_argument("--graph-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                    help="fixed graph seeds for the random arm (all are reported)")
    ap.add_argument("--arms", type=str, nargs="+", default=ARMS,
                    choices=ARMS, help="subset of arms to evaluate")
    ap.add_argument("--tag", type=str, action="append", default=[],
                    metavar="ARM=PATTERN", help="override a run-dir pattern")
    args = ap.parse_args()

    tags = dict(DEFAULT_TAGS)
    for spec in args.tag:
        arm, _, pat = spec.partition("=")
        if arm not in ARMS or not pat:
            raise SystemExit(f"bad --tag {spec!r}; expected ARM=PATTERN with ARM in {ARMS}")
        tags[arm] = pat

    run_root = Path(args.runs_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cfg = EvalConfig(num_maps=args.num_maps, test_size=args.test_size, seed=args.seed)
    K = args.K

    print(f"device={device}  K={K}  test = {args.num_maps} topologies x {args.test_size} fades")
    print(f"training seeds = {args.seeds}")
    print(f"random arm graph seeds = {args.graph_seeds}")

    cf_ref, H_unscaled, S_cpu = build_multi_map_test_set(cfg, K)
    B = H_unscaled.shape[0]
    real_noise = _get_noise_power(cf_ref)
    scale = 1.0 / math.sqrt(real_noise)
    H_scaled = (H_unscaled * scale).to(torch.complex64)
    w_metric = _prepare_weights(H_scaled).to(torch.float64)
    S_gpu = S_cpu.to(torch.float32)
    print(f"test set: B={B} samples, noise={real_noise:.3e}")

    topo_of = np.repeat(np.arange(args.num_maps), args.test_size)
    base_cfg = make_base_cfg(cfg, K)

    # results[arm][seed] = {"wsr": [B], "edges": [B,K] (graph-seed averaged)}
    results: dict[str, dict[int, dict]] = {}
    meta: dict[str, dict] = {}
    missing: list[str] = []

    for arm in args.arms:
        results[arm] = {}
        is_dense = (arm == "dense")
        for seed in args.seeds:
            tag = tags[arm].format(seed=seed)
            run_dir = resolve_arm_dir(run_root, tag, K, cfg.M)
            loader = load_dense_graph if is_dense else load_sparse_unfolding
            model = loader(run_dir, base_cfg, device)
            if model is None:
                print(f"[SKIP] {arm} seed={seed}: no checkpoint under {run_dir}")
                missing.append(f"{arm}/s{seed}")
                continue

            if arm == "random":
                wsr_per_gs, edge_per_gs = [], []
                for gs in args.graph_seeds:
                    V, E = infer_with_edges(model, H_scaled, S_gpu, device,
                                            graph_seed=gs)
                    w = wsr_metric(cf_ref, H_unscaled.to(torch.complex64),
                                   V.to(torch.complex64), S_cpu, w_metric,
                                   real_noise).to(torch.float64).cpu().numpy()
                    wsr_per_gs.append(w)
                    edge_per_gs.append(E.numpy())
                    print(f"    {arm} s{seed} gseed={gs}: mean WSR {w.mean():8.4f}  "
                          f"edges/UE {E.mean().item():5.2f}")
                # graph seeds are NOT independent samples: average them within
                # (checkpoint, sample) before any comparison.
                w = np.mean(wsr_per_gs, axis=0)
                E = np.mean(edge_per_gs, axis=0)
                gs_spread = float(np.std([x.mean() for x in wsr_per_gs], ddof=1)) \
                    if len(wsr_per_gs) > 1 else 0.0
                meta.setdefault("graph_seed_spread", {})[f"s{seed}"] = {
                    "per_graph_seed_mean_wsr": [float(x.mean()) for x in wsr_per_gs],
                    "std_across_graph_seeds": gs_spread,
                }
            else:
                V, E = infer_with_edges(model, H_scaled, S_gpu, device,
                                        is_dense=is_dense)
                w = wsr_metric(cf_ref, H_unscaled.to(torch.complex64),
                               V.to(torch.complex64), S_cpu, w_metric,
                               real_noise).to(torch.float64).cpu().numpy()
                E = E.numpy()

            results[arm][seed] = {"wsr": w, "edges": E}
            payload, _sd = load_checkpoint(run_dir)
            a = extract_args(payload, run_dir)
            meta.setdefault("per_run", {})[f"{arm}/s{seed}"] = {
                "run_dir": str(run_dir),
                "graph_edge_mode": a.get("graph_edge_mode", "physics"),
                "graph_random_seed": a.get("graph_random_seed"),
                "graph_C_h_mul": a.get("graph_C_h_mul"),
                "graph_single_score": a.get("graph_single_score"),
                "train_seed": a.get("seed"),
                "code_version": (payload or {}).get("code_version"),
                "best_val_wsr": float(payload.get("best_val_wsr", float("nan")))
                if isinstance(payload, dict) else float("nan"),
                "mean_wsr": float(w.mean()),
                "mean_edges_per_ue": float(E.mean()),
            }
            print(f"  {arm:8s} s{seed}: mean WSR {w.mean():8.4f}   "
                  f"edges/UE {E.mean():5.2f}   (val {meta['per_run'][f'{arm}/s{seed}']['best_val_wsr']:.4f})")

    # ---- per-sample CSV (graph-seed averaged) ---------------------------
    csv_path = out_dir / f"p1_per_sample_K{K}.csv"
    cols = [f"{arm}_s{seed}" for arm in args.arms for seed in args.seeds
            if seed in results.get(arm, {})]
    with csv_path.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["sample_idx", "topology_idx"] + cols)
        for i in range(B):
            row = [i, int(topo_of[i])]
            for arm in args.arms:
                for seed in args.seeds:
                    if seed in results.get(arm, {}):
                        row.append(f"{results[arm][seed]['wsr'][i]:.6f}")
            wr.writerow(row)
    print(f"\nwrote {csv_path}")

    # ---- per-sample edge counts ----------------------------------------
    edge_csv = out_dir / f"p1_edges_per_ue_K{K}.csv"
    with edge_csv.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["sample_idx", "topology_idx"] + cols)
        for i in range(B):
            row = [i, int(topo_of[i])]
            for arm in args.arms:
                for seed in args.seeds:
                    if seed in results.get(arm, {}):
                        row.append(f"{results[arm][seed]['edges'][i].mean():.4f}")
            wr.writerow(row)
    print(f"wrote {edge_csv}")

    # ---- paired comparisons --------------------------------------------
    def per_seed_mean(arm):
        return {s: results[arm][s]["wsr"].mean() for s in results.get(arm, {})}

    def topo_means(x):
        return np.array([x[topo_of == t].mean() for t in range(args.num_maps)])

    summary = {
        "K": K, "num_topologies": args.num_maps, "test_size": args.test_size,
        "boot": args.boot, "training_seeds": args.seeds,
        "random_graph_seeds": args.graph_seeds,
        "arms_present": [a for a in args.arms if results.get(a)],
        "arms_missing": missing,
        "per_run": meta.get("per_run", {}),
        "graph_seed_spread": meta.get("graph_seed_spread", {}),
        "pairs": [],
    }

    rng = np.random.default_rng(12345)
    PRIMARY = ("physics", "random")
    COMPARISONS = [("physics", "random"), ("physics", "serving"),
                   ("physics", "dense"), ("random", "serving")]

    for hi, lo in COMPARISONS:
        if not results.get(hi) or not results.get(lo):
            continue
        common = sorted(set(results[hi]) & set(results[lo]))
        if not common:
            continue
        # average each arm over training seeds first, then compare paired
        a = np.mean([results[hi][s]["wsr"] for s in common], axis=0)
        b = np.mean([results[lo][s]["wsr"] for s in common], axis=0)
        ea = np.mean([results[hi][s]["edges"] for s in common], axis=0).mean()
        eb = np.mean([results[lo][s]["edges"] for s in common], axis=0).mean()

        d = a - b
        t_d = topo_means(a) - topo_means(b)
        lo_ci, hi_ci, boot_sd = topo_bootstrap(t_d, args.boot, rng)

        pair = {
            "high": hi, "low": lo, "training_seeds": common,
            "high_mean": float(a.mean()), "low_mean": float(b.mean()),
            "high_edges_per_ue": float(ea), "low_edges_per_ue": float(eb),
            "paired_delta": float(d.mean()),
            "paired_delta_pct": float((d / np.abs(b) * 100.0).mean()),
            "delta_ci95": [lo_ci, hi_ci],
            "bootstrap_sd": boot_sd,
            "delta_std_across_samples": float(d.std(ddof=1)),
            "topology_delta_mean": float(t_d.mean()),
            "topology_delta_std": float(t_d.std(ddof=1)),
        }
        # per-training-seed deltas: run-to-run consistency, reported separately
        pair["per_training_seed"] = {
            f"s{s}": float((results[hi][s]["wsr"] - results[lo][s]["wsr"]).mean())
            for s in common
        }
        summary["pairs"].append(pair)

        star = "  <-- PRIMARY" if (hi, lo) == PRIMARY else ""
        print(f"\n{hi} vs {lo}{star}")
        print(f"  {hi:8s} = {pair['high_mean']:8.4f}  ({ea:5.2f} edges/UE)")
        print(f"  {lo:8s} = {pair['low_mean']:8.4f}  ({eb:5.2f} edges/UE)")
        print(f"  paired delta = {pair['paired_delta']:+.4f} bps/Hz "
              f"({pair['paired_delta_pct']:+.3f} %)")
        print(f"  topology bootstrap 95% CI = [{lo_ci:+.4f}, {hi_ci:+.4f}]")
        print(f"  per training seed deltas = "
              f"{ {k: round(v, 4) for k, v in pair['per_training_seed'].items()} }")

    # ---- training-seed spread (separate from the bootstrap) --------------
    for arm in args.arms:
        if not results.get(arm):
            continue
        vals = [results[arm][s]["wsr"].mean() for s in sorted(results[arm])]
        summary.setdefault("seed_spread", {})[arm] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "values": [float(v) for v in vals],
            "mean_edges_per_ue": float(
                np.mean([results[arm][s]["edges"].mean() for s in sorted(results[arm])])
            ),
        }
        print(f"\n{arm:8s} training-seed spread: {np.mean(vals):8.4f} "
              f"+- {np.std(vals, ddof=1) if len(vals) > 1 else 0.0:.4f}  "
              f"{[round(v, 4) for v in vals]}")

    with (out_dir / f"p1_summary_K{K}.json").open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {out_dir / f'p1_summary_K{K}.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
