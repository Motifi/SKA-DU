# -*- coding: utf-8 -*-
"""
P2 analysis: is the JOINT edge-selection rule better than either single-score
rule, at a MATCHED edge budget?

Arms (all at b_k = --graph_single_budget = 24 non-serving edges per UE):
  channel       : Top-b_k by |h_{m,k}|^2
  interference  : Top-b_k by sum_{i!=k} |h_{m,k}^H v_{m,i}|^2
  joint-matched : exactly b_k, ranked by the BETTER of the two ranks
                  (graph_edge_mode=physics_joint_matched)

WHY THIS IS NOT THE SAME COMPARISON AS P2's ORIGINAL JOINT ARM
-------------------------------------------------------------
`graph_edge_mode=physics_single_budget` returns the UNION of two Top-b_k
rankings, so it keeps between b_k and 2*b_k non-serving edges (measured mean
29.6 vs the single arms' exact 24). Comparing it against the single-score arms
would let the joint rule win merely by keeping more edges -- the exact confound
P2 exists to remove. This script therefore uses the budget-matched arm and
ASSERTS the matching rather than trusting it.

THE MATCHING ASSERTION IS THE POINT
-----------------------------------
Every arm must place exactly `b_k` non-serving edges on EVERY (sample, UE).
If that fails, the comparison is void, and this script says so loudly instead
of producing a number that looks fine. verify_p2_budget_matching.py checks the
same property at mask level; this checks it on the real trained checkpoints and
the real test set.

Statistics: aggregate fading within topology, bootstrap over TOPOLOGIES, and
report the training-seed spread separately -- same protocol as P1.

Usage:
  python scripts/evaluate/p2_analyze.py --runs-dir . --out-dir docs/experiments/p2 --K 30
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
    EvalConfig, build_multi_map_test_set, load_sparse_unfolding, load_checkpoint,
    extract_args, wsr_metric, _get_noise_power, _prepare_weights, make_base_cfg,
)
from cf_mimo.physics import (   # noqa: E402
    _mask_by_S_B, _per_ap_leq_norm_B,
)

ARMS = ["channel", "interference", "joint_matched"]
# Historical P2 runs use these tags (for example chan_s42 -> runs/p2_chan_s42).
DEFAULT_TAGS = {
    "channel":       "runs/p2_chan_s{seed}",
    "interference":  "runs/p2_if_s{seed}",
    "joint_matched": "runs/p2_joint_s{seed}",
}
PRETTY = {
    "channel": "Channel only",
    "interference": "Interference only",
    "joint_matched": "Joint (budget-matched)",
}


def infer_with_edges(model, H_scaled, S_gpu, device, batch=64):
    """Batched inference; returns (V, non-serving edges per UE [B,K]).

    The edge count comes from the model's OWN `last_edge_mask`, and the serving
    set is subtracted, so this is the number of NON-SERVING edges the model
    actually used -- the quantity the fairness assertion is about.
    """
    outs, nonserv = [], []
    model.eval()
    with torch.inference_mode():
        for i in range(0, H_scaled.shape[0], batch):
            hb = H_scaled[i:i + batch].to(device)
            sb = S_gpu[i:i + batch].to(device)
            v = model(hb, S=sb, user_weights=None, return_aux=False)
            v = _per_ap_leq_norm_B(_mask_by_S_B(v, sb), float(model.P_max))
            outs.append(v.to("cpu"))
            em = model.last_edge_mask
            serving = sb.bool()
            nonserv.append((em & ~serving).sum(dim=1).to("cpu").float())
    return torch.cat(outs, dim=0), torch.cat(nonserv, dim=0)


def resolve_arm_dir(run_root: Path, tag: str, K: int, M: int) -> Path:
    tag_dir = run_root / tag
    direct = tag_dir / f"M{M}_K{K}"
    if direct.exists():
        return direct
    for pat in (f"run_*/M{M}_K{K}", f"**/M{M}_K{K}"):
        cands = sorted(tag_dir.glob(pat))
        if cands:
            return cands[-1]
    return direct


def topo_bootstrap(t_delta, boot, rng):
    n = t_delta.shape[0]
    draws = t_delta[rng.integers(0, n, size=(boot, n))].mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi), float(draws.std(ddof=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=str, default=".")
    ap.add_argument("--out-dir", type=str, default="docs/experiments/p2")
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--num-maps", type=int, default=100)
    ap.add_argument("--test-size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--expect-budget", type=int, default=24,
                    help="non-serving edges per UE every arm must place")
    ap.add_argument("--tag", type=str, action="append", default=[],
                    metavar="ARM=PATTERN")
    args = ap.parse_args()

    tags = dict(DEFAULT_TAGS)
    for spec in args.tag:
        arm, _, pat = spec.partition("=")
        if arm not in ARMS or not pat:
            raise SystemExit(f"bad --tag {spec!r}; expected ARM=PATTERN, ARM in {ARMS}")
        tags[arm] = pat

    run_root = Path(args.runs_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cfg = EvalConfig(num_maps=args.num_maps, test_size=args.test_size, seed=args.seed)
    K = args.K
    print(f"device={device}  K={K}  budget b_k={args.expect_budget} non-serving edges/UE")
    print(f"test = {args.num_maps} topologies x {args.test_size} fades; seeds={args.seeds}")

    cf_ref, H_unscaled, S_cpu = build_multi_map_test_set(cfg, K)
    B = H_unscaled.shape[0]
    noise = _get_noise_power(cf_ref)
    scale = 1.0 / math.sqrt(noise)
    H_scaled = (H_unscaled * scale).to(torch.complex64)
    w_metric = _prepare_weights(H_scaled).to(torch.float64)
    S_gpu = S_cpu.to(torch.float32)
    topo_of = np.repeat(np.arange(args.num_maps), args.test_size)
    base_cfg = make_base_cfg(cfg, K)

    results, meta, missing = {}, {}, []
    for arm in ARMS:
        results[arm] = {}
        for seed in args.seeds:
            tag = tags[arm].format(seed=seed)
            run_dir = resolve_arm_dir(run_root, tag, K, cfg.M)
            model = load_sparse_unfolding(run_dir, base_cfg, device)
            if model is None:
                print(f"[SKIP] {arm} seed={seed}: no checkpoint under {run_dir}")
                missing.append(f"{arm}/s{seed}")
                continue
            V, E = infer_with_edges(model, H_scaled, S_gpu, device)
            w = wsr_metric(cf_ref, H_unscaled.to(torch.complex64),
                           V.to(torch.complex64), S_cpu, w_metric,
                           noise).to(torch.float64).cpu().numpy()
            results[arm][seed] = {"wsr": w, "nonserv": E.numpy()}
            payload, _ = load_checkpoint(run_dir)
            a = extract_args(payload, run_dir)
            meta[f"{arm}/s{seed}"] = {
                "run_dir": str(run_dir),
                "graph_edge_mode": a.get("graph_edge_mode"),
                "graph_single_score": a.get("graph_single_score"),
                "graph_single_budget": a.get("graph_single_budget"),
                "train_seed": a.get("seed"),
                "code_version": (payload or {}).get("code_version"),
                "mean_wsr": float(w.mean()),
                "mean_nonserving_per_ue": float(E.mean()),
                "min_nonserving_per_ue": float(E.min()),
                "max_nonserving_per_ue": float(E.max()),
            }
            print(f"  {arm:14s} s{seed}: WSR {w.mean():8.4f}  "
                  f"non-serv/UE min={E.min().item():.0f} mean={E.mean().item():.2f} "
                  f"max={E.max().item():.0f}")

    # ---------------- THE FAIRNESS ASSERTION ------------------------------
    # Without this the whole comparison is worthless: if the joint arm kept more
    # edges, any WSR advantage is explained by edge count, not by the rule.
    print("\n=== budget-matching assertion ===")
    violations = []
    for arm in ARMS:
        for seed in sorted(results.get(arm, {})):
            E = results[arm][seed]["nonserv"]
            if not bool((E == args.expect_budget).all()):
                violations.append(
                    f"{arm}/s{seed}: non-serving/UE ranges "
                    f"[{E.min():.0f}, {E.max():.0f}], expected exactly {args.expect_budget}"
                )
    if violations:
        print("  *** BUDGET MISMATCH -- the P2 comparison is NOT fair ***")
        for v in violations:
            print(f"    {v}")
    else:
        n_checked = sum(len(results[a]) for a in ARMS)
        print(f"  [PASS] all {n_checked} checkpoints place exactly "
              f"{args.expect_budget} non-serving edges per (sample, UE)")

    summary = {"K": K, "expect_budget": args.expect_budget,
               "num_topologies": args.num_maps, "test_size": args.test_size,
               "boot": args.boot, "training_seeds": args.seeds,
               "arms_missing": missing, "per_run": meta,
               "budget_violations": violations, "pairs": []}

    if missing:
        print(f"\n[WARN] missing runs: {missing}")

    # ---------------- per-sample CSV --------------------------------------
    cols = [f"{a}_s{s}" for a in ARMS for s in args.seeds if s in results.get(a, {})]
    csv_path = out_dir / f"p2_per_sample_K{K}.csv"
    with csv_path.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["sample_idx", "topology_idx"] + cols)
        for i in range(B):
            row = [i, int(topo_of[i])]
            for a in ARMS:
                for s in args.seeds:
                    if s in results.get(a, {}):
                        row.append(f"{results[a][s]['wsr'][i]:.6f}")
            wr.writerow(row)
    print(f"\nwrote {csv_path}")

    # ---------------- paired comparisons ----------------------------------
    rng = np.random.default_rng(12345)

    def topo_means(x):
        return np.array([x[topo_of == t].mean() for t in range(args.num_maps)])

    for hi, lo in (("joint_matched", "channel"),
                   ("joint_matched", "interference"),
                   ("channel", "interference")):
        common = sorted(set(results.get(hi, {})) & set(results.get(lo, {})))
        if not common:
            continue
        a = np.mean([results[hi][s]["wsr"] for s in common], axis=0)
        b = np.mean([results[lo][s]["wsr"] for s in common], axis=0)
        ea = np.mean([results[hi][s]["nonserv"].mean() for s in common])
        eb = np.mean([results[lo][s]["nonserv"].mean() for s in common])
        d = a - b
        t_d = topo_means(a) - topo_means(b)
        lo_ci, hi_ci, sd = topo_bootstrap(t_d, args.boot, rng)
        pair = {
            "high": hi, "low": lo, "training_seeds": common,
            "high_mean": float(a.mean()), "low_mean": float(b.mean()),
            "high_nonserv_per_ue": float(ea), "low_nonserv_per_ue": float(eb),
            "paired_delta": float(d.mean()),
            "paired_delta_pct": float((d / np.abs(b) * 100.0).mean()),
            "delta_ci95": [lo_ci, hi_ci], "bootstrap_sd": sd,
            "topology_delta_std": float(t_d.std(ddof=1)),
            "per_training_seed": {
                f"s{s}": float((results[hi][s]["wsr"] - results[lo][s]["wsr"]).mean())
                for s in common},
        }
        summary["pairs"].append(pair)
        print(f"\n{PRETTY[hi]} vs {PRETTY[lo]}")
        print(f"  {hi:14s} = {pair['high_mean']:8.4f}  ({ea:5.2f} non-serv/UE)")
        print(f"  {lo:14s} = {pair['low_mean']:8.4f}  ({eb:5.2f} non-serv/UE)")
        print(f"  paired delta = {pair['paired_delta']:+.4f} bps/Hz "
              f"({pair['paired_delta_pct']:+.3f} %)")
        print(f"  topology bootstrap 95% CI = [{lo_ci:+.4f}, {hi_ci:+.4f}]")
        print(f"  per training seed = "
              f"{ {k: round(v, 4) for k, v in pair['per_training_seed'].items()} }")

    for arm in ARMS:
        if not results.get(arm):
            continue
        vals = [results[arm][s]["wsr"].mean() for s in sorted(results[arm])]
        summary.setdefault("seed_spread", {})[arm] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "values": [float(v) for v in vals],
        }
        print(f"\n{PRETTY[arm]:26s} seed spread: {np.mean(vals):8.4f} "
              f"+- {np.std(vals, ddof=1) if len(vals) > 1 else 0.0:.4f}")

    with (out_dir / f"p2_summary_K{K}.json").open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {out_dir / f'p2_summary_K{K}.json'}")
    if violations:
        print("\nNOTE: budget violations were found -- resolve them before "
              "quoting any comparison above.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
