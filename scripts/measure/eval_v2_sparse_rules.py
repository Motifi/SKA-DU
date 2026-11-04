# -*- coding: utf-8 -*-
"""Orthogonal ablation of the sparse edge-selection criterion (K=30, hotspot).

Loads the authoritative Sparse unfolding checkpoint
``runs/as_dugnn_v2/run_1/M50_K30/best.pt`` and evaluates ONE fixed test set
(``EvalConfig`` seed 42, hotspot ON, 100 topologies x 10 fades = 1000 samples)
under nine edge-selection configurations.  Nothing is retrained and no WMMSE /
G-R-WMMSE solver is called -- this is pure GPU inference.

The nine configurations isolate *which* non-serving edges the graph keeps at a
matched per-UE edge budget:

  serving_only          service edges only (C_h = C_eff = 0)
  random_matched        equal-edge random draw (seeded, reproducible per pass)
  channel_only_b24      Top-24 non-serving by |h_{m,k}|^2 only
  interference_only_b24 Top-24 non-serving by sum_{i!=k} |h^H v|^2 only
  joint_matched_b24     both scores, rank-fused, exactly 24 non-serving
  channel_only_b26      as b24 at budget 26
  interference_only_b26 as b24 at budget 26
  joint_matched_b26     as b24 at budget 26
  physics_union_c24     the deployed rule: Top-C_h(3) UNION Top-C_eff(3)

Output: ``compare/results/baseline_v3/v2_sparse_rule_ablation_K30.json``.

Usage:
  .venv/Scripts/python.exe scripts/measure/eval_v2_sparse_rules.py
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from cf_mimo.paths import PROJECT_ROOT
from cf_mimo.evaluation import (
    EvalConfig,
    _get_noise_power,
    _prepare_weights,
    build_sparse_unfolding,
    build_multi_map_test_set,
    extract_args,
    load_checkpoint,
    wsr_metric,
)
from cf_mimo.physics import _mask_by_S_B, _per_ap_leq_norm_B

DEFAULT_RUN_DIR = PROJECT_ROOT / "runs" / "as_dugnn_v2" / "run_1" / "M50_K30"
DEFAULT_OUT_JSON = (PROJECT_ROOT / "compare" / "results" / "baseline_v3"
                    / "v2_sparse_rule_ablation_K30.json")

# The published deployed K=30 WSR; the physics_union arm must reproduce it.
EXPECTED_DEPLOYED_WSR = 185.0817203306853


def _build_model(run_dir: Path, cf_ref, device, overrides: dict):
    raw, state = load_checkpoint(run_dir)
    if state is None:
        raise SystemExit(f"no checkpoint under {run_dir}")
    args = dict(extract_args(raw, run_dir))
    args.update(overrides)
    model = build_sparse_unfolding(cf_ref, args, device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(
            f"{run_dir}: missing={len(missing)} unexpected={len(unexpected)} keys"
        )
    return model.to(device).eval()


def _apply_config(model, config: dict) -> None:
    """Reset the graph-related attributes, then apply one configuration."""
    # Back to the checkpoint defaults first (every attribute the configs touch).
    if hasattr(model, "graph_edge_mode"):
        model.graph_edge_mode = "physics"
    model.graph_single_score = None
    model.graph_single_budget = int(3 * model.AP_limit)
    model.graph_random_seed = None
    model._graph_rng = None  # the actual RNG attribute (also accept the older name)
    model._rand_gen = None
    model.s_cfg["graph_C_h_mul"] = 3
    model.s_cfg["graph_C_eff_mul"] = 3
    model.s_cfg["graph_single_score"] = None
    model.s_cfg["graph_single_budget"] = int(3 * model.AP_limit)

    for key, value in config.get("attrs", {}).items():
        setattr(model, key, value)
    for key, value in config.get("s_cfg", {}).items():
        model.s_cfg[key] = value
    # The checkpoint has a single graph build (refresh_every=4 == n_layers);
    # force it so every arm sees exactly one selection per sample.
    model.s_cfg["graph_refresh_every"] = int(
        model.s_cfg.get("graph_refresh_every", 4)
    )


CONFIGS = [
    ("serving_only", {
        "attrs": {"graph_edge_mode": "serving", "graph_single_score": None},
        "s_cfg": {"graph_C_h_mul": 0, "graph_C_eff_mul": 0},
    }),
    ("random_matched", {
        "attrs": {"graph_edge_mode": "random", "graph_single_score": None,
                  "graph_random_seed": 42, "_graph_rng": None, "_rand_gen": None},
        "s_cfg": {"graph_C_h_mul": 3, "graph_C_eff_mul": 3},
    }),
    ("channel_only_b24", {
        "attrs": {"graph_edge_mode": "physics", "graph_single_score": "channel",
                  "graph_single_budget": 24},
        "s_cfg": {"graph_single_score": "channel", "graph_single_budget": 24},
    }),
    ("interference_only_b24", {
        "attrs": {"graph_edge_mode": "physics",
                  "graph_single_score": "interference",
                  "graph_single_budget": 24},
        "s_cfg": {"graph_single_score": "interference", "graph_single_budget": 24},
    }),
    ("joint_matched_b24", {
        "attrs": {"graph_edge_mode": "physics_joint_matched",
                  "graph_single_score": None, "graph_single_budget": 24},
        "s_cfg": {"graph_single_score": None, "graph_single_budget": 24},
    }),
    ("channel_only_b26", {
        "attrs": {"graph_edge_mode": "physics", "graph_single_score": "channel",
                  "graph_single_budget": 26},
        "s_cfg": {"graph_single_score": "channel", "graph_single_budget": 26},
    }),
    ("interference_only_b26", {
        "attrs": {"graph_edge_mode": "physics",
                  "graph_single_score": "interference",
                  "graph_single_budget": 26},
        "s_cfg": {"graph_single_score": "interference", "graph_single_budget": 26},
    }),
    ("joint_matched_b26", {
        "attrs": {"graph_edge_mode": "physics_joint_matched",
                  "graph_single_score": None, "graph_single_budget": 26},
        "s_cfg": {"graph_single_score": None, "graph_single_budget": 26},
    }),
    ("physics_union_c24", {
        "attrs": {"graph_edge_mode": "physics", "graph_single_score": None},
        "s_cfg": {"graph_C_h_mul": 3, "graph_C_eff_mul": 3},
    }),
]


@torch.inference_mode()
def eval_config(model, H_scaled, H_unscaled, S, weights_f64, noise,
                cf_ref, batch_size: int) -> dict:
    device = next(model.parameters()).device
    s_thr = float(model.s_cfg.get("graph_s_thr", 0.01))
    weights_f32 = weights_f64.to(torch.float32)
    M = int(model.M)

    edges_per_ue, serving_per_ue, wsr = [], [], []
    for i in range(0, H_scaled.shape[0], batch_size):
        hb = H_scaled[i:i + batch_size].to(device)
        sb = S[i:i + batch_size].to(device)
        wb = weights_f32[i:i + batch_size].to(device)
        v = model(hb, S=sb, user_weights=wb, return_aux=False)
        v = _per_ap_leq_norm_B(_mask_by_S_B(v, sb), float(model.P_max))

        em = model.last_edge_mask
        if em is None:
            raise RuntimeError("model.last_edge_mask is None after forward")
        edges_per_ue.append(em.sum(dim=1).float().cpu())
        serving_per_ue.append((sb > s_thr).sum(dim=1).float().cpu())
        wsr.append(
            wsr_metric(
                cf_ref,
                H_unscaled[i:i + batch_size].to(torch.complex64),
                v.to(torch.complex64).cpu(),
                S[i:i + batch_size],
                weights_f64[i:i + batch_size],
                noise,
            ).to(torch.float64).cpu()
        )

    E = torch.cat(edges_per_ue).numpy()
    SV = torch.cat(serving_per_ue).numpy()
    W = torch.cat(wsr).numpy()

    return {
        "wsr_mean": float(W.mean()),
        "wsr_std": float(W.std(ddof=1)),
        "avg_edges_per_ue": float(E.mean()),
        "avg_non_serving_edges_per_ue": float((E - SV).mean()),
        "avg_serving_edges_per_ue": float(SV.mean()),
        "edge_density_pct": float(100.0 * E.mean() / M),
        "n_samples": int(W.size),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=str, default=str(DEFAULT_RUN_DIR))
    ap.add_argument("--out-json", type=str, default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--num-maps", type=int, default=100)
    ap.add_argument("--test-size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--use-hotspot", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--device", type=str, default="auto",
                    choices=["auto", "cuda", "cpu"])
    args = ap.parse_args()

    if args.device == "cuda":
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = Path(args.run_dir)
    if not (run_dir / "best.pt").exists():
        raise SystemExit(f"missing checkpoint {run_dir / 'best.pt'}")

    cfg = EvalConfig(K_list=[args.K], seed=args.seed,
                     use_hotspot=args.use_hotspot,
                     num_maps=args.num_maps, test_size=args.test_size)
    print(f"[cfg] checkpoint : {run_dir}")
    print(f"[cfg] device     : {device}")
    print(f"[cfg] test set   : {args.num_maps} maps x {args.test_size} fades, "
          f"K={args.K}, seed={args.seed}, hotspot={args.use_hotspot}")

    cf_ref, H_unscaled, S = build_multi_map_test_set(cfg, args.K)
    noise = _get_noise_power(cf_ref)
    H_scaled = (H_unscaled * (1.0 / math.sqrt(noise))).to(torch.complex64)
    weights = _prepare_weights(H_scaled).to(torch.float64)
    print(f"[cfg] samples    : {H_scaled.shape[0]}, noise={noise:.3e}")

    results = []
    for name, config in CONFIGS:
        model = _build_model(run_dir, cf_ref, device, {})
        _apply_config(model, config)
        stats = eval_config(model, H_scaled, H_unscaled, S, weights, noise,
                            cf_ref, args.batch_size)
        stats["name"] = name
        stats["graph_edge_mode"] = str(model.graph_edge_mode)
        stats["graph_single_score"] = model.graph_single_score
        stats["graph_single_budget"] = int(model.graph_single_budget)
        stats["graph_C_h_mul"] = int(model.s_cfg.get("graph_C_h_mul", 3))
        stats["graph_C_eff_mul"] = int(model.s_cfg.get("graph_C_eff_mul", 3))
        results.append(stats)
        print(f"  [{name:<24}] WSR {stats['wsr_mean']:9.4f} +- {stats['wsr_std']:6.4f}  "
              f"edges/UE {stats['avg_edges_per_ue']:6.3f} "
              f"(non-serving {stats['avg_non_serving_edges_per_ue']:6.3f}, "
              f"serving {stats['avg_serving_edges_per_ue']:5.3f})  "
              f"density {stats['edge_density_pct']:5.2f}%")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    deployed = next(r for r in results if r["name"] == "physics_union_c24")
    gate = {
        "expected": EXPECTED_DEPLOYED_WSR,
        "recomputed": deployed["wsr_mean"],
        "abs_diff": abs(deployed["wsr_mean"] - EXPECTED_DEPLOYED_WSR),
        "match": abs(deployed["wsr_mean"] - EXPECTED_DEPLOYED_WSR) <= 1e-3,
    }
    print(f"\n[gate] physics_union_c24 WSR = {deployed['wsr_mean']:.10f} "
          f"(expected {EXPECTED_DEPLOYED_WSR:.10f}, diff={gate['abs_diff']:.3e})")

    payload = {
        "generated_by": "scripts/measure/eval_v2_sparse_rules.py",
        "checkpoint": str(run_dir / "best.pt"),
        "test_set": {
            "K": args.K,
            "num_maps": args.num_maps,
            "test_size": args.test_size,
            "n_samples": int(args.num_maps * args.test_size),
            "seed": args.seed,
            "use_hotspot": bool(args.use_hotspot),
            "batch_size": args.batch_size,
        },
        "deployed_gate": gate,
        "results": results,
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[json] wrote {out_json}")

    print("\n=== Sparse edge-selection criterion ablation (K=%d, %d samples) ==="
          % (args.K, args.num_maps * args.test_size))
    hdr = (f"{'arm':<24} {'WSR':>10} {'std':>8} {'edges/UE':>9} "
           f"{'non-serv':>9} {'serv':>6} {'density%':>9}")
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(f"{r['name']:<24} {r['wsr_mean']:10.4f} {r['wsr_std']:8.4f} "
              f"{r['avg_edges_per_ue']:9.3f} {r['avg_non_serving_edges_per_ue']:9.3f} "
              f"{r['avg_serving_edges_per_ue']:6.3f} {r['edge_density_pct']:9.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
