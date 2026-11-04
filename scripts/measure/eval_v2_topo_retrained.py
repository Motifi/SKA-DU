# -*- coding: utf-8 -*-
"""Evaluate retrained topology-control Sparse unfolding checkpoints (K=30, hotspot).

Task 3.1 of the TCOM v5 revision plan.  Three Sparse unfolding models are retrained from
scratch for 6000 steps with the exact hyperparameter set of
``runs/as_dugnn_v2/run_1/M50_K30/best.pt``, changing ONLY the graph topology:

  physics_c24     the deployed reference (``runs/as_dugnn_v2/run_1``)
  serving_c0      service edges only (``--graph_edge_mode serving``)
  random_c24      equal-edge random draw (``--graph_edge_mode random``, C=24)
  dense_c50       fully dense union rule (``--graph_C_h_mul 10``, C=50)

Every checkpoint is evaluated under the graph configuration it was trained with
on ONE fixed test set (seed 42, hotspot ON, 10 topologies x 100 topologies ...
see EvalConfig below).  No WMMSE / G-R-WMMSE solver is called.

For ``random_c24`` the graph RNG is re-seeded to ``graph_random_seed=42`` so the
random edge draw is reproducible across forward passes and reruns.

Output: ``compare/results/baseline_v3/v2_topo_retrained_K30.json``.

Usage:
  .venv/Scripts/python.exe scripts/measure/eval_v2_topo_retrained.py
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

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

DEFAULT_OUT_JSON = (PROJECT_ROOT / "compare" / "results" / "baseline_v3"
                    / "v2_topo_retrained_K30.json")

_RETRAINED = PROJECT_ROOT / "runs" / "v2_topo_retrained"

# (name, run_dir, eval overrides)
RUNS = [
    ("physics_c24",
     PROJECT_ROOT / "runs" / "as_dugnn_v2" / "run_1" / "M50_K30", {}),
    ("serving_c0",
     _RETRAINED / "serving_c0" / "run_1" / "M50_K30", {}),
    ("random_c24",
     _RETRAINED / "random_c24" / "run_1" / "M50_K30",
     {"graph_random_seed": 42}),
    ("dense_c50",
     _RETRAINED / "dense_c50" / "run_1" / "M50_K30", {}),
]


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
    # Drop the random-graph generator so it re-seeds from graph_random_seed.
    model._graph_rng = None
    model._rand_gen = None  # older name; harmless if absent
    return model.to(device).eval(), raw, args


@torch.inference_mode()
def eval_run(model, H_scaled, H_unscaled, S, weights_f64, noise,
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
        "test_wsr_mean": float(W.mean()),
        "test_wsr_std": float(W.std(ddof=1)),
        "avg_edges_per_ue": float(E.mean()),
        "avg_non_serving_edges_per_ue": float((E - SV).mean()),
        "avg_serving_edges_per_ue": float(SV.mean()),
        "edge_density_pct": float(100.0 * E.mean() / M),
        "n_samples": int(W.size),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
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

    missing = [str(d / "best.pt") for _, d, _ in RUNS if not (d / "best.pt").exists()]
    if missing:
        raise SystemExit("missing checkpoints:\n  " + "\n  ".join(missing))

    cfg = EvalConfig(K_list=[args.K], seed=args.seed,
                     use_hotspot=args.use_hotspot,
                     num_maps=args.num_maps, test_size=args.test_size)
    print(f"[cfg] device   : {device}")
    print(f"[cfg] test set : {args.num_maps} maps x {args.test_size} fades, "
          f"K={args.K}, seed={args.seed}, hotspot={args.use_hotspot}")

    cf_ref, H_unscaled, S = build_multi_map_test_set(cfg, args.K)
    noise = _get_noise_power(cf_ref)
    H_scaled = (H_unscaled * (1.0 / math.sqrt(noise))).to(torch.complex64)
    weights = _prepare_weights(H_scaled).to(torch.float64)
    print(f"[cfg] samples  : {H_scaled.shape[0]}, noise={noise:.3e}\n")

    results = []
    for name, run_dir, overrides in RUNS:
        model, raw, saved_args = _build_model(run_dir, cf_ref, device, overrides)
        stats = eval_run(model, H_scaled, H_unscaled, S, weights, noise,
                         cf_ref, args.batch_size)
        stats.update({
            "name": name,
            "checkpoint": str(run_dir / "best.pt"),
            "step": raw.get("step"),
            "best_val_wsr": (float(raw["best_val_wsr"])
                             if raw.get("best_val_wsr") is not None else None),
            "graph_edge_mode": str(model.graph_edge_mode),
            "graph_C_h_mul": int(model.s_cfg.get("graph_C_h_mul", 3)),
            "graph_C_eff_mul": int(model.s_cfg.get("graph_C_eff_mul", 3)),
            "graph_refresh_every": int(model.s_cfg.get("graph_refresh_every", 1)),
            "graph_random_seed": model.graph_random_seed,
        })
        results.append(stats)
        print(f"  [{name:<12}] WSR {stats['test_wsr_mean']:9.4f} "
              f"+- {stats['test_wsr_std']:6.4f}  edges/UE "
              f"{stats['avg_edges_per_ue']:6.3f} (density "
              f"{stats['edge_density_pct']:5.2f}%)  "
              f"best_val {stats['best_val_wsr']:.4f}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    payload = {
        "generated_by": "scripts/measure/eval_v2_topo_retrained.py",
        "test_set": {
            "K": args.K,
            "num_maps": args.num_maps,
            "test_size": args.test_size,
            "n_samples": int(args.num_maps * args.test_size),
            "seed": args.seed,
            "use_hotspot": bool(args.use_hotspot),
            "batch_size": args.batch_size,
        },
        "results": results,
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[json] wrote {out_json}")

    print("\n=== Retrained topology controls (K=%d, %d samples) ==="
          % (args.K, args.num_maps * args.test_size))
    hdr = (f"{'arm':<14} {'best_val':>10} {'test WSR':>10} {'std':>8} "
           f"{'edges/UE':>9} {'density%':>9}")
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(f"{r['name']:<14} {r['best_val_wsr']:10.4f} "
              f"{r['test_wsr_mean']:10.4f} {r['test_wsr_std']:8.4f} "
              f"{r['avg_edges_per_ue']:9.3f} {r['edge_density_pct']:9.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
