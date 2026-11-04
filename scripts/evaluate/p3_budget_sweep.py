# -*- coding: utf-8 -*-
"""
p3_budget_sweep.py

P3's SENSITIVITY curve: hold one trained model fixed and vary the edge budget at
EVALUATION time, recording the WSR actually achieved and the edges actually used.

READ THIS BEFORE QUOTING ANY NUMBER FROM THIS SCRIPT
----------------------------------------------------
This produces curve type (b) in the P3 plan. It answers:

    "a model trained at budget C0, if deployed at budget C, achieves what?"

It does NOT answer:

    "what is the best achievable WSR at budget C?"

because the model was not trained at C. Curve type (a) -- each point a model
TRAINED at that budget -- requires separately trained models, and only
type (a) can support a claim of the form "at budget C the method attains X".
The paper must label the two curves differently. Mixing them would be exactly
the kind of silent protocol conflation that the CSI-removal audit found.

MECHANISM
---------
The sparse model reads the budget inside `forward` (`C_h_mul = int(self.s_cfg.get(
"graph_C_h_mul", 3))`), so mutating `model.s_cfg` retargets the budget without
rebuilding the model. Verified empirically: C_h_mul 3 -> 26.66 edges/UE,
2 -> 17.68, 1 -> 9.05, 0.25 -> 5.03, with serving edges pinned at 4.82
throughout (service edges are never pruned).

Edges are read back from the model's OWN `last_edge_mask`, so the reported edge
count is the graph the model actually used rather than a recomputation.

Usage:
  .venv/Scripts/python.exe scripts/evaluate/p3_budget_sweep.py \
      --run-dir runs/p1_phys_s42/run_1 --K 30 \
      --budgets 1 2 3 4 6 --out p3_sensitivity_K30.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch

from cf_mimo.paths import PROJECT_ROOT as _ROOT

from cf_mimo.evaluation import (                      # noqa: E402
    EvalConfig, build_multi_map_test_set, load_sparse_unfolding, load_dense_graph,
    load_checkpoint, extract_args, wsr_metric, _get_noise_power,
    _prepare_weights, make_base_cfg,
)
from cf_mimo.physics import (          # noqa: E402
    _mask_by_S_B, _per_ap_leq_norm_B,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=str, required=True)
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--budgets", type=float, nargs="+", default=[1, 2, 3, 4, 6],
                    help="graph_C_h_mul / graph_C_eff_mul values; C = mul * AP_limit")
    ap.add_argument("--num-maps", type=int, default=100)
    ap.add_argument("--test-size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cfg = EvalConfig(num_maps=args.num_maps, test_size=args.test_size, seed=args.seed)
    K = args.K

    cf_ref, H_unscaled, S_cpu = build_multi_map_test_set(cfg, K)
    B = H_unscaled.shape[0]
    noise = _get_noise_power(cf_ref)
    scale = 1.0 / math.sqrt(noise)
    H_scaled = (H_unscaled * scale).to(torch.complex64)
    w_metric = _prepare_weights(H_scaled).to(torch.float64)
    S_gpu = S_cpu.to(torch.float32)
    topo_of = np.repeat(np.arange(args.num_maps), args.test_size)

    base_cfg = make_base_cfg(cfg, K)
    model = load_sparse_unfolding(Path(args.run_dir), base_cfg, device)
    if model is None:
        raise SystemExit(f"no checkpoint under {args.run_dir}")

    payload, _ = load_checkpoint(Path(args.run_dir))
    ckpt_args = extract_args(payload, Path(args.run_dir))
    trained_mul = model.s_cfg.get("graph_C_h_mul", 3)
    ap_limit = int(model.AP_limit)
    print(f"device={device}  K={K}  B={B}")
    print(f"checkpoint trained at graph_C_h_mul={trained_mul} "
          f"(C={int(trained_mul) * ap_limit})  AP_limit={ap_limit}")
    print("SENSITIVITY curve: the model is NOT retrained per budget.\n")

    rows = []
    for mul in args.budgets:
        model.s_cfg["graph_C_h_mul"] = mul
        model.s_cfg["graph_C_eff_mul"] = mul
        edges_chunks, wsr_chunks = [], []
        model.eval()
        with torch.inference_mode():
            for i in range(0, B, 64):
                hb = H_scaled[i:i + 64].to(device)
                sb = S_gpu[i:i + 64].to(device)
                v = model(hb, S=sb, user_weights=None, return_aux=False)
                v = _per_ap_leq_norm_B(_mask_by_S_B(v, sb), float(model.P_max))
                em = model.last_edge_mask
                edges_chunks.append(em.sum(dim=1).to("cpu").float())    # [b,K]
                w = wsr_metric(cf_ref, H_unscaled[i:i + 64].to(torch.complex64),
                               v.to(torch.complex64).cpu(), S_cpu[i:i + 64],
                               w_metric[i:i + 64], noise)
                wsr_chunks.append(w.to(torch.float64).cpu())
        E = torch.cat(edges_chunks).numpy()
        W = torch.cat(wsr_chunks).numpy()
        per_topo = np.array([W[topo_of == t].mean() for t in range(args.num_maps)])
        rows.append({
            "graph_C_mul": mul,
            "C_edges": int(round(mul * ap_limit)),
            "mean_edges_per_ue": float(E.mean()),
            "mean_wsr": float(W.mean()),
            "topo_wsr_std": float(per_topo.std(ddof=1)),
            "is_trained_budget": bool(mul == trained_mul),
        })
        print(f"  C={int(round(mul * ap_limit)):3d}  edges/UE {E.mean():6.2f}  "
              f"WSR {W.mean():8.4f}"
              + ("   <- trained here" if mul == trained_mul else ""))

    if args.out:
        with open(args.out, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        print(f"\nwrote {args.out}")
    print("\nREMINDER: label this as a sensitivity sweep in the paper; the "
          "WSR-vs-edges MAIN curve must come from models trained at each budget.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
