# -*- coding: utf-8 -*-
"""Per-sample latency versus K, measured on the CPU with real checkpoints.

WHY THIS SCRIPT EXISTS
----------------------
The latency column previously labelled "CPU single-thread" in the paper came
from measure_efficiency_protocol.py, whose --device defaults to cuda: the model
and the inputs are moved to that device and torch.set_num_threads(1) does NOT
move them back. Those numbers were therefore GPU numbers, and the CPU/GPU gap
is large (about 30x per sample here). The CSV that produced the latency-versus-K
figure had no surviving producer script at all.

This script re-measures the figure's data with an explicit, documented protocol:
CPU, one thread, batch 1, real checkpoints, physical test set, warm-up and timed
call counts recorded in the output.

SCOPE OF THE TIMED REGION (identical to Table VI): the network forward pass plus
association masking and the per-AP power step. It EXCLUDES channel generation,
association construction, and the user-weight computation (the last is done in
the caller, outside the timed loop, exactly as eval_common does).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import socket
import statistics
import time
from pathlib import Path

import torch

# This file lives in compare/, so the REPO ROOT is one level up; `compare` must
# be importable as a package from there.
from cf_mimo.paths import PROJECT_ROOT as _ROOT

from cf_mimo.evaluation import (                       # noqa: E402
    EvalConfig, build_multi_map_test_set, load_sparse_unfolding, load_dense_graph,
    load_serving_only, make_base_cfg, _get_noise_power,
)
from cf_mimo.training import build_user_weights_from_scaled_H  # noqa: E402
from cf_mimo.physics import (                 # noqa: E402
    _mask_by_S_B, _per_ap_leq_norm_B,
)

# label -> (run-dir template, loader, needs_projection)
METHODS = [
    ("DENSE_UNFOLDING",    "runs/dugnn_dense/run_1/M50_K{K}", load_dense_graph, True),
    ("SERVING_ONLY_UNFOLDING",   "runs/dusgnn/run_2/M50_K{K}",      load_serving_only,      True),
    ("ADAPTIVE_UNFOLDING", "runs/as_dugnn_v2/run_1/M50_K{K}", load_sparse_unfolding,       True),
]

# Console labels distinguish each model family from the result keys.
DISPLAY_LABELS = {"DENSE_UNFOLDING": "Dense graph", "SERVING_ONLY_UNFOLDING": "Serving-only", "ADAPTIVE_UNFOLDING": "SKA-DU"}


def make_caller(label, P_max):
    """Per-family forward signature; mirrors eval_common's head_* exactly."""
    return lambda m, hb, sb, wb: m(hb, S=sb, user_weights=wb, return_aux=False), True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K-list", type=int, nargs="+", default=[10, 20, 30, 40, 50])
    ap.add_argument("--num-maps", type=int, default=20,
                    help="topologies; only the first sample is used for timing")
    ap.add_argument("--test-size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--timed", type=int, default=300)
    ap.add_argument("--out-csv", type=str, required=True)
    ap.add_argument("--out-meta", type=str, default=None)
    args = ap.parse_args()

    # Deliberately not exposed as an option: this script exists to measure CPU.
    torch.set_num_threads(1)
    dev = torch.device("cpu")

    print(f"device={dev}  threads={torch.get_num_threads()}  batch=1  "
          f"warmup={args.warmup}  timed={args.timed}")
    print(f"host={socket.gethostname()}  torch={torch.__version__}\n")

    out_rows = {}
    meta = {"device": "cpu", "threads": 1, "batch_size": 1,
            "warmup": args.warmup, "timed": args.timed,
            "num_maps": args.num_maps, "test_size": args.test_size, "seed": args.seed,
            "removed": [], "per_K": {}}

    for K in args.K_list:
        cfg = EvalConfig(num_maps=args.num_maps, test_size=args.test_size, seed=args.seed)
        cf, H_un, S_cpu = build_multi_map_test_set(cfg, K)
        noise = _get_noise_power(cf)
        H_scaled = (H_un * (1.0 / math.sqrt(noise))).to(torch.complex64)
        S_f = S_cpu.to(torch.float32)
        base_cfg = make_base_cfg(cfg, K)
        P_max = float(base_cfg.P_max)
        hb = H_scaled[:1].to(dev)
        sb = S_f[:1].to(dev)
        wb = build_user_weights_from_scaled_H(hb)

        for label, tmpl, loader, needs_proj in METHODS:
            rundir = Path(tmpl.format(K=K))
            model = loader(rundir, base_cfg, dev)
            if model is None:
                print(f"  K={K:>2} {DISPLAY_LABELS[label]:13s} [skip] no checkpoint at {rundir}")
                meta["removed"].append(f"K={K}:{label}")
                continue
            model.eval()
            call, _ = make_caller(label, P_max)

            def fwd():
                with torch.inference_mode():
                    v = call(model, hb, sb, wb)
                    if needs_proj:
                        v = _per_ap_leq_norm_B(_mask_by_S_B(v, sb), P_max)
                return v

            with torch.inference_mode():
                for _ in range(args.warmup):
                    fwd()
                ts = []
                for _ in range(args.timed):
                    t0 = time.perf_counter()
                    fwd()
                    ts.append((time.perf_counter() - t0) * 1e3)
            per_sample = statistics.fmean(ts)
            out_rows.setdefault(K, {})[label] = per_sample
            meta["per_K"].setdefault(str(K), {})[label] = {
                "rundir": str(rundir), "mean_ms": per_sample,
                "median_ms": statistics.median(ts), "calls": args.timed,
            }
            print(f"  K={K:>2} {DISPLAY_LABELS[label]:13s} {per_sample:8.3f} ms/sample  ({rundir})")

    cols = ["K"] + [m[0] for m in METHODS]
    outp = Path(args.out_csv)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with outp.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for K in sorted(out_rows):
            row = [K] + [f"{out_rows[K][m]:.4f}" if m in out_rows[K] else ""
                         for m in cols[1:]]
            w.writerow(row)
    print(f"\nwrote {outp}")

    if args.out_meta:
        mp = Path(args.out_meta)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(meta, indent=2))
        print(f"wrote {mp}")


if __name__ == "__main__":
    main()
