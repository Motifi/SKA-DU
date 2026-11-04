# -*- coding: utf-8 -*-
from __future__ import annotations
"""
Train script for:
    Fixed Top-K Association + sparse unfolding (adaptive sparse graph) beamforming

Thin entry point: shared infrastructure lives in cf_mimo.training.
"""

import argparse

import torch.multiprocessing as mp

from cf_mimo.models.ska_du_entry import (
    add_sparse_unfolding_args,
    build_model,
    forward_fn,
)
from cf_mimo.training import run_wsr_training


# =========================================================
# Args
# =========================================================
def build_parser():
    p = argparse.ArgumentParser()

    p.add_argument("--run_dir", type=str, default="runs/as_dugnn_v2")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--M", type=int, default=50)
    p.add_argument("--N", type=int, default=4)
    p.add_argument("--K_list", type=int, nargs="+", default=[10,20,30,40,50])
    p.add_argument("--AP_limit", type=int, default=8)
    p.add_argument("--UE_limit", type=int, default=4)
    p.add_argument("--P_max", type=float, default=0.2)

    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--train_maps_per_buffer", type=int, default=200)
    p.add_argument("--train_fades_per_map", type=int, default=40)

    p.add_argument("--val_maps", type=int, default=100)
    p.add_argument("--val_fades_per_map", type=int, default=3)
    p.add_argument("--val_topo_seed_start", type=int, default=1_000_000)
    p.add_argument("--val_fade_seed_start", type=int, default=2_000_000)

    add_sparse_unfolding_args(p)

    p.add_argument("--reuse_epochs", type=int, default=10)
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--eval_batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--max_grad_norm", type=float, default=1.0)

    p.add_argument("--lr_decay_steps", type=int, nargs="+", default=[4000, 8000, 12000])
    p.add_argument("--lr_decay_scales", type=float, nargs="+", default=[0.4, 0.15, 0.05])

    p.add_argument("--val_every", type=int, default=200)
    p.add_argument("--save_every", type=int, default=200)

    # --- crash recovery (opt-in; default behaviour is unchanged) ---
    p.add_argument("--resume", action="store_true",
                   help="continue each K from <scenario_dir>/latest.pt if it exists "
                        "(restores model/optimizer/step/best_val and finishes at "
                        "exactly --steps total optimizer steps). Resume is step-exact, "
                        "NOT bit-exact: the data buffer is refilled fresh, so sample "
                        "ordering after the resume differs from an uninterrupted run. "
                        "NOTE: --run_dir <base> auto-increments to the next run_i, so "
                        "pass the explicit run dir, e.g. --run_dir runs/<name>/run_1")
    p.add_argument("--resume_from", type=str, default=None,
                   help="explicit checkpoint to resume from: either a .pt file (used "
                        "only for the K it was trained at) or a run root dir, in which "
                        "case <dir>/M{M}_K{K}/latest.pt is used per scenario")

    return p


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    parser = build_parser()
    args = parser.parse_args()
    run_wsr_training(
        args,
        build_model,
        forward_fn,
        model_name="SparseUnfoldingBeamformer",
        project_outside=True,
        fade_seed_stride=10_000,
        resume=args.resume,
        resume_from=args.resume_from,
    )
