# -*- coding: utf-8 -*-
"""Train the paper-faithful ``DeepFP_CF`` cell-free baseline with a -WSR objective.

Training protocol (DeepFP, J. Zhu, T.-H. Chang, L. Xiang, K. Shen, "DeepFP:
Deep-Unfolded Fractional Programming for Massive MIMO Beamforming," IEEE
SPAWC 2025 / arXiv:2601.02822, adapted to the fixed-association cell-free
scenario of this repository):

  * ``--cf_layers 8`` unfolded layers, ``--cf_hidden 64`` step-size network
    (the paper defaults ``T = 8``, hidden ``64``); MRT initialisation by
    default, ``--cf_init_mode rzf`` for the batched push-through RZF start;
  * Adam-equivalent optimizer -- the shared engine builds ``AdamW`` and this
    script defaults ``--weight_decay 0.0``, which makes it numerically Adam --
    with lr 1e-3 and global gradient clip 5.0;
  * Loss: the repository-wide ``-mean_b sum_k rate_k`` (sum-rate scale);
  * the classical FP step ``1 / lambda_max(L_m)`` is only the anchor: each
    layer learns a positive softplus correction to it;
  * no labels, no iterative WMMSE solver, no deep supervision.

Like every WSR training entrypoint this is a thin wrapper around
``cf_mimo.training.run_wsr_training``; the model masks and projects per AP
itself (``FastFP_net.py`` lines 163-171), so ``project_outside=False``.
"""
from __future__ import annotations

import argparse

import torch
import torch.multiprocessing as mp

from cf_mimo.models.deepfp_cf import DeepFP_CF
from cf_mimo.training import run_wsr_training


def build_model(args, cfg, device):
    return DeepFP_CF(
        N=args.N,
        n_layers=args.cf_layers,
        hidden_size=args.cf_hidden,
        init_mode=args.cf_init_mode,
        noise_power=1.0,
    ).to(device)


def forward_fn(model, Hb_scaled, S_match, weights, cfg):
    # The model projects per AP internally; user_weights go in float32 and the
    # engine still casts alpha to float64 for the WSR loss (alpha_dtype).
    return model(
        Hb_scaled,
        S_match,
        P_max=cfg.P_max,
        user_weights=weights.to(torch.float32),
    )


# =========================================================
# Args
# =========================================================
def build_parser():
    p = argparse.ArgumentParser()

    p.add_argument("--run_dir", type=str, default="runs/deepfp_cf")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--M", type=int, default=50)
    p.add_argument("--N", type=int, default=4)
    p.add_argument("--K_list", type=int, nargs="+", default=[10, 20, 30, 40, 50])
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

    # --- DeepFP-CF model (paper defaults T=8, hidden=64) ------------------
    p.add_argument("--cf_layers", type=int, default=8,
                   help="number of unfolded FP layers (paper default T=8)")
    p.add_argument("--cf_hidden", type=int, default=64,
                   help="hidden width of each complex step-size block (paper 64)")
    p.add_argument("--cf_init_mode", type=str, default="mrt",
                   choices=["mrt", "rzf"],
                   help="V^(0): MRT or the batched push-through RZF initialiser")

    p.add_argument("--reuse_epochs", type=int, default=10)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--eval_batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3,
                   help="Adam-equivalent (AdamW with wd=0) lr 1e-3")
    p.add_argument("--weight_decay", type=float, default=0.0,
                   help="0.0 = plain Adam; the engine builds AdamW")
    p.add_argument("--max_grad_norm", type=float, default=5.0,
                   help="global gradient clip")

    # Provenance recorded verbatim in every checkpoint's args; inert.
    p.add_argument("--optimizer", type=str, default="Adam")
    p.add_argument("--loss_norm", type=str, default="sum")

    # Constant LR by default; pass matching step/scale lists to opt into the
    # repo's multiplicative schedule.
    p.add_argument("--lr_decay_steps", type=int, nargs="+", default=[])
    p.add_argument("--lr_decay_scales", type=float, nargs="+", default=[])

    p.add_argument("--val_every", type=int, default=200)
    p.add_argument("--save_every", type=int, default=200)

    p.add_argument("--resume", action="store_true")
    p.add_argument("--resume_from", type=str, default=None)

    return p


def main():
    args = build_parser().parse_args()
    run_wsr_training(
        args,
        build_model,
        forward_fn,
        model_name="DeepFP-CF",
        project_outside=False,
        alpha_dtype=torch.float64,
        fade_seed_stride=10_000,
        resume=args.resume,
        resume_from=args.resume_from,
    )


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
