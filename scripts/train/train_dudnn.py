# -*- coding: utf-8 -*-
from __future__ import annotations
"""
Train script for:
    Fixed Top-K Association + DUDNN (deep-unfolded DNN, no graph) beamforming

Thin entry point: shared infrastructure lives in common/.
"""

import argparse

import torch.multiprocessing as mp

from cf_mimo.models import DUDNN
from cf_mimo.training import run_wsr_training


def build_model(args, cfg, device):
    return DUDNN(
        cf_network=cfg,
        n_layers=int(args.n_layers),
        hidden_u=int(args.hidden_u),
        hidden_w=int(args.hidden_w),
        hidden_v=int(args.hidden_v),
        noise_power=1.0,
        init_residual_alpha=float(args.init_residual_alpha),
        input_scale=bool(args.input_scale),
    ).to(device)


def forward_fn(model, Hb_scaled, S_match, weights, cfg):
    # DUDNN applies masking + per-AP projection inside its V head
    # (and does not consume user_weights).
    return model(Hb_scaled, S_match, return_aux=False)


# =========================================================
# Args
# =========================================================
def build_parser():
    p = argparse.ArgumentParser()

    p.add_argument("--run_dir", type=str, default="runs/dudnn_fixeds")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--M", type=int, default=50)
    p.add_argument("--N", type=int, default=4)
    p.add_argument("--K_list", type=int, nargs="+", default=[10, 20, 30, 40, 50])

    p.add_argument("--P_max", type=float, default=0.2)
    p.add_argument("--AP_limit", type=int, default=8)
    p.add_argument("--UE_limit", type=int, default=4)
    p.add_argument("--area_size", type=float, default=650.0)
    p.add_argument("--min_ap_distance", type=float, default=20.0)

    # model
    p.add_argument("--n_layers", type=int, default=8)
    p.add_argument("--hidden_u", type=int, default=128)
    p.add_argument("--hidden_w", type=int, default=128)
    p.add_argument("--hidden_v", type=int, default=128)
    p.add_argument("--input_scale", action="store_true", default=True)
    p.add_argument("--no_input_scale", dest="input_scale", action="store_false")
    p.add_argument("--init_residual_alpha", type=float, default=0.5)

    # training
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--eval_batch_size", type=int, default=64)
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--reuse_epochs", type=int, default=10)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--lr_decay_steps", type=int, nargs="+", default=[2000, 3500, 4500])
    p.add_argument("--lr_decay_scales", type=float, nargs="+", default=[0.3, 0.1, 0.03])

    # buffer
    p.add_argument("--train_maps_per_buffer", type=int, default=100)
    p.add_argument("--train_fades_per_map", type=int, default=20)

    # validation
    p.add_argument("--val_maps", type=int, default=50)
    p.add_argument("--val_fades_per_map", type=int, default=2)
    p.add_argument("--val_topo_seed_start", type=int, default=1_000_000)
    p.add_argument("--val_fade_seed_start", type=int, default=2_000_000)
    p.add_argument("--val_every", type=int, default=100)
    p.add_argument("--save_every", type=int, default=500)

    return p


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    parser = build_parser()
    args = parser.parse_args()
    run_wsr_training(
        args,
        build_model,
        forward_fn,
        model_name="DUDNN-FixedS",
        project_outside=False,
        fade_seed_stride=1_000,
        val_reuse_cache=True,
    )
