# -*- coding: utf-8 -*-
from __future__ import annotations
"""
Train script for:
    Fixed Top-K Association + dense graph unfolding beamforming (fully-connected ablation)

Thin entry point: shared infrastructure lives in cf_mimo.training.
"""

import argparse

import torch.multiprocessing as mp

from cf_mimo.models import DenseGraphUnfolding
from cf_mimo.training import run_wsr_training


def build_model(args, cfg, device):
    s_cfg = {
        "u_hidden_edge": args.gnn_hidden_edge,
        "u_hidden_user": args.gnn_hidden_node,
        "u_agg": args.u_agg,              # max / mean / sum / attn
        "w_hidden": args.w_hidden,
        "v_hidden_edge": args.gnn_hidden_edge,
        "v_hidden_node": args.gnn_hidden_node,
        "v_agg": args.agg_mode,           # max / mean / sum / attn
        "enable_nan_guard": False,
        "enable_layer_aux": False,
    }
    return DenseGraphUnfolding(
        cf_network=cfg,
        n_layers=args.n_layers,
        s_cfg=s_cfg,
        noise_power=1.0,
    ).to(device)


def forward_fn(model, Hb_scaled, S_match, weights, cfg):
    return model(
        Hb_scaled,
        S=S_match,
        user_weights=weights,
        return_aux=False,
    )


# =========================================================
# Args
# =========================================================
def build_parser():
    p = argparse.ArgumentParser()

    p.add_argument("--run_dir", type=str, default="runs/dugnn_dense")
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

    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--gnn_hidden_edge", type=int, default=128)
    p.add_argument("--gnn_hidden_node", type=int, default=128)
    p.add_argument("--u_agg", type=str, default="max", choices=["sum", "mean", "max", "attn"])
    p.add_argument("--w_hidden", type=int, default=64)
    p.add_argument("--agg_mode", type=str, default="max", choices=["sum", "mean", "max", "attn"])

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

    return p


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    parser = build_parser()
    args = parser.parse_args()
    run_wsr_training(
        args,
        build_model,
        forward_fn,
        model_name="dense graph unfolding",
        project_outside=True,
        fade_seed_stride=10_000,
    )
