"""Train SKA-DU using the verified paper-checkpoint configuration.

The defaults match runs/as_dugnn_v2/run_1/*/best.pt args, except that
outputs go to a freshly reserved run under runs/ska_du. This is a fresh
training entry, not a resume interface. The shared engine seeds once before
the K loop: changing the K list or its order changes later RNG streams.
Matching arguments alone does not guarantee bit-identical checkpoints.
"""
from __future__ import annotations

import argparse
import torch.multiprocessing as mp

from cf_mimo.models.ska_du import SKA_DU, SparseUnfoldingBeamformer
from cf_mimo.models.ska_du_entry import (
    add_sparse_unfolding_args, build_model as build_sparse_model, forward_fn,
)
from cf_mimo.paths import resolve_run_arg
from cf_mimo.training import run_wsr_training


# Explicitly pinned to the arguments saved in all five paper best.pt files.
# Some values are inert for heuristic pruning but remain checkpoint-compatible.
PAPER_MODEL_DEFAULTS = {
    "n_layers": 4, "gnn_hidden_edge": 128, "gnn_hidden_node": 128,
    "u_agg": "max", "w_hidden": 64, "agg_mode": "max",
    "init_mode": "rzf_fast", "graph_init": None,
    "prune_mode": "heuristic", "prune_C": 16, "prune_scorer_hidden": 64,
    "prune_warmup_steps": 0, "prune_entropy_weight": 0.0,
    "gate_hidden": 64, "gate_threshold": 0.5, "gate_cand_h_mul": 3,
    "gate_cand_eff_mul": 3, "gate_count_weight": 0.1,
    "gate_entropy_weight": 0.0, "gate_budget_frac": 0.8,
    "gate_topk_C": 24, "gate_global_B": 720, "prune_freeze_step": 0,
    "graph_C_h_mul": 3, "graph_C_eff_mul": 3, "graph_edge_mode": "physics",
    "graph_single_score": None, "graph_single_budget": 24,
    "graph_random_seed": None, "graph_refresh_every": 4, "graph_C_schedule": None,
    "use_user_weights": True, "phys_uw": True, "phys_grad_feat": True,
    "untie_layers": True, "zero_init_residual": True,
    "deep_supervision": True, "deep_supervision_weight": 0.3,
    "v_head_mode": "subproblem",
}


def _matches_paper_model_defaults(args):
    """Require every pinned model option to match, including inert options."""
    return all(hasattr(args, key) and getattr(args, key) == value
               for key, value in PAPER_MODEL_DEFAULTS.items())


def build_model(args, cfg, device):
    """Validate paper models while retaining explicit experimental overrides."""
    model_class = SKA_DU if _matches_paper_model_defaults(args) else SparseUnfoldingBeamformer
    return build_sparse_model(args, cfg, device, model_class=model_class)


def build_parser():
    p = argparse.ArgumentParser(
        description="Train SKA-DU with paper checkpoint defaults in a new run directory.",
        epilog=("The engine seeds once before the K loop; changing K order/subsets "
                "changes later RNG streams. No resume or bit-exact guarantee."),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--run_dir", default="runs/ska_du",
                   help="base for a new run_N, or an explicit non-existing run_N")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--M", type=int, default=50)
    p.add_argument("--N", type=int, default=4)
    p.add_argument("--K_list", type=int, nargs="+", default=[10, 20, 30, 40, 50])
    p.add_argument("--AP_limit", type=int, default=8)
    p.add_argument("--UE_limit", type=int, default=4)
    p.add_argument("--P_max", type=float, default=0.2)
    p.add_argument("--num_workers", type=int, default=8, help="0 generates data serially")
    p.add_argument("--train_maps_per_buffer", type=int, default=200)
    p.add_argument("--train_fades_per_map", type=int, default=40)
    p.add_argument("--val_maps", type=int, default=100)
    p.add_argument("--val_fades_per_map", type=int, default=3)
    p.add_argument("--val_topo_seed_start", type=int, default=1_000_000)
    p.add_argument("--val_fade_seed_start", type=int, default=2_000_000)
    add_sparse_unfolding_args(p)
    p.set_defaults(**PAPER_MODEL_DEFAULTS)
    # Replace shared help text that describes legacy, rather than paper, defaults.
    for action in p._actions:
        if action.dest == "init_mode":
            action.help = "initial unfolding beamformer (paper: rzf_fast)"
        elif action.dest == "graph_refresh_every":
            action.help = "rebuild graph every N layers (paper: 4)"
    # The shared CLI describes its legacy defaults; these switches are on in
    # the paper configuration. Provide explicit opt-outs for experiments.
    enabled_flags = ("use_user_weights", "phys_uw", "phys_grad_feat",
                     "untie_layers", "zero_init_residual", "deep_supervision")
    for name in enabled_flags:
        action = next(a for a in p._actions if a.dest == name)
        action.help = "enabled by default in the paper configuration"
        p.add_argument(f"--no_{name}", dest=name, action="store_false",
                       help=f"disable {name} (not the paper configuration)")
    p.add_argument("--reuse_epochs", type=int, default=10)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--eval_batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--lr_decay_steps", type=int, nargs="+", default=[2000, 3800, 5000])
    p.add_argument("--lr_decay_scales", type=float, nargs="+", default=[0.4, 0.15, 0.05])
    p.add_argument("--val_every", type=int, default=200)
    p.add_argument("--save_every", type=int, default=200)
    # Keep the saved args schema consistent with historical checkpoints.
    p.set_defaults(resume=False, resume_from=None)
    return p


def validate_args(parser, args):
    positive = ("M", "N", "AP_limit", "UE_limit", "train_maps_per_buffer",
                "train_fades_per_map", "val_maps", "val_fades_per_map",
                "reuse_epochs", "steps", "batch_size", "eval_batch_size",
                "val_every", "save_every")
    for name in positive:
        if getattr(args, name) <= 0:
            parser.error(f"--{name} must be positive")
    if args.num_workers < 0:
        parser.error("--num_workers must be nonnegative")
    if any(k <= 0 for k in args.K_list) or len(set(args.K_list)) != len(args.K_list):
        parser.error("--K_list must contain distinct positive values")
    if args.train_maps_per_buffer * args.train_fades_per_map < args.batch_size:
        parser.error("training buffer must contain at least one full batch (drop_last=True)")
    if len(args.lr_decay_steps) != len(args.lr_decay_scales):
        parser.error("--lr_decay_steps and --lr_decay_scales must have equal lengths")


def reserve_run_dir(run_dir):
    """Atomically reserve a fresh run_N; never reuse an existing run."""
    base = resolve_run_arg(run_dir)
    if base.name.startswith("run_") and base.name[4:].isdigit():
        base.parent.mkdir(parents=True, exist_ok=True)
        base.mkdir()  # raises FileExistsError even for an empty pre-existing run
        return base
    base.mkdir(parents=True, exist_ok=True)
    indices = [int(p.name[4:]) for p in base.iterdir()
               if p.is_dir() and p.name.startswith("run_") and p.name[4:].isdigit()]
    index = max(indices, default=0) + 1
    while True:
        candidate = base / f"run_{index}"
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            index += 1


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    try:
        args.run_dir = str(reserve_run_dir(args.run_dir))
    except FileExistsError:
        parser.error("explicit run directory already exists; choose a new run_N or a base directory")
    model_name = ("SKA-DU" if _matches_paper_model_defaults(args)
                  else "SparseUnfoldingBeamformer (experimental override)")
    run_wsr_training(args, build_model, forward_fn, model_name=model_name,
                     project_outside=True, fade_seed_stride=10_000)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
