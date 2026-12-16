"""Single-K jobs with the same data stream as the paper's ordered five-K run."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import random

import torch

from cf_mimo.models.ska_du_entry import forward_fn
from cf_mimo.models.supplement import DEPTHS, GNN, VARIANTS, build_variant
from cf_mimo.models.supplement import R2_DEPTHS, R2_VARIANTS
from cf_mimo.paths import RUNS_ROOT
from cf_mimo.training import run_wsr_training
from cf_mimo.training.data import make_network_config
from cf_mimo.training.infra import set_seed
from train_ska_du import build_model, build_parser


def options(variant, k, root):
    args = build_parser().parse_args([])
    if k not in args.K_list or (variant not in R2_VARIANTS and
                               (variant not in VARIANTS or (variant not in GNN and k != 30))):
        raise ValueError((variant, k))
    args.variant = variant
    args.K_list = [k]
    args.run_dir = str(Path(root).resolve() / variant / "run_1")
    args.n_layers = (DEPTHS | R2_DEPTHS).get(variant, 4)
    if variant in R2_VARIANTS:
        args.record_gradient_norm = True
    if variant == "gat":
        args.phys_uw = args.phys_grad_feat = args.zero_init_residual = False
        args.v_head_mode = "cartesian_residual"
        args.agg_mode = args.u_agg = "multihead_attention_sum"
        args.gnn_hidden_edge = args.gnn_hidden_node = 112
    args.graph_refresh_every = args.n_layers
    if variant == "no_ds":
        args.deep_supervision_weight = 0.
    return args


def paired_build(args, cfg, device):
    # No optimizer steps are replayed. A shuffled epoch consumes two CPU
    # int64 seeds (DataLoader iterator and RandomSampler's local generator).
    # The original 8000-row buffer has 125 batches, reused for ten epochs.
    paper = build_parser().parse_args([])
    set_seed(paper.seed)
    for k in paper.K_list:
        before = torch.get_rng_state()
        ref = build_model(paper, make_network_config(paper, k), "cpu")
        after = torch.get_rng_state()
        if k == cfg.K:
            break
        for _ in range(48 * 2):
            torch.empty((), dtype=torch.int64).random_()
        for _ in range(5 * 2 * 200):
            random.randint(0, 10**9)

    # Unused legacy heads never receive updates. They witness the exact
    # initialization stream without copying any trained tensor to a variant.
    checkpoint = RUNS_ROOT / "as_dugnn_v2" / "run_1" / f"M50_K{k}" / "best.pt"
    stored = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
    witness = [key for key in stored if key.startswith(("u_net.", "w_net.", "v_net."))]
    if not witness or not all(torch.equal(stored[key], ref.state_dict()[key]) for key in witness):
        raise RuntimeError(f"Paper RNG replay failed at K={k}")
    rng = random.Random()
    rng.setstate(random.getstate())
    cycles = []
    held_out = set(range(42, 142)) | set(range(1_000_000, 1_000_100))
    for _ in range(5):
        maps = [rng.randint(0, 10**9) for _ in range(200)]
        fades = [rng.randint(0, 10**9) for _ in range(200)]
        if held_out.intersection(maps):
            raise ValueError("Training topology overlaps validation or test")
        cycles.append(dict(maps=maps, fade_bases=fades))
    torch.set_rng_state(before)
    model = build_variant(args, cfg, device)
    if args.n_layers == 4 and args.variant not in (*GNN, "gat"):
        if not all(torch.equal(t.cpu(), ref.state_dict()[n]) for n, t in model.state_dict().items()):
            raise RuntimeError("Ablation changed shared initialization")
    torch.set_rng_state(after)
    evidence = dict(K=k, witnesses=len(witness), cycles=cycles,
                    sampler_state=hashlib.sha256(after.numpy().tobytes()).hexdigest())
    target = Path(args.run_dir) / f"M50_K{k}" / "streams.json"
    target.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(f"Verified paper RNG K={k}, {len(witness)} initialization tensors, "
          f"sampler={evidence['sampler_state']}", flush=True)
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=(*VARIANTS, *R2_VARIANTS), required=True)
    p.add_argument("--K", type=int, required=True)
    p.add_argument("--root", type=Path, required=True)
    cli = p.parse_args()
    args = options(cli.variant, cli.K, cli.root)
    (Path(args.run_dir) / f"M50_K{cli.K}").mkdir(parents=True, exist_ok=False)
    run_wsr_training(args, paired_build, forward_fn, model_name=cli.variant,
                     project_outside=True, fade_seed_stride=10_000)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
