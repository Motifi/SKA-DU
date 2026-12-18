"""Common TCOM evaluation heads, inputs, and constraints for WSR and timing."""
from __future__ import annotations

from argparse import Namespace
import hashlib
import math
from pathlib import Path

import torch

from cf_mimo.evaluation.checkpoints import build_deepfp_cf, load_ska_du
from cf_mimo.evaluation.config import EvalConfig
from cf_mimo.evaluation.datasets import generate_test_set
from cf_mimo.evaluation.heads import sinr_metric
from cf_mimo.evaluation.util import _prepare_weights, build_topk_association_batch
from cf_mimo.models.ska_du.model import init_v_rzf_B_fast
from cf_mimo.models.supplement import ABLATIONS, DEPTHS, GNN, build_variant
from cf_mimo.paths import RUNS_ROOT
from cf_mimo.physics import _mask_by_S_B, _per_ap_leq_norm_B

KS = (10, 20, 30, 40, 50)
BASE = ("ska", "deepfp", "rzf", "mrt")
EXTRA = GNN + ("deepfp_large",)
GRAPH = {"C0": 0, "C8": 8, "ska": 24, "C50": 50}
R2_GRAPH = {**GRAPH, "C4": 4, "C12": 12, "C16": 16}
LABEL = {
    "ska": "SKA-DU", "deepfp": "DeepFP-CF", "rzf": "Fast RZF", "mrt": "MRT",
    "direct": "GNN-Direct", "residual": "RZF + GNN-Res", "deepfp_large": "DeepFP-CF-Large",
    "no_curvature": "w/o curvature modulation", "no_gradient": "w/o gradient residual",
    "no_uw": "w/o U/W neural refinement", "no_damping": "w/o learned damping",
    "no_ds": "w/o deep supervision", "C0": "Serving-only", "C8": "C=8", "C50": "Dense",
    **{key: f"SKA-DU L={n}" for key, n in DEPTHS.items()},
}


def methods(k):
    return (BASE + EXTRA + tuple(DEPTHS) + ABLATIONS + ("C0", "C8", "C50")
            if k == 30 else BASE + EXTRA)


def samples(k, maps=100):
    cfg = EvalConfig(K_list=[k], seed=42, num_maps=100, test_size=10, use_hotspot=True)
    blocks = []
    for m in range(maps):
        cf, h = generate_test_set(cfg, k, m)
        s = build_topk_association_batch(h, cf)
        a = _prepare_weights(h * (1. / math.sqrt(cf.noise_power)))
        blocks.append((h, s, a))
    return cf, *(torch.cat(tensors) for tensors in zip(*blocks))


def checkpoint_dir(key, k, root):
    if key in R2_GRAPH:
        base = RUNS_ROOT / "as_dugnn_v2"
    elif key == "deepfp":
        base = RUNS_ROOT / "deepfp_cf"
    else:
        base = Path(root) / key
    return base / "run_1" / f"M50_K{k}"


def load_method(key, cf, root, device):
    if key in ("rzf", "mrt"):
        return None, {}
    d = checkpoint_dir(key, cf.K, root)
    best = d / "best.pt"
    raw = torch.load(best, map_location="cpu", weights_only=False)
    args = raw["args"]
    if (raw["K"], args["steps"], args["batch_size"], args["seed"]) != (cf.K, 6000, 64, 42):
        raise ValueError(f"Wrong training metadata: {d}")
    if key not in R2_GRAPH and key != "deepfp":
        last = torch.load(d / "latest.pt", map_location="cpu", weights_only=False)
        if last["step"] != 6000 or last["best_val_wsr"] != raw["best_val_wsr"]:
            raise ValueError(f"Incomplete or inconsistent training: {d}")
    if key in R2_GRAPH:
        model = load_ska_du(d, cf, device)
        if key == "C0":
            model.graph_edge_mode = "serving"
            model.s_cfg["graph_edge_mode"] = "serving"
        elif key in ("C8", "C50"):
            mul = 1 if key == "C8" else 10
            model.s_cfg.update(graph_C_h_mul=mul, graph_C_eff_mul=mul)
        elif key != "ska":
            # Base multipliers are parsed as int. Apply the fractional layer
            # multiplier *after* parsing, so e.g. C=4 and C=12 remain exact.
            model.s_cfg.update(graph_C_h_mul=1, graph_C_eff_mul=1)
            model.graph_C_schedule = [R2_GRAPH[key] / cf.AP_limit] * model.n_layers
    elif key in ("deepfp", "deepfp_large"):
        if args["cf_hidden"] != (64 if key == "deepfp" else 130):
            raise ValueError("Wrong DeepFP-CF width")
        model = build_deepfp_cf(cf, args, device)
    else:
        if args["variant"] != key:
            raise ValueError(key)
        model = build_variant(Namespace(**args), cf, device)
    model.load_state_dict(raw["model_state_dict"], strict=True)
    return model.eval(), dict(checkpoint=str(best.resolve()), best_step=raw["step"],
                              validation=raw["best_val_wsr"],
                              sha256=hashlib.sha256(best.read_bytes()).hexdigest())


def head(key, model, h, s, alpha, p_max):
    if key == "rzf":
        v = init_v_rzf_B_fast(h, p_max, s, beta_mode="gram", gram_scale_factor=.01)
    elif key == "mrt":
        # h^H v convention, equal power among served users of each AP.
        directions = h / torch.linalg.vector_norm(h, dim=2, keepdim=True).clamp_min(1e-12)
        v = directions * (p_max / s.sum(-1).clamp_min(1)).sqrt()[:, :, None, None]
    elif key in ("deepfp", "deepfp_large"):
        v = model(h, s, P_max=p_max, user_weights=alpha)
    else:
        v = model(h, S=s, user_weights=alpha, return_aux=False)
    return _per_ap_leq_norm_B(_mask_by_S_B(v, s), p_max)


def check_and_score(cf, h, s, a, v):
    power = v.abs().square().sum((2, 3)).amax(1)
    leakage = (v * (1 - s.unsqueeze(2))).abs().flatten(1).amax(1)
    if (not torch.isfinite(v).all() or power.max() > cf.P_max * (1 + 1e-5)
            or leakage.max() > 1e-9):
        raise ValueError("Invalid beam, power or support")
    sinr = sinr_metric(cf, h, v, s, a, cf.noise_power)
    wsr = (torch.log2(1 + sinr.double()) * a.double()).sum(1)
    if not torch.isfinite(wsr).all():
        raise ValueError("Nonfinite WSR")
    return wsr, power, leakage


def count_params(key, model):
    if model is None:
        return 0, 0
    def count(ps):
        return sum(p.numel() * (2 if p.is_complex() else 1) for p in ps if p.requires_grad)
    total = count(model.parameters())
    if not hasattr(model, "v_sub_nets"):
        return total, total
    active = count(model.v_sub_nets.parameters())
    if getattr(model, "supplement_ablation", None) != "no_uw" and key != "no_uw":
        active += count(model.u_nets.parameters()) + count(model.w_nets.parameters())
    # Count the forward modules, retaining shared decoder rows for clamped outputs.
    return active, total
