"""Configurable sparse unfolding construction, forward hook, and CLI defaults.

CLI options include historical non-paper experiments. The model factory uses
the generic base by default and can construct a validating model class.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict

from .ska_du.model import SparseUnfoldingBeamformer

# Sparse unfolding defaults, including non-paper experimental settings.
SPARSE_UNFOLDING_DEFAULTS: Dict[str, Any] = {
    "n_layers": 4,
    "gnn_hidden_edge": 128,
    "gnn_hidden_node": 128,
    "u_agg": "max",
    "w_hidden": 64,
    "agg_mode": "max",
    "init_mode": "mrt",
    "graph_init": None,
    "prune_mode": "learned",
    "prune_C": 16,
    "prune_scorer_hidden": 64,
    "prune_warmup_steps": 0,
    "prune_entropy_weight": 0.0,
    "gate_hidden": 64,
    "gate_threshold": 0.5,
    "gate_cand_h_mul": 3,
    "gate_cand_eff_mul": 3,
    "gate_count_weight": 0.1,
    "gate_entropy_weight": 0.0,
    "gate_budget_frac": 0.8,
    "gate_topk_C": 24,
    "gate_global_B": 720,
    "prune_freeze_step": 0,
    "graph_C_h_mul": 3,
    "graph_C_eff_mul": 3,
    "graph_edge_mode": "physics",
    "graph_single_score": None,
    "graph_single_budget": 24,
    "graph_random_seed": None,
    "graph_refresh_every": 1,
    "graph_C_schedule": None,
    # R8: feed the per-UE weight alpha_k into U_GNN / W_DNN / V_GNN / EdgeScorer.
    # Default False = historical weight-blind model, legacy checkpoints unaffected.
    "use_user_weights": False,
    # Upgrade (Idea 1 / Idea 2 / Idea 3). All default to OFF / legacy values so
    # legacy checkpoints rebuild bit-exactly (missing=0 / unexpected=0).
    "phys_uw": False,
    "phys_grad_feat": False,
    "untie_layers": False,
    "zero_init_residual": False,
    "deep_supervision": False,
    "deep_supervision_weight": 0.3,
    "v_head_mode": "mlp",
}


def add_sparse_unfolding_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach the configurable sparse-unfolding model/pruning options to an existing parser."""
    d = SPARSE_UNFOLDING_DEFAULTS
    p.add_argument("--n_layers", type=int, default=d["n_layers"])
    p.add_argument("--gnn_hidden_edge", type=int, default=d["gnn_hidden_edge"])
    p.add_argument("--gnn_hidden_node", type=int, default=d["gnn_hidden_node"])
    p.add_argument("--u_agg", type=str, default=d["u_agg"], choices=["sum", "mean", "max", "attn"])
    p.add_argument("--w_hidden", type=int, default=d["w_hidden"])
    p.add_argument("--agg_mode", type=str, default=d["agg_mode"], choices=["sum", "mean", "max", "attn"])
    p.add_argument("--init_mode", type=str, default=d["init_mode"], choices=["mrt", "rzf", "rzf_fast"],
                   help="starting beamformer of the unfolding loop (default mrt = historical; "
                        "rzf_fast = GPU-batched 4x4 push-through RZF, Idea 2)")
    p.add_argument("--graph_init", type=str, default=d["graph_init"], choices=[None, "mrt", "rzf", "rzf_fast"],
                   help="beamformer used for the initial candidate-graph interference proxy; "
                        "defaults to --init_mode")

    p.add_argument("--prune_mode", type=str, default=d["prune_mode"],
                   choices=["heuristic", "learned", "gated", "gated_topk", "gumbel_topk",
                            "gated_global", "gated_global2"])
    p.add_argument("--prune_C", type=int, default=d["prune_C"])
    p.add_argument("--prune_scorer_hidden", type=int, default=d["prune_scorer_hidden"])
    p.add_argument("--prune_warmup_steps", type=int, default=d["prune_warmup_steps"])
    p.add_argument("--prune_entropy_weight", type=float, default=d["prune_entropy_weight"])

    p.add_argument("--gate_hidden", type=int, default=d["gate_hidden"])
    p.add_argument("--gate_threshold", type=float, default=d["gate_threshold"])
    p.add_argument("--gate_cand_h_mul", type=int, default=d["gate_cand_h_mul"])
    p.add_argument("--gate_cand_eff_mul", type=int, default=d["gate_cand_eff_mul"])
    p.add_argument("--gate_count_weight", type=float, default=d["gate_count_weight"])
    p.add_argument("--gate_entropy_weight", type=float, default=d["gate_entropy_weight"])
    p.add_argument("--gate_budget_frac", type=float, default=d["gate_budget_frac"])
    p.add_argument("--gate_topk_C", type=int, default=d["gate_topk_C"])
    p.add_argument("--gate_global_B", type=int, default=d["gate_global_B"])
    p.add_argument("--prune_freeze_step", type=int, default=d["prune_freeze_step"])
    p.add_argument("--graph_C_h_mul", type=int, default=d["graph_C_h_mul"])
    p.add_argument("--graph_C_eff_mul", type=int, default=d["graph_C_eff_mul"])
    p.add_argument("--graph_edge_mode", type=str, default=d["graph_edge_mode"],
                   choices=["physics", "random", "serving", "physics_single_budget",
                            "physics_joint_matched"],
                   help="physics = legacy TopC(|h|^2) ∪ TopC(eff) ∪ S; "
                        "random = equal-per-UE-edge-count uniform draw over non-serving APs (P1 control); "
                        "serving = service edges only (serving-only endpoint); "
                        "physics_single_budget = the joint rule with BOTH branches capped at "
                        "--graph_single_budget (P2's joint arm)")
    p.add_argument("--graph_single_score", type=str, default=d["graph_single_score"],
                   choices=[None, "channel", "interference"],
                   help="P2: use ONLY this score branch, at --graph_single_budget per UE "
                        "(None = off, normal behaviour)")
    p.add_argument("--graph_single_budget", type=int, default=d["graph_single_budget"],
                   help="P2 per-UE non-serving edge budget b_k shared by the single-score "
                        "arms and the joint arm (default 24 = the paper's C_h = C_eff)")
    p.add_argument("--graph_random_seed", type=int, default=d["graph_random_seed"],
                   help="seed for --graph_edge_mode random; fixed at eval so runs are reproducible")
    p.add_argument("--graph_refresh_every", type=int, default=d["graph_refresh_every"],
                   help="rebuild the edge mask every N layers (1 = every layer, current behavior)")
    p.add_argument("--graph_C_schedule", type=float, nargs="+", default=d["graph_C_schedule"],
                   help="per-layer multipliers applied to C_h/C_eff (len <= n_layers, last repeats); None = fixed budget")
    p.add_argument("--use_user_weights", action="store_true",
                   help="R8: feed the per-UE weight alpha_k into U_GNN/W_DNN/V_GNN/EdgeScorer "
                        "(default off = historical weight-blind model)")
    # ---- Upgrade (Idea 1 / Idea 2 / Idea 3), all default OFF / legacy ----
    p.add_argument("--phys_uw", action="store_true",
                   help="Idea 1: closed-form u_mmse/w_mmse base with a learned "
                        "multiplicative residual (default off = direct prediction)")
    p.add_argument("--phys_grad_feat", action="store_true",
                   help="Idea 1: append RMS-normalized B_grad + grad_interf edge "
                        "features to V_GNN (default off = historical 4N+4 input)")
    p.add_argument("--untie_layers", action="store_true",
                   help="Idea 2: per-layer U/W/V weights via ModuleList (same FLOPs, "
                        "Lx params; default off = tied weights)")
    p.add_argument("--zero_init_residual", action="store_true",
                   help="Idea 2: zero-init V_GNN edge_dec + learnable res_scale "
                        "(identity at step 0; default off)")
    p.add_argument("--deep_supervision", action="store_true",
                   help="Idea 2: auxiliary WSR loss over intermediate layers "
                        "(default off)")
    p.add_argument("--deep_supervision_weight", type=float,
                   default=d["deep_supervision_weight"],
                   help="Idea 2: weight of the deep-supervision auxiliary loss "
                        "(default 0.3)")
    p.add_argument("--v_head_mode", type=str, default=d["v_head_mode"],
                   choices=["mlp", "subproblem"],
                   help="Idea 3: 'mlp' = legacy V_GNN delta-v head; 'subproblem' = "
                        "neural-assisted 4x4 closed-form solver head")
    return p


def sparse_unfolding_namespace(**overrides) -> argparse.Namespace:
    """A namespace holding the sparse-unfolding defaults, for scripts that rebuild a
    model from a checkpoint's saved args or just need the defaults."""
    ns = argparse.Namespace(**SPARSE_UNFOLDING_DEFAULTS)
    for k, v in overrides.items():
        setattr(ns, k, v)
    return ns


def build_model(args, cfg, device, *, model_class=SparseUnfoldingBeamformer):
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
        "prune_mode": args.prune_mode,
        "prune_C": args.prune_C,
        "prune_scorer_hidden": args.prune_scorer_hidden,
        "prune_warmup_steps": args.prune_warmup_steps,
        "prune_entropy_weight": args.prune_entropy_weight,
        "gate_hidden": args.gate_hidden,
        "gate_threshold": args.gate_threshold,
        "gate_cand_h_mul": args.gate_cand_h_mul,
        "gate_cand_eff_mul": args.gate_cand_eff_mul,
        "gate_count_weight": args.gate_count_weight,
        "gate_entropy_weight": args.gate_entropy_weight,
        "gate_budget_frac": args.gate_budget_frac,
        "gate_topk_C": args.gate_topk_C,
        "gate_global_B": args.gate_global_B,
        "prune_freeze_step": args.prune_freeze_step,
        "graph_C_h_mul": args.graph_C_h_mul,
        "graph_C_eff_mul": args.graph_C_eff_mul,
        "graph_refresh_every": args.graph_refresh_every,
        "graph_C_schedule": args.graph_C_schedule,
        "init_mode": args.init_mode,
        "graph_init": args.graph_init,
        "graph_edge_mode": args.graph_edge_mode,
        "graph_random_seed": args.graph_random_seed,
        "graph_single_score": args.graph_single_score,
        "graph_single_budget": args.graph_single_budget,
        "use_user_weights": bool(getattr(args, "use_user_weights", False)),
        # Upgrade (Idea 1 / Idea 2 / Idea 3), all default OFF / legacy.
        "phys_uw": bool(getattr(args, "phys_uw", False)),
        "phys_grad_feat": bool(getattr(args, "phys_grad_feat", False)),
        "untie_layers": bool(getattr(args, "untie_layers", False)),
        "zero_init_residual": bool(getattr(args, "zero_init_residual", False)),
        "deep_supervision": bool(getattr(args, "deep_supervision", False)),
        "deep_supervision_weight": float(getattr(args, "deep_supervision_weight", 0.3)),
        "v_head_mode": str(getattr(args, "v_head_mode", None) or "mlp"),
    }
    return model_class(
        cf_network=cfg,
        n_layers=args.n_layers,
        s_cfg=s_cfg,
        noise_power=1.0,
    ).to(device)


def forward_fn(model, Hb_scaled, S_match, weights, cfg):
    V = model(
        Hb_scaled,
        S=S_match,
        user_weights=weights,
        return_aux=False,
    )
    extras = []
    # Idea 2 (deep supervision): weighted auxiliary -WSR over the
    # intermediate layers recorded in model.last_layer_vs (all but the last).
    # Weight of layer l is (l+1); normalized by the sum. Disabled by default.
    if bool(getattr(model, "deep_supervision", False)) and model.training:
        layer_vs = getattr(model, "last_layer_vs", None)
        if layer_vs:
            from cf_mimo.physics import cal_weighted_sum_rate
            lam_ds = float(getattr(model, "deep_supervision_weight", 0.3))
            if lam_ds > 0.0 and len(layer_vs) >= 2:
                aux_layers = layer_vs[:-1]
                denom = sum(float(l + 1) for l in range(len(aux_layers)))
                ds = 0.0
                for l, Vl in enumerate(aux_layers):
                    rates_l = cal_weighted_sum_rate(
                        cfg, Hb_scaled, Vl, S_match,
                        alpha=weights, noise_power=1.0,
                    )
                    ds = ds + float(l + 1) * rates_l.sum(dim=1).mean()
                extras.append(-lam_ds * ds / max(denom, 1e-12))
    # gated mode: explicit edge-cost penalty (+ optional gate entropy)
    # budget_hinge = mean over UEs of max(0, per-UE gate sum - budget): pressure
    # only while the user's gate sum exceeds gate_budget_frac x candidate count,
    # zero below — prunes to budget, never past it (run_9 over-prune fix).
    terms = getattr(model, "last_gate_loss_terms", None)
    if terms is not None:
        lam_count = float(getattr(model, "gate_count_weight", 0.0))
        lam_ent = float(getattr(model, "gate_entropy_weight", 0.0))
        if lam_count > 0.0 or lam_ent > 0.0:
            extras.append(lam_count * terms["budget_hinge"] + lam_ent * terms["entropy_cand_g"])
    else:
        # learned mode: optional entropy on scorer output (pre-existing behavior)
        lam = float(getattr(model, "prune_entropy_weight", 0.0))
        p = getattr(model, "last_gate_score", None)
        if lam > 0.0 and p is not None:
            eps = 1e-12
            ent = -(p * (p + eps).log() + (1.0 - p) * (1.0 - p + eps).log())
            extras.append(lam * ent.mean())
    if not extras:
        return V
    extra = extras[0]
    for e in extras[1:]:
        extra = extra + e
    return V, extra
