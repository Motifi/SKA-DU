"""TCOM variants. Keep experiment switches separate from the paper default."""
from __future__ import annotations

from cf_mimo.models.ska_du import SparseUnfoldingBeamformer
from cf_mimo.models.ska_du_entry import build_model


GNN = ("direct", "residual")
DEPTHS = {"L1": 1, "L2": 2, "L6": 6}
ABLATIONS = ("no_curvature", "no_gradient", "no_uw", "no_damping", "no_ds")
VARIANTS = GNN + tuple(DEPTHS) + ABLATIONS
R2_DEPTHS = {"L8": 8, "L10": 10}
R2_VARIANTS = (*R2_DEPTHS, "gat")


def build_variant(args, cfg, device):
    variant = args.variant
    if variant not in (*VARIANTS, *R2_VARIANTS):
        raise ValueError(variant)
    if variant == "gat":
        from cf_mimo.models.bipartite_gat import BipartiteGAT
        return BipartiteGAT(N=cfg.N, P_max=cfg.P_max, AP_limit=cfg.AP_limit).to(device)
    if variant in GNN:
        from cf_mimo.models.blackbox_gnn import BlackBoxGNN
        return BlackBoxGNN(N=cfg.N, P_max=cfg.P_max, AP_limit=cfg.AP_limit,
                           residual=variant == "residual").to(device)

    def construct(**kwargs):
        if variant in ABLATIONS and variant != "no_ds":
            kwargs["s_cfg"]["supplement_ablation"] = variant
        return SparseUnfoldingBeamformer(**kwargs)

    return build_model(args, cfg, device, model_class=construct)
