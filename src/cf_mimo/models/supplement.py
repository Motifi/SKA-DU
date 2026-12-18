"""TCOM variants. Keep experiment switches separate from the paper default."""
from __future__ import annotations

import torch

from cf_mimo.models.ska_du import SparseUnfoldingBeamformer
from cf_mimo.models.ska_du_entry import build_model


GNN = ("direct", "residual")
DEPTHS = {"L1": 1, "L2": 2, "L6": 6}
ABLATIONS = ("no_curvature", "no_gradient", "no_uw", "no_damping", "no_ds")
VARIANTS = GNN + tuple(DEPTHS) + ABLATIONS
R2_DEPTHS = {"L8": 8, "L10": 10}
R2_VARIANTS = (*R2_DEPTHS, "gat")
GATE = "L10_no_uw"
COMPACT = "ska_dgu"


def mix32(index):
    """32-bit integer permutation for reproducible priorities on CPU and CUDA."""
    x = ((index ^ (index >> 16)) * 0x7feb352d) & 0xffffffff
    x = ((x ^ (x >> 15)) * 0x846ca68b) & 0xffffffff
    return x ^ (x >> 16)


def user_priorities(start, batch, users, device, seed):
    ids = torch.arange(start * users, (start + batch) * users, device=device)
    return mix32(ids + seed).reshape(batch, users)


def branch_score(rule, h, v, serving, first, seed):
    """Compute only the requested branch. Random ranks exclude serving APs."""
    if rule == "channel":
        return (h.real.square() + h.imag.square()).sum(2)
    if rule == "interference":
        coupling = torch.einsum("bmnk,bmni->bmki", h.conj(), v).abs().square()
        return coupling.sum(3) - coupling.diagonal(dim1=2, dim2=3)
    if rule == "random":
        b, m, k = serving.shape
        start = first * m * k
        ids = torch.arange(start, start + b * m * k, device=h.device).view(b, m, k)
        # Disjoint stream from the extra-edge allocation. No batch-size dependence.
        return mix32((ids + seed) ^ 0x5a37c9d1).masked_fill(serving, -1)
    raise ValueError(rule)


class SKA_DGU(SparseUnfoldingBeamformer):
    """Untied MMSE/KKT model. C counts top APs per branch before union with S."""

    def __init__(self, cf_network, n_layers=4, graph_budget=24, *, graph_rule="dual",
                 control=None, s_cfg=None, noise_power=1.0, component="full"):
        if component not in ("full", "no_curvature", "no_damping", "no_gradient", "no_ds", "with_uw"):
            raise ValueError(component)
        cfg = dict(untie_layers=True, v_head_mode="subproblem", graph_edge_mode="physics",
                   graph_single_score=None, graph_C_schedule=None, prune_mode="heuristic",
                   init_mode="rzf_fast", use_user_weights=True, phys_uw=True, phys_grad_feat=True,
                   zero_init_residual=True, deep_supervision=True, deep_supervision_weight=.3,
                   u_agg="max", v_agg="max", w_hidden=64, graph_random_seed=42)
        cfg.update(s_cfg or {})
        if (type(n_layers) is not int or n_layers < 1 or not cfg["untie_layers"]
                or cfg["v_head_mode"] != "subproblem"
                or cfg["prune_mode"] != "heuristic" or cfg["graph_edge_mode"] != "physics"
                or cfg["graph_single_score"] is not None or cfg["graph_C_schedule"] is not None):
            raise ValueError("Use untied subproblem heads with an explicit fixed graph budget")
        cfg.update(supplement_ablation="none" if component == "with_uw" else "no_uw",
                   graph_refresh_every=n_layers)
        if component == "no_ds":
            cfg["deep_supervision_weight"] = 0.
        # Reproduce the paper initialization stream before moving to the device.
        super().__init__(cf_network, n_layers=n_layers, s_cfg=cfg, noise_power=noise_power)
        del self.u_net, self.w_net, self.v_net
        del self.v_nets
        if component != "with_uw":
            del self.u_nets, self.w_nets
        # Keep the MMSE-only switch independent of the V-head intervention.
        self.component = component
        if component in ("no_curvature", "no_damping", "no_gradient"):
            for sub in self.v_sub_nets:
                sub.supplement_ablation = component
        self.set_graph_budget(graph_budget)
        self.graph_rule = graph_rule
        self.sample_offset = 0
        if graph_rule != "dual":
            if graph_rule not in ("channel", "interference", "random") or not control:
                raise ValueError("Expected a calibrated graph rule")
            self.base_count = control["base"]
            self.extra_threshold = control["threshold"]
            if not (0 <= self.base_count < self.M and 0 <= self.extra_threshold <= 2**32):
                raise ValueError("Invalid control budget")

    def train(self, mode=True):
        # Restart the fixed validation panel on each evaluation.
        if not mode:
            self.sample_offset = 0
        return super().train(mode)

    def _control_mask(self, h, v, serving):
        b, m, k = serving.shape
        first = (self._train_step - 1) * b if self.training else self.sample_offset
        if not self.training:
            self.sample_offset += b
        seed = self.graph_random_seed if self.graph_random_seed is not None else 42
        score = branch_score(self.graph_rule, h, v, serving, first, seed)
        extra = user_priorities(first, b, k, h.device, seed) < self.extra_threshold
        # Use the same descending ranking for both adjacent budgets.
        idx = score.transpose(1, 2).topk(self.base_count + 1).indices
        mask = torch.zeros_like(serving)
        mask.scatter_(1, idx[:, :, :-1].transpose(1, 2), True)
        mask.scatter_(1, idx[:, :, -1].unsqueeze(1), extra.unsqueeze(1))
        return mask | serving

    def set_graph_budget(self, budget):
        if type(budget) is not int or not 0 <= budget <= self.M:
            raise ValueError(f"Expected integer C in [0, {self.M}]")
        self.graph_budget = budget
        self.s_cfg["graph_budget"] = budget

    @torch.no_grad()
    def _select_edge_mask(self, H, V, S_use, cand_mask, s_thr, layer_mul, C_h_mul, C_eff_mul):
        if self.graph_rule != "dual":
            mask = self._control_mask(H, V, S_use > s_thr)
            return mask if cand_mask is None else mask | cand_mask.bool()
        if self.graph_budget == 0:
            return self._serving_edge_mask(H, S_use, s_thr, cand_mask)
        if self.graph_budget == H.size(1):
            return torch.ones_like(S_use, dtype=torch.bool)
        factor = self.graph_budget / self.AP_limit
        return self._dynamic_edge_mask(H, V, S_use, cand_mask, factor, factor, s_thr)


def build_variant(args, cfg, device):
    variant = args.variant
    if variant not in (*VARIANTS, *R2_VARIANTS, GATE, COMPACT):
        raise ValueError(variant)
    if variant == "gat":
        from cf_mimo.models.bipartite_gat import BipartiteGAT
        return BipartiteGAT(N=cfg.N, P_max=cfg.P_max, AP_limit=cfg.AP_limit).to(device)
    if variant in GNN:
        from cf_mimo.models.blackbox_gnn import BlackBoxGNN
        return BlackBoxGNN(N=cfg.N, P_max=cfg.P_max, AP_limit=cfg.AP_limit,
                           residual=variant == "residual").to(device)

    def construct(**kwargs):
        if variant in (COMPACT, GATE):
            # Historical Gate args encode C via the paper multiplier.
            budget = getattr(args, "graph_budget", min(cfg.M, args.graph_C_h_mul * cfg.AP_limit))
            return SKA_DGU(graph_budget=budget, graph_rule=getattr(args, "graph_rule", "dual"),
                           control=getattr(args, "control", None),
                           component=getattr(args, "component", "full"), **kwargs)
        if variant in ABLATIONS and variant != "no_ds":
            kwargs["s_cfg"]["supplement_ablation"] = variant
        return SparseUnfoldingBeamformer(**kwargs)

    return build_model(args, cfg, device, model_class=construct)
