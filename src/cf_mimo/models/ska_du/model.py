# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn

# Shared head set for the sparse and dense graph models.
from .heads import (
    SUPPLEMENT_ABLATIONS,
    U_GNN,
    W_DNN,
    V_GNN,
    V_GNN_Subproblem,
    compute_wmmse_closed_form_and_grads,
)
from cf_mimo.physics import (
    build_graph_batched,
    init_v_mrt_B,
    _per_ap_leq_norm_B,
    _mask_by_S_B,
    safe_nan_to_num,
    _hk_vk_smatrix_B,
    _sinr_from_smatrix_B,
)
from cf_mimo.baselines.rzf import rzf_beamforming_fixedS_batch


# ----------------- Fast batched RZF init (Idea 2, §2.2) -----------------
def init_v_rzf_B_fast(
    H: torch.Tensor,          # [B, M, N, K] complex, noise-normalized
    P_max: float,
    S: torch.Tensor,          # [B, M, K] float/bool
    beta_mode: str = "gram",  # "gram" or "noise"
    gram_scale_factor: float = 0.01,
    noise_power: float = 1.0,
) -> torch.Tensor:
    """Vectorized batched RZF init via the 4x4 push-through identity.

    H_m (H_m^H H_m + beta I_K)^{-1} == (H_m H_m^H + beta I_N)^{-1} H_m, so the
    per-AP solve is always N x N (4x4 here) regardless of how many users the
    AP serves — all B*M APs solved in ONE torch.linalg.solve, zero Python
    loops. 50-100x faster than the CPU per-AP loop in _make_init("rzf").
    """
    B, M, N, K = H.shape
    dtype_c = H.dtype
    dtype_r = H.real.dtype

    S_mask = (S > 0.5).to(dtype_c).unsqueeze(2)           # [B, M, 1, K]
    H_masked = H * S_mask                                 # [B, M, N, K]

    # AP-side Gram: G_ap[b,m,n,n'] = sum_k H_masked * conj(H_masked)
    G_ap = torch.einsum("bmnk,bmjk->bmnj", H_masked, H_masked.conj())

    if beta_mode == "gram":
        # trace(H_m^H H_m) == trace(H_m H_m^H); Ka = active users of the AP
        Ka = (S > 0.5).sum(dim=-1, keepdim=True).clamp_min(1).to(dtype_r)
        tr = torch.diagonal(G_ap, dim1=-2, dim2=-1).real.sum(dim=-1, keepdim=True)
        beta = (float(gram_scale_factor) * (tr / Ka)).clamp_min(1e-8)
    else:
        beta = torch.full((B, M, 1), float(noise_power),
                          device=H.device, dtype=dtype_r)

    eye_N = torch.eye(N, device=H.device, dtype=dtype_c).view(1, 1, N, N)
    reg_G = G_ap + beta.unsqueeze(-1).to(dtype_c) * eye_N  # [B, M, N, N]

    V_raw = torch.linalg.solve(reg_G, H_masked)            # [B, M, N, K]
    V_raw = V_raw * S_mask
    return _per_ap_leq_norm_B(V_raw, P_max)


# ----------------- Learned edge scorer (pruning) -----------------
class EdgeScorer(nn.Module):
    """Scores every (m,k) edge from [Re h, Im h, Re v, Im v, S] (+ alpha_k when enabled)."""

    def __init__(self, N: int, hidden: int = 64, use_weights: bool = False):
        super().__init__()
        self.use_weights = bool(use_weights)
        d_in = 4 * N + 1 + (1 if self.use_weights else 0)
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )
        # start near 1 so early-training messages are barely attenuated
        nn.init.constant_(self.net[-1].bias, 2.0)

    def forward(self, H: torch.Tensor, V: torch.Tensor, S: torch.Tensor,
                alpha: torch.Tensor = None) -> torch.Tensor:
        # H, V: [B,M,N,K] complex; S: [B,M,K]; alpha: [B,K] -> p: [B,M,K]
        hr = H.real.permute(0, 1, 3, 2)          # [B,M,K,N]
        hi = H.imag.permute(0, 1, 3, 2)
        vr = V.real.permute(0, 1, 3, 2)
        vi = V.imag.permute(0, 1, 3, 2)
        feat = torch.cat([hr, hi, vr, vi, S.unsqueeze(-1).to(hr.dtype)], dim=-1)
        if self.use_weights:
            if alpha is None:
                a_e = torch.ones_like(hr[..., :1])
            else:
                B, M, K, _ = hr.shape
                a_e = alpha.to(hr.dtype).view(B, 1, K, 1).expand(B, M, K, 1)
            feat = torch.cat([feat, a_e], dim=-1)
        return torch.sigmoid(self.net(feat)).squeeze(-1)   # [B,M,K]


# ----------------- Gated edge pruning (physical candidates + neural gate) -----------------
GATE_CTX_DIM = 3  # user context: [Re u, Im u, w] from previous-layer U_GNN/W_DNN


class GateNet(nn.Module):
    """Soft per-edge gate with user-level context.

    Input: edge features [Re h, Im h, Re v, Im v, S] (4N+1) ⊕ user context (ctx_dim).
    """

    def __init__(self, N: int, ctx_dim: int = GATE_CTX_DIM, hidden: int = 64):
        super().__init__()
        d_in = 4 * N + 1 + ctx_dim
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )
        # start almost fully open so early-training messages are barely attenuated
        nn.init.constant_(self.net[-1].bias, 4.0)

    def forward(self, H, V, S_use, ctx, return_logits=False):
        # H, V: [B,M,N,K] complex; S_use: [B,M,K]; ctx: [B,K,ctx_dim] -> g: [B,M,K]
        B, M, _, K = H.shape
        hr = H.real.permute(0, 1, 3, 2)          # [B,M,K,N]
        hi = H.imag.permute(0, 1, 3, 2)
        vr = V.real.permute(0, 1, 3, 2)
        vi = V.imag.permute(0, 1, 3, 2)
        ctx_e = ctx.to(hr.dtype).unsqueeze(1).expand(B, M, K, -1)   # [B,M,K,ctx_dim]
        feat = torch.cat(
            [hr, hi, vr, vi, S_use.unsqueeze(-1).to(hr.dtype), ctx_e], dim=-1
        )
        out = self.net(feat).squeeze(-1)
        return out if return_logits else torch.sigmoid(out)


class PriorityNet(nn.Module):
    """Per-UE priority scalar for global edge-budget allocation.

    Takes per-UE context [Re u, Im u, w, log-energy] and emits a scalar p_k that
    shifts the score of every edge of UE k in the global top-B ranking, so the
    model can allocate more edges to higher-priority (weaker-channel) UEs.
    """

    def __init__(self, ctx_dim: int = 4, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ctx_dim, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        # ctx: [B,K,ctx_dim] -> p: [B,K]
        return self.net(ctx).squeeze(-1)


# ----------------- main module (Batched) -----------------
class SparseUnfoldingBeamformer(nn.Module):
    """Configurable unfolding beamformer for sparse-graph experiments.

    Association S is supplied externally. Graph construction, refresh,
    pruning and U/W/V heads remain configurable for historical experiments.
    Use SKA_DU for the validated paper configuration.
    """

    def __init__(
        self,
        cf_network,
        n_layers=4,
        s_cfg=None,
        noise_power=1.0,
    ):
        super().__init__()
        self.M = int(cf_network.M)
        self.N = int(cf_network.N)
        self.K = int(cf_network.K)
        self.P_max = float(getattr(cf_network, "P_max", 1.0))
        self.AP_limit = int(getattr(cf_network, "AP_limit", max(1, self.M // 3)))
        self.UE_limit = getattr(cf_network, "UE_limit", None)
        self.UE_limit = int(self.UE_limit) if self.UE_limit is not None else 0
        self.n_layers = int(n_layers)
        self.noise_power = float(noise_power)
        self.s_cfg = s_cfg or {}

        # ---- initialisation mode ----
        # init_mode  : starting beamformer of the unfolding loop
        # graph_init : beamformer used to build the *interference* proxy for the
        #              candidate graph (see _dynamic_edge_mask). Defaults to
        #              init_mode, i.e. exactly the historical behaviour.
        # Both default to "mrt" == current behaviour; "rzf" is opt-in.
        self.init_mode = str(self.s_cfg.get("init_mode") or "mrt")
        _gi = self.s_cfg.get("graph_init")
        self.graph_init = str(_gi) if _gi is not None else self.init_mode

        # ---- edge-selection mode (P1 ablation) ----
        # "physics" == historical heuristic: TopC(|h|^2) ∪ TopC(interference) ∪ S.
        # "random"  == equal-edge-count control: keeps every serving edge, then draws
        #              the SAME per-UE number of non-serving edges uniformly without
        #              replacement. Used to test whether *which* non-serving edges are
        #              chosen matters, as opposed to merely having more edges.
        # "serving" == service edges only (the serving-only endpoint). Implemented
        #              explicitly because the physics budget can NOT express it:
        #              _dynamic_edge_mask clamps C = min(M, max(1, round(mul*AP_limit))),
        #              so C_h_mul=0 yields C=1, not 0.
        self.graph_edge_mode = str(self.s_cfg.get("graph_edge_mode") or "physics")
        if self.graph_edge_mode not in ("physics", "random", "serving",
                                        "physics_single_budget",
                                        "physics_joint_matched"):
            raise ValueError(
                f"graph_edge_mode must be 'physics', 'random', 'serving', "
                f"'physics_single_budget' or 'physics_joint_matched', "
                f"got {self.graph_edge_mode!r}"
            )
        # Graph seed for the random mode. Training draws a fresh graph each forward
        # pass (the generator is seeded once, then advances); evaluation must fix it
        # so that a run is reproducible and so that several graph seeds can be
        # reported instead of one cherry-picked draw.
        self.graph_random_seed = self.s_cfg.get("graph_random_seed")
        self._graph_rng = None

        # Preserve the original unfolding defaults
        u_agg = self.s_cfg.get("u_agg", "max")
        u_use_attn = (u_agg == "attn")
        u_agg_mode = "max" if u_use_attn else u_agg

        v_agg = self.s_cfg.get("v_agg", "max")
        v_use_attn = (v_agg == "attn")
        v_agg_mode = "max" if v_use_attn else v_agg

        # ---- R8: weight-aware heads ----
        # False (default) reproduces the historical weight-blind model exactly:
        # no extra parameters, no extra edge features, legacy checkpoints load
        # with missing=0 / unexpected=0.
        self.use_user_weights = bool(self.s_cfg.get("use_user_weights", False))

        # ---- Upgrade (Idea 1 / Idea 2 / Idea 3): physics-informed heads ----
        # All default to OFF / legacy behaviour. Legacy checkpoints (which lack
        # these keys) rebuild bit-exactly: same module classes, same input dims,
        # missing=0 / unexpected=0.
        self.phys_uw = bool(self.s_cfg.get("phys_uw", False))
        self.phys_grad_feat = bool(self.s_cfg.get("phys_grad_feat", False))
        self.zero_init_residual = bool(self.s_cfg.get("zero_init_residual", False))
        self.untie_layers = bool(self.s_cfg.get("untie_layers", False))
        self.v_head_mode = str(self.s_cfg.get("v_head_mode") or "mlp")
        if self.v_head_mode not in ("mlp", "subproblem"):
            raise ValueError(
                f"v_head_mode must be 'mlp' or 'subproblem', got {self.v_head_mode!r}"
            )
        # ---- supplement component ablations (forward-only switches) ----
        # One string selects which single paper component is removed for the
        # supplement's component study: "none" (full model), "no_curvature",
        # "no_gradient", "no_uw" or "no_damping". The switches change forward
        # behaviour only: the parameter set and every state-dict key are
        # identical, so one checkpoint layout serves all arms and legacy
        # checkpoints still load with strict=True. "none" reproduces the
        # pre-switch code path exactly. The deep-supervision ablation is NOT
        # handled here -- set deep_supervision_weight=0 in the training entry.
        ablation = self.s_cfg.get("supplement_ablation", "none")
        if ablation not in SUPPLEMENT_ABLATIONS:
            raise ValueError(
                f"supplement_ablation must be one of {SUPPLEMENT_ABLATIONS}, "
                f"got {ablation!r}"
            )
        self.supplement_ablation = str(ablation)
        self.deep_supervision = bool(self.s_cfg.get("deep_supervision", False))
        self.deep_supervision_weight = float(self.s_cfg.get("deep_supervision_weight", 0.3))

        self.u_net = self._make_u_net(
            u_agg_mode, u_use_attn,
            use_weights=self.use_user_weights, phys_uw=self.phys_uw,
        )

        self.w_net = self._make_w_net(
            use_weights=self.use_user_weights, phys_uw=self.phys_uw,
        )

        self.v_net = self._make_v_net(
            v_agg_mode, v_use_attn,
            use_weights=self.use_user_weights,
            phys_grad_feat=self.phys_grad_feat,
            zero_init_residual=self.zero_init_residual,
        )

        # Idea 2 (untie): per-layer copies. Same FLOPs / latency as tied, Lx
        # params. The shared u_net/w_net/v_net above stay as (unused) legacy
        # aliases so legacy state-dict keys are always present.
        if self.untie_layers:
            self.u_nets = nn.ModuleList([
                self._make_u_net(
                    u_agg_mode, u_use_attn,
                    use_weights=self.use_user_weights, phys_uw=self.phys_uw,
                )
                for _ in range(self.n_layers)
            ])
            self.w_nets = nn.ModuleList([
                self._make_w_net(
                    use_weights=self.use_user_weights, phys_uw=self.phys_uw,
                )
                for _ in range(self.n_layers)
            ])
            self.v_nets = nn.ModuleList([
                self._make_v_net(
                    v_agg_mode, v_use_attn,
                    use_weights=self.use_user_weights,
                    phys_grad_feat=self.phys_grad_feat,
                    zero_init_residual=self.zero_init_residual,
                )
                for _ in range(self.n_layers)
            ])

        # Idea 3 (subproblem head): neural-assisted 4x4 closed-form solver.
        # Built alongside (not instead of) v_net so legacy keys never vanish.
        # Tied mode shares one head; untied mode keeps one per layer.
        if self.v_head_mode == "subproblem":
            if self.untie_layers:
                self.v_sub_nets = nn.ModuleList([
                    V_GNN_Subproblem(
                        N=self.N,
                        hidden_edge=int(self.s_cfg.get("v_hidden_edge", 128)),
                        hidden_node=int(self.s_cfg.get("v_hidden_node", 128)),
                        agg_mode=v_agg_mode,
                        supplement_ablation=self.supplement_ablation,
                    )
                    for _ in range(self.n_layers)
                ])
            else:
                self.v_sub_net = V_GNN_Subproblem(
                    N=self.N,
                    hidden_edge=int(self.s_cfg.get("v_hidden_edge", 128)),
                    hidden_node=int(self.s_cfg.get("v_hidden_node", 128)),
                    agg_mode=v_agg_mode,
                    supplement_ablation=self.supplement_ablation,
                )

        # NOTE: two index-embedding layers (ap_emb_layer / ue_emb_layer, 16*(M+K)
        # parameters) used to be declared here for interface parity with an older
        # revision, but they were never read in forward(). They were removed so
        # that the reported parameter count reflects only modules that actually
        # participate in the computation. Checkpoints written before this change
        # still load: load_weights() filters state-dict keys by name/shape, and
        # the stale embedding keys are simply dropped.

        # ---- learned edge pruning config ----
        self.prune_mode = str(self.s_cfg.get("prune_mode", "heuristic"))
        self.prune_C = int(self.s_cfg.get("prune_C", 16))
        self.prune_scorer_hidden = int(self.s_cfg.get("prune_scorer_hidden", 64))
        self.prune_warmup_steps = int(self.s_cfg.get("prune_warmup_steps", 0))
        self.prune_entropy_weight = float(self.s_cfg.get("prune_entropy_weight", 0.0))
        if self.prune_mode == "learned":
            self.edge_scorer = EdgeScorer(N=self.N, hidden=self.prune_scorer_hidden,
                                          use_weights=self.use_user_weights)
        # ---- gated edge pruning config ----
        self.gate_hidden = int(self.s_cfg.get("gate_hidden", 64))
        self.gate_threshold = float(self.s_cfg.get("gate_threshold", 0.5))
        self.gate_cand_h_mul = int(self.s_cfg.get("gate_cand_h_mul", 3))
        self.gate_cand_eff_mul = int(self.s_cfg.get("gate_cand_eff_mul", 3))
        self.gate_count_weight = float(self.s_cfg.get("gate_count_weight", 0.1))
        self.gate_entropy_weight = float(self.s_cfg.get("gate_entropy_weight", 0.0))
        self.gate_budget_frac = float(self.s_cfg.get("gate_budget_frac", 0.8))
        self.gate_topk_C = int(self.s_cfg.get("gate_topk_C", 24))
        self.gate_global_B = int(self.s_cfg.get("gate_global_B", 720))
        self.prune_freeze_step = int(self.s_cfg.get("prune_freeze_step", 0))
        if self.prune_mode in ("gated", "gated_topk", "gumbel_topk", "gated_global", "gated_global2"):
            self.gate_net = GateNet(N=self.N, hidden=self.gate_hidden)
        if self.prune_mode == "gated_global2":
            self.priority_net = PriorityNet(ctx_dim=4, hidden=self.gate_hidden)
        # ---- P2: single-score edge selection ----
        # The joint rule unions two scores: channel power |h_{m,k}|^2 and the
        # cross-user interference sum_i!=k |h_{m,k}^H v_{m,i}|^2. P2 asks whether
        # that union actually carries complementary information, so it must be
        # possible to run each branch ALONE at the same per-UE budget.
        # graph_single_score: None = off; "channel" | "interference" = use only
        # that branch. graph_single_budget sets the per-UE non-serving budget b_k
        # for both the single-score variants AND the joint rule, so the
        # comparison is budget-matched by construction.
        self.graph_single_score = self.s_cfg.get("graph_single_score")
        if self.graph_single_score not in (None, "channel", "interference"):
            raise ValueError(
                "graph_single_score must be None, 'channel' or 'interference', "
                f"got {self.graph_single_score!r}"
            )
        self.graph_single_budget = int(
            self.s_cfg.get("graph_single_budget", 3 * self.AP_limit)
        )
        # ---- per-layer edge-budget schedule (heuristic mode) ----
        # graph_C_schedule: list of per-layer multipliers applied to C_h/C_eff.
        # None = no schedule (identical to current fixed-budget behavior).
        sched = self.s_cfg.get("graph_C_schedule", None)
        self.graph_C_schedule = None
        if sched is not None:
            if isinstance(sched, str):
                sched = [float(x) for x in sched.replace(" ", "").split(",") if x != ""]
            self.graph_C_schedule = [float(x) for x in sched]
            if len(self.graph_C_schedule) < self.n_layers:
                self.graph_C_schedule += [self.graph_C_schedule[-1]] * (
                    self.n_layers - len(self.graph_C_schedule)
                )
        # observability (updated in forward)
        self.last_gate_score = None
        self.last_edge_mask = None
        self.last_edge_stats = None
        self.last_cand_mask = None
        self.last_gate_loss_terms = None
        self.last_gate_stats_line = None
        # Idea 2 (deep supervision): per-layer projected V^{(l)} snapshots,
        # collected in forward() when deep_supervision=True. forward_fn reads
        # them to build the auxiliary WSR loss. None in legacy mode.
        self.last_layer_vs = None
        self._train_step = 0

    # ---- Upgrade (Idea 2) head factories ----
    # One place that knows how a U/W/V head is built from the current s_cfg,
    # so the tied module and every untied per-layer copy are constructed
    # identically (same widths, same flags, independent weights).
    def _make_u_net(self, u_agg_mode, u_use_attn, use_weights, phys_uw):
        return U_GNN(
            N=self.N,
            hidden_edge=int(self.s_cfg.get("u_hidden_edge", 128)),
            hidden_user=int(self.s_cfg.get("u_hidden_user", 128)),
            agg_mode=u_agg_mode,
            use_attn=u_use_attn,
            use_weights=use_weights,
            phys_uw=phys_uw,
        )

    def _make_w_net(self, use_weights, phys_uw):
        return W_DNN(
            hidden=int(self.s_cfg.get("w_hidden", 64)),
            use_weights=use_weights,
            phys_uw=phys_uw,
        )

    def _make_v_net(self, v_agg_mode, v_use_attn, use_weights,
                    phys_grad_feat, zero_init_residual):
        return V_GNN(
            N=self.N,
            hidden_edge=int(self.s_cfg.get("v_hidden_edge", 128)),
            hidden_node=int(self.s_cfg.get("v_hidden_node", 128)),
            agg_mode=v_agg_mode,
            use_attn=v_use_attn,
            use_residual=True,
            use_weights=use_weights,
            phys_grad_feat=phys_grad_feat,
            zero_init_residual=zero_init_residual,
        )

    def _layer_budget_mul(self, layer: int) -> float:
        """Per-layer multiplier for the heuristic edge budget (1.0 = no schedule)."""
        if not self.graph_C_schedule:
            return 1.0
        idx = min(int(layer), len(self.graph_C_schedule) - 1)
        return float(self.graph_C_schedule[idx])

    @torch.no_grad()
    def _select_edge_mask(
        self,
        H: torch.Tensor,
        V: torch.Tensor,
        S_use: Optional[torch.Tensor],
        cand_mask: Optional[torch.Tensor],
        s_thr: float,
        layer_mul: float,
        C_h_mul: int,
        C_eff_mul: int,
    ) -> torch.Tensor:
        """Select the message-passing edge mask for the configured mode.

        SINGLE source of truth for the mode dispatch. It is called both when the
        graph is first built and whenever `graph_refresh_every` triggers a
        rebuild.

        Why this method exists: the refresh site used to call
        `_dynamic_edge_mask` unconditionally. With `refresh_every <= n_layers-1`
        the guard `(layer < n_layers-1) and ((layer+1) % refresh_every == 0)`
        DOES fire, so the graph silently reverted to the LEGACY PHYSICS rule
        after the first refresh -- ignoring both `graph_edge_mode` and
        `graph_single_score`. Consequences would have been severe and silent:
        a `random` control stops being random partway through training, and a P2
        single-score arm quietly becomes the joint arm. Note the argparse default
        for `--graph_refresh_every` is 1, so this path is the DEFAULT behaviour,
        not an exotic setting. Keeping one dispatch is what stops the two call
        sites from diverging again.
        """
        if self.graph_single_score is not None:
            # P2: one score branch only, at the b_k the joint rule would use.
            return self._single_score_mask(
                H, V, S_use, self.graph_single_score,
                self.graph_single_budget, s_thr=s_thr, cand_mask=cand_mask,
            )
        if self.graph_edge_mode == "serving":
            # serving-only endpoint: service edges only, no candidate budget.
            return self._serving_edge_mask(H, S_use, s_thr=s_thr, cand_mask=cand_mask)
        if self.graph_edge_mode == "physics_single_budget":
            # P2's union-of-branches joint arm. NOT edge-count matched: it keeps
            # between b_k and 2*b_k non-serving edges per UE.
            return self._physics_single_budget_mask(
                H, V, S_use, self.graph_single_budget,
                s_thr=s_thr, cand_mask=cand_mask,
            )
        if self.graph_edge_mode == "physics_joint_matched":
            # P2's budget-MATCHED joint arm: both scores, exactly b_k edges.
            return self._physics_joint_matched_mask(
                H, V, S_use, self.graph_single_budget,
                s_thr=s_thr, cand_mask=cand_mask,
            )
        if self.graph_edge_mode == "random":
            # P1 control: same per-UE edge budget, physics replaced by a
            # uniform draw over non-serving APs.
            return self._random_edge_mask(
                H, V, S_use, cand_mask=cand_mask,
                C_h_mul=C_h_mul * layer_mul, C_eff_mul=C_eff_mul * layer_mul,
                s_thr=s_thr,
            )
        return self._dynamic_edge_mask(
            H, V, S_use, cand_mask=cand_mask,
            C_h_mul=C_h_mul * layer_mul, C_eff_mul=C_eff_mul * layer_mul,
            s_thr=s_thr,
        )

    @torch.no_grad()
    def _dynamic_edge_mask(
        self,
        H: torch.Tensor,
        V: torch.Tensor,
        S_use: Optional[torch.Tensor],
        cand_mask: Optional[torch.Tensor] = None,
        C_h_mul: int = 3,
        C_eff_mul: int = 3,
        s_thr: float = 0.01,
    ) -> torch.Tensor:
        """
        Original heuristic candidate graph:
        TopC(|h|^2) ∪ TopC(|h^H v|^2) ∪ {S_use > s_thr} ∪ cand_mask
        """
        B, M, N, K = H.shape
        device = H.device

        ap_limit = int(self.AP_limit)
        C_h = min(M, max(1, int(round(float(C_h_mul) * ap_limit))))
        C_eff = min(M, max(1, int(round(float(C_eff_mul) * ap_limit))))

        # 1) Top-C by channel power |h|^2
        power_bmk = (H.real ** 2 + H.imag ** 2).sum(dim=2)  # [B,M,K]
        _, idx_h = torch.topk(power_bmk.transpose(1, 2), k=C_h, dim=2)  # [B,K,C_h]

        mask = torch.zeros(B, M, K, device=device, dtype=torch.bool)
        b_idx = torch.arange(B, device=device).view(B, 1, 1).expand(B, K, C_h)
        k_idx = torch.arange(K, device=device).view(1, K, 1).expand(B, K, C_h)
        mask[b_idx, idx_h, k_idx] = True

        # 2) Top-C by cross-user effective interference sum_{i != k} |h_{m,k}^H v_{m,i}|^2
        #    (the old diagonal |h_{m,k}^H v_{m,k}|^2 was a no-op: V is S-masked, so it is
        #     zero on every non-service edge and only re-selects service edges already in S)
        A = torch.einsum("bmnk,bmni->bmki", H.conj(), V)   # [B,M,K,K]: A[m,k,i] = h_{m,k}^H v_{m,i}
        eff_all = A.abs().pow(2)                            # [B,M,K,K]
        diag = torch.diagonal(eff_all, dim1=2, dim2=3)      # [B,M,K]
        eff_bmk = eff_all.sum(dim=3) - diag                 # [B,M,K] total interference m->k
        _, idx_e = torch.topk(eff_bmk.transpose(1, 2), k=C_eff, dim=2)

        b_idx = torch.arange(B, device=device).view(B, 1, 1).expand(B, K, C_eff)
        k_idx = torch.arange(K, device=device).view(1, K, 1).expand(B, K, C_eff)
        mask[b_idx, idx_e, k_idx] = True

        # 3) Always include service edges
        if S_use is not None:
            mask |= (S_use > float(s_thr))

        # 4) Optional external candidate mask
        if cand_mask is not None:
            mask |= cand_mask.to(device=device, dtype=torch.bool)

        return mask

    @torch.no_grad()
    def _single_score_mask(
        self,
        H: torch.Tensor,
        V: torch.Tensor,
        S_use: Optional[torch.Tensor],
        score: str,
        budget: int,
        s_thr: float = 0.01,
        cand_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """P2 variant: one score branch only, at a per-UE budget matched to the
        joint rule.

        score="channel"      -> Top-b_k by |h_{m,k}|^2              (the C_h branch)
        score="interference" -> Top-b_k by sum_{i!=k} |h_{m,k}^H v_{m,i}|^2
                                                                     (the C_eff branch)

        Both union every serving edge. `budget` is the SAME b_k the joint rule
        uses, so the three variants place an identical number of edges per UE.

        The two score definitions are copied verbatim from _dynamic_edge_mask --
        in particular the interference term sums over i != k rather than using
        the (no-op) diagonal, so the single-score arms are exactly the branches
        the joint rule unions.
        """
        if score not in ("channel", "interference"):
            raise ValueError(f"score must be 'channel' or 'interference', got {score!r}")

        B, M, _, K = H.shape
        if S_use is not None:
            serving = (S_use > float(s_thr))
        else:
            serving = torch.zeros(B, M, K, device=H.device, dtype=torch.bool)

        sc = self._physics_branch_scores(H, V)
        return self._ranked_nonserving_mask(sc[score], serving, budget, cand_mask)

    @torch.no_grad()
    def _physics_branch_scores(
        self, H: torch.Tensor, V: torch.Tensor
    ):
        """The two scores the joint rule ranks by, as [B,M,K] tensors.

        channel      : |h_{m,k}|^2
        interference : sum_{i != k} |h_{m,k}^H v_{m,i}|^2
                       (cross-user interference; the diagonal is a no-op because
                        V is S-masked, so it is excluded exactly as the historical
                        rule does)
        """
        A = torch.einsum("bmnk,bmni->bmki", H.conj(), V)        # [B,M,K,K]
        eff_all = A.abs().pow(2)
        diag = torch.diagonal(eff_all, dim1=2, dim2=3)
        return {
            "channel": (H.real ** 2 + H.imag ** 2).sum(dim=2),   # [B,M,K]
            "interference": eff_all.sum(dim=3) - diag,           # [B,M,K]
        }

    @torch.no_grad()
    def _ranked_nonserving_mask(
        self,
        score_bmk: torch.Tensor,
        serving: torch.Tensor,
        budget: int,
        cand_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Union of serving edges with the Top-`budget` NON-serving edges by score.

        This is the common form shared by the P2 arms. Note it differs from
        _dynamic_edge_mask in one deliberate way: the historical rule ranks all M
        APs and only then unions S, so a serving AP can consume a Top-C slot.
        Here serving APs are excluded from the ranking first, which makes the
        per-UE non-serving budget exactly `budget` and makes the joint rule the
        literal union of its two branches.
        """
        B, M, K = score_bmk.shape
        device = score_bmk.device
        b_k = max(0, min(int(budget), M))

        if cand_mask is not None:
            allowed = cand_mask.to(device=device, dtype=torch.bool) & ~serving
        else:
            allowed = ~serving

        mask = serving.clone()
        if b_k == 0:
            return mask

        s_masked = score_bmk.masked_fill(~allowed, float("-inf"))
        vals, idx = torch.topk(s_masked.transpose(1, 2), k=b_k, dim=2)   # [B,K,b_k]
        n_bad = int((~torch.isfinite(vals)).sum().item())
        if n_bad:
            raise RuntimeError(
                f"only {int(allowed.sum())} non-serving slots available but "
                f"b_k={b_k} requested ({n_bad} empty slots)"
            )
        b_idx = torch.arange(B, device=device).view(B, 1, 1).expand(B, K, b_k)
        k_idx = torch.arange(K, device=device).view(1, K, 1).expand(B, K, b_k)
        mask[b_idx, idx, k_idx] = True
        return mask

    @torch.no_grad()
    def _physics_single_budget_mask(
        self,
        H: torch.Tensor,
        V: torch.Tensor,
        S_use: Optional[torch.Tensor],
        budget: int,
        s_thr: float = 0.01,
        cand_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """P2's joint arm: union of both branches, each capped at `budget`.

        Identical in form to the single-score arms, so
        joint == channel_arm | interference_arm holds exactly.
        """
        B, M, _, K = H.shape
        if S_use is not None:
            serving = (S_use > float(s_thr))
        else:
            serving = torch.zeros(B, M, K, device=H.device, dtype=torch.bool)
        sc = self._physics_branch_scores(H, V)
        m_ch = self._ranked_nonserving_mask(sc["channel"], serving, budget, cand_mask)
        m_if = self._ranked_nonserving_mask(sc["interference"], serving, budget, cand_mask)
        return m_ch | m_if

    @torch.no_grad()
    def _physics_joint_matched_mask(
        self,
        H: torch.Tensor,
        V: torch.Tensor,
        S_use: Optional[torch.Tensor],
        budget: int,
        s_thr: float = 0.01,
        cand_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """P2's BUDGET-MATCHED joint arm: exactly `budget` non-serving edges.

        `_physics_single_budget_mask` returns the UNION of two Top-`budget`
        rankings, so it keeps between `budget` and `2*budget` non-serving edges.
        Compared against the channel-only / interference-only arms it therefore
        has MORE edges, and any WSR advantage it shows could be explained by
        edge count alone -- precisely the confound P2 exists to remove.

        Here an edge is promoted if EITHER criterion ranks it highly, but the
        total is truncated to `budget`: both rankings are converted to ranks
        (0 = strongest), an edge's combined rank is the BETTER of its two ranks,
        and the `budget` smallest combined ranks are kept. The rule still
        consumes both scores, yet the per-UE non-serving count is exactly
        `budget`, identical to both single-score arms.

        Cost relative to a single-score arm: both branch scores plus two argsort
        passes instead of one score and one topk. That is the price of a
        budget-matched comparison and is reported as such. This is an
        EXPERIMENTAL control, NOT the deployed configuration -- the deployed
        rule remains `physics` (the historical union rule).
        """
        B, M, _, K = H.shape
        device = H.device
        if S_use is not None:
            serving = (S_use > float(s_thr))
        else:
            serving = torch.zeros(B, M, K, device=device, dtype=torch.bool)

        b_k = max(0, min(int(budget), M))
        mask = serving.clone()
        if b_k == 0:
            return mask

        if cand_mask is not None:
            allowed = cand_mask.to(device=device, dtype=torch.bool) & ~serving
        else:
            allowed = ~serving

        sc = self._physics_branch_scores(H, V)

        combined = None
        ar = torch.arange(M, device=device).view(1, M, 1).expand(B, M, K)
        for key in ("channel", "interference"):
            s = sc[key].masked_fill(~allowed, float("-inf"))
            order = torch.argsort(s, dim=1, descending=True)   # position -> AP index
            rank = torch.empty_like(order)
            rank.scatter_(1, order, ar)                        # AP index -> rank
            rank = rank.float().masked_fill(~allowed, float("inf"))
            combined = rank if combined is None else torch.minimum(combined, rank)

        vals, idx = torch.topk(combined.transpose(1, 2), k=b_k, dim=2,
                               largest=False)                  # [B,K,b_k]
        n_bad = int((~torch.isfinite(vals)).sum().item())
        if n_bad:
            raise RuntimeError(
                f"only {int(allowed.sum())} non-serving slots available but "
                f"b_k={b_k} requested ({n_bad} empty slots)"
            )
        b_idx = torch.arange(B, device=device).view(B, 1, 1).expand(B, K, b_k)
        k_idx = torch.arange(K, device=device).view(1, K, 1).expand(B, K, b_k)
        mask[b_idx, idx, k_idx] = True
        return mask

    @torch.no_grad()
    def _serving_edge_mask(
        self,
        H: torch.Tensor,
        S_use: Optional[torch.Tensor],
        s_thr: float = 0.01,
        cand_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Service edges only -- the serving-only endpoint of the P1 ablation.

        Exists as an explicit mode because the physics budget cannot express a
        zero candidate set: _dynamic_edge_mask computes
        C = min(M, max(1, round(mul * AP_limit))), so any mul (including 0)
        yields C >= 1.
        """
        B, M, _, K = H.shape
        if S_use is not None:
            mask = (S_use > float(s_thr)).clone()
        else:
            mask = torch.zeros(B, M, K, device=H.device, dtype=torch.bool)
        if cand_mask is not None:
            mask |= cand_mask.to(device=H.device, dtype=torch.bool)
        return mask

    @torch.no_grad()
    def _non_serving_count(
        self,
        H: torch.Tensor,
        V: torch.Tensor,
        S_use: Optional[torch.Tensor],
        s_thr: float = 0.01,
        cand_mask: Optional[torch.Tensor] = None,
        C_h_mul: int = 3,
        C_eff_mul: int = 3,
    ) -> torch.Tensor:
        """Per-(batch,UE) number of NON-serving edges the physics rule selects.

        This is the b_k that the random control must match exactly. Returns
        [B,K] int64. Counted on the same candidate set the physics rule sees, so
        cand_mask is honoured if supplied.
        """
        phys = self._dynamic_edge_mask(
            H, V, None,
            cand_mask=cand_mask,
            C_h_mul=C_h_mul, C_eff_mul=C_eff_mul, s_thr=s_thr,
        )
        if S_use is not None:
            serving = (S_use > float(s_thr))
        else:
            serving = torch.zeros_like(phys)
        return (phys & ~serving).sum(dim=1).to(torch.int64)

    def _random_edge_generator(self, device):
        """RNG for the random edge mode.

        Training re-draws the graph on every forward pass (the generator
        advances). Evaluation re-seeds on every forward pass, so a given
        (checkpoint, graph_random_seed) pair always yields the SAME graph:
        eval must be reproducible, and several graph seeds are reported rather
        than one cherry-picked draw.

        Kept off the global RNG so enabling this mode cannot perturb the
        reproducibility contract of generate_map_with_fades / gen_channel.
        """
        seed = 0 if self.graph_random_seed is None else int(self.graph_random_seed)
        if self._graph_rng is None or self._graph_rng.device != device:
            self._graph_rng = torch.Generator(device=device)
            self._graph_rng.manual_seed(seed)
        elif not self.training:
            # eval: restart the stream so each forward pass is identical
            self._graph_rng.manual_seed(seed)
        return self._graph_rng

    @torch.no_grad()
    def _random_edge_mask(
        self,
        H: torch.Tensor,
        V: torch.Tensor,
        S_use: Optional[torch.Tensor],
        s_thr: float = 0.01,
        cand_mask: Optional[torch.Tensor] = None,
        C_h_mul: int = 3,
        C_eff_mul: int = 3,
    ) -> torch.Tensor:
        """Equal-edge-count random control for the physics rule.

        Keeps EVERY serving edge (S > s_thr), then, per UE, draws exactly b_k
        non-serving APs uniformly WITHOUT replacement, where b_k is the number of
        non-serving edges the physics rule selected for that same UE. Matching is
        therefore per-sample and per-UE, not merely a global average.

        cand_mask (if given) restricts the draw to the same candidate set the
        physics rule uses; serving edges are always kept regardless.
        """
        B, M, _, K = H.shape
        device = H.device
        g = self._random_edge_generator(device)

        b_k = self._non_serving_count(
            H, V, S_use, s_thr=s_thr, cand_mask=cand_mask,
            C_h_mul=C_h_mul, C_eff_mul=C_eff_mul,
        )                                                    # [B,K]

        if S_use is not None:
            mask = (S_use > float(s_thr)).clone()
        else:
            mask = torch.zeros(B, M, K, device=device, dtype=torch.bool)

        if cand_mask is not None:
            allowed = cand_mask.to(device=device, dtype=torch.bool) & ~mask
        else:
            allowed = ~mask

        # Random priority per (b,m,k); take the top b_k among allowed APs. This is
        # an exact uniform sample without replacement, and is vectorised over the
        # whole batch. Disallowed APs get -inf so they can never be drawn.
        prio = torch.rand(B, M, K, device=device, generator=g)
        prio = prio.masked_fill(~allowed, float("-inf"))
        order = torch.argsort(prio, dim=1, descending=True)  # [B,M,K]

        rank = torch.empty(B, M, K, device=device, dtype=torch.long)
        rank.scatter_(1, order, torch.arange(M, device=device).view(1, M, 1).expand(B, M, K))
        take = rank < b_k.view(B, 1, K)
        mask |= take

        return mask

    def _learned_edge_mask(self, H, V, S_use, C: int, alpha=None):
        """Learned pruning: per UE keep Top-C by scorer output, always ∪ service edges.
        Returns (mask [B,M,K] bool, p [B,M,K]) with p differentiable."""
        B, M, _, K = H.shape
        device = H.device
        p = self.edge_scorer(H, V, S_use, alpha=alpha)       # [B,M,K]
        C_actual = min(M, max(1, int(C)))

        _, idx = torch.topk(p.transpose(1, 2), k=C_actual, dim=2)   # [B,K,C]
        mask = torch.zeros(B, M, K, device=device, dtype=torch.bool)
        b_idx = torch.arange(B, device=device).view(B, 1, 1).expand(B, K, C_actual)
        k_idx = torch.arange(K, device=device).view(1, K, 1).expand(B, K, C_actual)
        mask[b_idx, idx, k_idx] = True

        s_thr = float(self.s_cfg.get("graph_s_thr", 0.01))
        mask |= (S_use > s_thr)                              # sacred: keep service edges
        return mask, p

    @torch.no_grad()
    def _record_mask_stats(self, edge_mask: torch.Tensor, S_use: torch.Tensor, s_thr: float):
        self.last_edge_mask = edge_mask.detach()
        kept = edge_mask.sum(dim=1).float()                 # [B,K]
        s_cnt = (S_use > s_thr).sum(dim=1).float()
        self.last_edge_stats = {
            "edges_per_ue": float(kept.mean().item()),
            "s_edges_per_ue": float(s_cnt.mean().item()),
            "density": float(kept.mean().item() / edge_mask.shape[1]),
        }

    def _gated_edge_mask(self, H, V, S_use, ctx, s_thr, cand_mask=None):
        """Gated pruning: physical candidate pool + soft neural gate.

        Returns (edge_mask, g, cand):
          - training: edge_mask == cand (all candidates active; the gate multiplies
            edge messages via graph["edge_score"])
          - eval:     edge_mask == cand ∩ ((g > gate_threshold) ∪ service edges)
        g [B,M,K] is differentiable.
        """
        cand = self._dynamic_edge_mask(
            H, V, S_use, cand_mask=cand_mask,
            C_h_mul=self.gate_cand_h_mul,
            C_eff_mul=self.gate_cand_eff_mul,
            s_thr=s_thr,
        )
        g = self.gate_net(H, V, S_use, ctx)
        if self.training:
            mask = cand
        else:
            keep = (g > self.gate_threshold) | (S_use > s_thr)
            mask = cand & keep
        return mask, g, cand

    def _gated_topk_mask(self, H, V, S_use, ctx, C):
        """Context-aware hard Top-k selection (STE via edge_score).

        Score every edge with the context-aware GateNet, keep the Top-C per UE
        (hard mask, union service edges). Gradient reaches the scorer through
        graph["edge_score"] on the selected edges only (TopKPool gating), which
        is the same mechanism as the learned mode but with user context.
        """
        B, M, _, K = H.shape
        device = H.device
        if getattr(self, "_gate_frozen", False):
            with torch.no_grad():
                g = self.gate_net(H.detach(), V.detach(), S_use.detach(), ctx.detach())
        else:
            g = self.gate_net(H, V, S_use, ctx)
        C_actual = min(M, max(1, int(C)))
        _, idx = torch.topk(g.transpose(1, 2), k=C_actual, dim=2)  # [B,K,C]
        mask = torch.zeros(B, M, K, device=device, dtype=torch.bool)
        b_idx = torch.arange(B, device=device).view(B, 1, 1).expand(B, K, C_actual)
        k_idx = torch.arange(K, device=device).view(1, K, 1).expand(B, K, C_actual)
        mask[b_idx, idx, k_idx] = True
        s_thr = float(self.s_cfg.get("graph_s_thr", 0.01))
        mask |= (S_use > s_thr)                              # sacred: keep service edges
        return mask, g

    def _gumbel_topk_mask(self, H, V, S_use, ctx, C, tau=1.0):
        """Gumbel-top-k: hard Top-k over (logits + Gumbel noise) with soft
        sigmoid weighting for gradient. The Gumbel noise adds exploration so
        non-top edges are occasionally selected (fixes cold-start), while the
        sigmoid edge_score keeps O(1) weights and carries gradient."""
        B, M, _, K = H.shape
        device = H.device
        if getattr(self, "_gate_frozen", False):
            with torch.no_grad():
                logits = self.gate_net(H.detach(), V.detach(), S_use.detach(), ctx.detach(), return_logits=True)
        else:
            logits = self.gate_net(H, V, S_use, ctx, return_logits=True)  # [B,M,K]
        u = torch.rand_like(logits).clamp_min(1e-8)
        gumbel = -torch.log(-torch.log(u))
        z = logits + gumbel
        C_actual = min(M, max(1, int(C)))
        _, idx = torch.topk(z.transpose(1, 2), k=C_actual, dim=2)  # [B,K,C]
        mask = torch.zeros(B, M, K, device=device, dtype=torch.bool)
        b_idx = torch.arange(B, device=device).view(B, 1, 1).expand(B, K, C_actual)
        k_idx = torch.arange(K, device=device).view(1, K, 1).expand(B, K, C_actual)
        mask[b_idx, idx, k_idx] = True
        s_thr = float(self.s_cfg.get("graph_s_thr", 0.01))
        mask |= (S_use > s_thr)
        g = torch.sigmoid(logits)
        return mask, g

    def _gated_global_mask(self, H, V, S_use, ctx, B):
        """Global-budget hard Top-B selection: score all edges, keep the top-B
        GLOBALLY per sample (per-UE edge count floats), union service edges."""
        B_b, M, _, K = H.shape
        device = H.device
        g = self.gate_net(H, V, S_use, ctx)                  # [B,M,K]
        g_flat = g.reshape(B_b, M * K)
        B_actual = min(M * K, max(1, int(B)))
        _, idx = torch.topk(g_flat, k=B_actual, dim=1)       # [B_b, B_actual]
        m_idx = idx // K
        k_idx = idx % K
        mask = torch.zeros(B_b, M, K, device=device, dtype=torch.bool)
        b_idx = torch.arange(B_b, device=device).view(B_b, 1).expand(B_b, B_actual)
        mask[b_idx, m_idx, k_idx] = True
        s_thr = float(self.s_cfg.get("graph_s_thr", 0.01))
        mask |= (S_use > s_thr)                              # sacred: keep service edges
        return mask, g

    def _gated_global2_mask(self, H, V, S_use, ctx, B):
        """Priority-aware global budget: edge scorer + per-UE priority head.

        The priority head sees per-UE context + log-energy (proxy for alpha_k =
        1/sqrt(energy)) and shifts each UE's edge scores in the global top-B, so
        the allocator can spend more edges on high-priority (weaker) UEs.
        """
        B_b, M, _, K = H.shape
        device = H.device
        g = self.gate_net(H, V, S_use, ctx)                  # [B,M,K] edge scorer
        energy = (H.abs() ** 2).sum(dim=(1, 2))              # [B,K] per-UE energy
        energy_norm = energy / (energy.mean(dim=1, keepdim=True).clamp_min(1e-9))
        ctx_full = torch.cat(
            [ctx, torch.log(energy_norm.clamp_min(1e-6)).unsqueeze(-1)], dim=-1
        )                                                     # [B,K,4]
        p_k = torch.sigmoid(self.priority_net(ctx_full))     # [B,K] in (0,1)
        score = g * p_k.unsqueeze(1)                         # priority-modulated weight
        g_flat = score.reshape(B_b, M * K)
        B_actual = min(M * K, max(1, int(B)))
        _, idx = torch.topk(g_flat, k=B_actual, dim=1)       # [B_b, B_actual]
        m_idx = idx // K
        k_idx = idx % K
        mask = torch.zeros(B_b, M, K, device=device, dtype=torch.bool)
        b_idx = torch.arange(B_b, device=device).view(B_b, 1).expand(B_b, B_actual)
        mask[b_idx, m_idx, k_idx] = True
        s_thr = float(self.s_cfg.get("graph_s_thr", 0.01))
        mask |= (S_use > s_thr)
        return mask, score

    def _extend_gated_stats(self, edge_mask, g, cand):
        """Gated-mode observability + loss terms, on top of _record_mask_stats."""
        kept = edge_mask.sum(dim=1).float()                    # [B,K]
        g_cand = g[cand]
        eps = 1e-12
        ent = -(g_cand * (g_cand + eps).log()
                + (1.0 - g_cand) * (1.0 - g_cand + eps).log())
        # Edge-cost penalty, hinge-budget form (history: batch-wide mean diluted
        # the gradient to nothing — run_8 gates froze at 0.99; flat per-UE sum
        # fixed the dilution but kept pushing gates down past the healthy zone —
        # run_9 gates fell 0.74 -> 0.31 and val collapsed 105.85 -> 91.6).
        # The hinge penalizes only the EXCESS of the per-UE gate sum over the
        # budget (gate_budget_frac x per-UE candidate count); below budget the
        # gradient is exactly zero, so over-pruning is structurally excluded and
        # the body keeps a stable graph regime to train on.
        sum_g = (g * cand.to(g.dtype)).sum(dim=1)              # [B,K]
        cand_cnt = cand.sum(dim=1).to(g.dtype)                 # [B,K]
        budget_hinge = (sum_g - self.gate_budget_frac * cand_cnt).clamp_min(0.0).mean()
        self.last_gate_loss_terms = {
            "budget_hinge": budget_hinge,
            "entropy_cand_g": ent.mean(),
        }
        with torch.no_grad():
            gc = g.detach()[cand]
            mean_gate = float(gc.mean().item())
            frac_open = float((gc > self.gate_threshold).float().mean().item())
            e_min = float(kept.min().item())
            e_max = float(kept.max().item())
        self.last_edge_stats.update({
            "mean_gate": mean_gate,
            "frac_open": frac_open,
            "edges_per_ue_min": e_min,
            "edges_per_ue_max": e_max,
        })
        self.last_gate_stats_line = (
            f"Gate {mean_gate:.2f} Open {frac_open:.2f} "
            f"Edges {self.last_edge_stats['edges_per_ue']:.1f} [{e_min:.0f}..{e_max:.0f}]"
        )

    def _make_init(self, H, S, mode: str):
        """Return a masked, per-AP power-normalised starting beamformer.

        H is the noise-normalised channel the model receives (noise_power=1.0),
        so the RZF regulariser uses self.noise_power, NOT the physical noise.
        """
        if mode == "mrt":
            return init_v_mrt_B(H, self.P_max, S)
        if mode == "rzf":
            # rzf_beamforming_fixedS_batch is float64/complex128, which MPS does
            # not support, so build the init on CPU and move it back. It is a
            # constant w.r.t. the trainable parameters, hence .detach().
            V0 = rzf_beamforming_fixedS_batch(
                H.detach().to("cpu"), S.detach().to("cpu"),
                P_max=self.P_max, noise=self.noise_power,
                rzf_factor=1.0, min_beta_scale=1e-8,
            )
            return V0.to(device=H.device, dtype=H.dtype)
        if mode == "rzf_fast":
            # Idea 2 (§2.2): GPU-batched 4x4 push-through RZF. Numerically
            # equivalent to "rzf" up to the beta convention (gram-scaled trace
            # regulariser instead of the legacy one), ~50-100x faster, no CPU
            # round-trip, no Python AP loop. Constant w.r.t. parameters.
            return init_v_rzf_B_fast(
                H.detach(), self.P_max, S.detach(),
                beta_mode="gram", gram_scale_factor=0.01,
                noise_power=self.noise_power,
            ).to(device=H.device, dtype=H.dtype)
        raise ValueError(f"unknown init mode {mode!r} (expected 'mrt', 'rzf' or 'rzf_fast')")

    def forward(
        self,
        H,
        S,
        V0=None,
        return_aux=True,
        user_weights=None,   # 保留接口兼容
        cand_mask=None,
    ):
        """
        Args:
            H: [B,M,N,K] complex
            S: [B,M,K] external matching / topology
            V0: optional init beamformer
            return_aux: whether return aux
            user_weights: kept for interface compatibility
            cand_mask: optional external candidate mask

        Returns:
            if return_aux:
                V, aux
            else:
                V
        """
        B, M, N, K = H.shape

        # R8: per-UE weight alpha_k. Computed only when the model was built with
        # use_user_weights=True; otherwise this is None and every head behaves
        # exactly as before (bit-exact legacy path).
        alpha_bk = None
        if getattr(self, "use_user_weights", False):
            if user_weights is None:
                ue_energy = (H.abs() ** 2).sum(dim=(1, 2))
                w_raw = 1.0 / (torch.sqrt(ue_energy) + 1e-6)
                alpha_bk = (w_raw / w_raw.mean(dim=1, keepdim=True).clamp_min(1e-9)).to(dtype=H.real.dtype)
            else:
                aw = user_weights.to(device=H.device, dtype=H.real.dtype)
                if aw.dim() == 1:
                    aw = aw.view(1, K).expand(B, K)
                alpha_bk = aw

        S_hard = S.to(H.real.dtype).clamp(0, 1)
        S_soft = S_hard
        S_use = S_hard

        # 2. V Init
        if V0 is None:
            V = self._make_init(H, S_use, self.init_mode)
        else:
            V = _per_ap_leq_norm_B(_mask_by_S_B(V0.to(H.dtype), S_use), self.P_max)

        # Beamformer that seeds the interference proxy used for the *initial*
        # candidate graph. Identical to V unless graph_init != init_mode, which
        # decouples "where the loop starts" from "what the graph is built from".
        if V0 is not None or self.graph_init == self.init_mode:
            V_graph = V
        else:
            V_graph = self._make_init(H, S_use, self.graph_init)

        # 3. Build Dynamic Graph (learned pruning or legacy heuristic)
        base_cand = cand_mask

        C_h_mul = int(self.s_cfg.get("graph_C_h_mul", 3))
        C_eff_mul = int(self.s_cfg.get("graph_C_eff_mul", 3))
        s_thr = float(self.s_cfg.get("graph_s_thr", 0.01))
        refresh_every = max(1, int(self.s_cfg.get("graph_refresh_every", 1)))

        if self.training:
            self._train_step += 1
        in_warmup = self.training and (self._train_step <= self.prune_warmup_steps)
        use_learned = (self.prune_mode == "learned") and (not in_warmup)
        use_gated = (self.prune_mode == "gated")
        use_gated_topk = (self.prune_mode == "gated_topk")
        use_gumbel_topk = (self.prune_mode == "gumbel_topk")
        use_gated_global = (self.prune_mode == "gated_global")
        use_gated_global2 = (self.prune_mode == "gated_global2")
        self._gate_frozen = (self.training and self.prune_freeze_step > 0
                             and self._train_step > self.prune_freeze_step)

        cf_shim = type("CF", (), dict(M=self.M, N=self.N, K=K, AP_limit=self.AP_limit))()

        if use_learned:
            edge_mask, p = self._learned_edge_mask(H, V_graph, S_use, self.prune_C, alpha=alpha_bk)
            edge_index, _, batch_user_ptr, nodes_per_batch, edge_bmk = build_graph_batched(
                cf_network=cf_shim,
                H_B=H,
                S_soft_B=S_use,
                device=H.device,
                prune_by_S=False,
                edge_mask_B=edge_mask,
                return_edge_bmk=True,
            )
            p_e = p[edge_bmk[:, 0], edge_bmk[:, 1], edge_bmk[:, 2]]
            self.last_gate_score = p
        elif use_gated:
            ctx = torch.zeros(B, K, GATE_CTX_DIM, device=H.device, dtype=H.real.dtype)
            edge_mask, g, cand = self._gated_edge_mask(
                H, V_graph, S_use, ctx, s_thr, cand_mask=base_cand
            )
            edge_index, _, batch_user_ptr, nodes_per_batch, edge_bmk = build_graph_batched(
                cf_network=cf_shim,
                H_B=H,
                S_soft_B=S_use,
                device=H.device,
                prune_by_S=False,
                edge_mask_B=edge_mask,
                return_edge_bmk=True,
            )
            p_e = g[edge_bmk[:, 0], edge_bmk[:, 1], edge_bmk[:, 2]]
            self.last_gate_score = g
            self.last_cand_mask = cand.detach()
        elif use_gated_topk or use_gumbel_topk or use_gated_global or use_gated_global2:
            ctx = torch.zeros(B, K, GATE_CTX_DIM, device=H.device, dtype=H.real.dtype)
            if use_gumbel_topk:
                edge_mask, g = self._gumbel_topk_mask(H, V_graph, S_use, ctx, self.gate_topk_C)
            elif use_gated_global:
                edge_mask, g = self._gated_global_mask(H, V_graph, S_use, ctx, self.gate_global_B)
            elif use_gated_global2:
                edge_mask, g = self._gated_global2_mask(H, V_graph, S_use, ctx, self.gate_global_B)
            else:
                edge_mask, g = self._gated_topk_mask(H, V_graph, S_use, ctx, self.gate_topk_C)
            edge_index, _, batch_user_ptr, nodes_per_batch, edge_bmk = build_graph_batched(
                cf_network=cf_shim,
                H_B=H,
                S_soft_B=S_use,
                device=H.device,
                prune_by_S=False,
                edge_mask_B=edge_mask,
                return_edge_bmk=True,
            )
            p_e = g[edge_bmk[:, 0], edge_bmk[:, 1], edge_bmk[:, 2]]
            self.last_gate_score = g
        else:
            mul0 = self._layer_budget_mul(0)
            edge_mask = self._select_edge_mask(
                H, V_graph, S_use, base_cand, s_thr,
                mul0, C_h_mul, C_eff_mul,
            )
            edge_index, _, batch_user_ptr, nodes_per_batch = build_graph_batched(
                cf_network=cf_shim,
                H_B=H,
                S_soft_B=S_use,
                device=H.device,
                prune_by_S=False,
                edge_mask_B=edge_mask
            )
            p_e = None
            self.last_gate_score = None

        self._record_mask_stats(edge_mask, S_use, s_thr)
        if use_gated:
            self._extend_gated_stats(edge_mask, g, cand)

        graph = {
            "edge_index": edge_index,
            "batch_user_ptr": batch_user_ptr,
            "nodes_per_batch": nodes_per_batch,
            "num_nodes_total": nodes_per_batch * B,
            "edge_score": p_e,
        }

        # Input Scaling
        h_power = (H.abs() ** 2).mean(dim=(1, 2, 3), keepdim=True).sqrt()
        H_scaled = H / (h_power.clamp_min(1e-9))

        # Upgrade switches (§2 Idea 1 / §2.3 Idea 2 / §3 Idea 3). Read every
        # forward (not only in __init__) so eval-time s_cfg edits take effect.
        use_phys = bool(getattr(self, "phys_uw", False)
                        or getattr(self, "phys_grad_feat", False)
                        or getattr(self, "v_head_mode", "mlp") == "subproblem")
        untie = bool(getattr(self, "untie_layers", False))
        collect_layer_vs = bool(getattr(self, "deep_supervision", False))
        self.last_layer_vs = [] if collect_layer_vs else None

        # "no_uw" ablation: skip the learned U/W heads in EVERY layer and feed
        # the closed-form u_mmse / w_mmse to the V head instead. The heads stay
        # constructed (identical state-dict keys, strict legacy loading) but are
        # never called, so they simply receive no gradient in this arm. It needs
        # the physics dict, which use_phys guarantees for the subproblem head.
        skip_uw = bool(getattr(self, "supplement_ablation", "none") == "no_uw"
                       and use_phys)

        layers_aux = []

        # 4. Unfolding Loop
        for layer in range(self.n_layers):
            if untie:
                u_net = self.u_nets[layer]
                w_net = self.w_nets[layer]
            else:
                u_net = self.u_net
                w_net = self.w_net

            # Idea 1: closed-form physics on the RAW H (never H_scaled — the
            # per-sample h_power division destroys the SNR these formulas need).
            phys = None
            if use_phys:
                with torch.enable_grad():
                    phys = compute_wmmse_closed_form_and_grads(
                        H, V, alpha=alpha_bk, noise_power=self.noise_power,
                    )

            if skip_uw:
                # "no_uw" ablation: the closed form replaces the learned heads.
                u = phys["u_mmse"]
                w = phys["w_mmse"]
            else:
                if getattr(self, "phys_uw", False) and phys is not None:
                    u = u_net(H_scaled, V, graph, S_use, alpha=alpha_bk,
                              u_base=phys["u_mmse"])
                else:
                    u = u_net(H_scaled, V, graph, S_use, alpha=alpha_bk)
                if torch.isnan(u).any():
                    u = safe_nan_to_num(u, 0.0)

                if getattr(self, "phys_uw", False) and phys is not None:
                    w = w_net(u, alpha=alpha_bk, w_base=phys["w_mmse"])
                else:
                    w = w_net(u, alpha=alpha_bk)
                if torch.isnan(w).any():
                    w = safe_nan_to_num(w, 1e-6)

            if getattr(self, "v_head_mode", "mlp") == "subproblem":
                # Idea 3: neural-assisted 4x4 closed-form solver. phys is never
                # None here (use_phys covers this mode). The learned u/w feed the
                # edge features only; a_coeff/B_grad stay the physical base.
                if untie:
                    v_sub = self.v_sub_nets[layer]
                else:
                    v_sub = self.v_sub_net
                phys_sub = dict(phys, u_mmse=u, w_mmse=w)
                V = v_sub(H, V, phys_sub, graph, self.P_max, S_use, alpha=alpha_bk)
            else:
                if untie:
                    v_net = self.v_nets[layer]
                else:
                    v_net = self.v_net
                if getattr(self, "phys_grad_feat", False) and phys is not None:
                    V = v_net(H_scaled, u, w, V, graph, self.P_max, S_use,
                              alpha=alpha_bk, phys=phys)
                else:
                    V = v_net(H_scaled, u, w, V, graph, self.P_max, S_use,
                              alpha=alpha_bk)
            if torch.isnan(V).any():
                V = safe_nan_to_num(V, 0.0)

            # Idea 2 (deep supervision): snapshot each layer's projected V.
            if collect_layer_vs:
                self.last_layer_vs.append(V)

            if return_aux:
                with torch.no_grad():
                    sm = _hk_vk_smatrix_B(H, V)
                    sinr = _sinr_from_smatrix_B(sm, self.noise_power)
                    sr = torch.log2(1 + sinr).sum(1)
                layers_aux.append({"layer": layer, "sum_rate_B": sr.cpu()})

            # rebuild graph every refresh_every layers (learned: rescore with fresh V)
            if (layer < self.n_layers - 1) and ((layer + 1) % refresh_every == 0):
                if use_learned:
                    edge_mask, p = self._learned_edge_mask(H, V, S_use, self.prune_C, alpha=alpha_bk)
                    edge_index, _, batch_user_ptr, _, edge_bmk = build_graph_batched(
                        cf_network=cf_shim,
                        H_B=H,
                        S_soft_B=S_use,
                        device=H.device,
                        prune_by_S=False,
                        edge_mask_B=edge_mask,
                        return_edge_bmk=True,
                    )
                    graph["edge_score"] = p[edge_bmk[:, 0], edge_bmk[:, 1], edge_bmk[:, 2]]
                    self.last_gate_score = p
                elif use_gated:
                    ctx = torch.stack([u.real, u.imag, w], dim=-1)   # [B,K,3]
                    edge_mask, g, cand = self._gated_edge_mask(
                        H, V, S_use, ctx, s_thr, cand_mask=base_cand
                    )
                    edge_index, _, batch_user_ptr, _, edge_bmk = build_graph_batched(
                        cf_network=cf_shim,
                        H_B=H,
                        S_soft_B=S_use,
                        device=H.device,
                        prune_by_S=False,
                        edge_mask_B=edge_mask,
                        return_edge_bmk=True,
                    )
                    graph["edge_score"] = g[edge_bmk[:, 0], edge_bmk[:, 1], edge_bmk[:, 2]]
                    self.last_gate_score = g
                    self.last_cand_mask = cand.detach()
                elif use_gated_topk or use_gumbel_topk or use_gated_global or use_gated_global2:
                    ctx = torch.stack([u.real, u.imag, w], dim=-1)   # [B,K,3]
                    if use_gumbel_topk:
                        edge_mask, g = self._gumbel_topk_mask(H, V, S_use, ctx, self.gate_topk_C)
                    elif use_gated_global:
                        edge_mask, g = self._gated_global_mask(H, V, S_use, ctx, self.gate_global_B)
                    elif use_gated_global2:
                        edge_mask, g = self._gated_global2_mask(H, V, S_use, ctx, self.gate_global_B)
                    else:
                        edge_mask, g = self._gated_topk_mask(H, V, S_use, ctx, self.gate_topk_C)
                    edge_index, _, batch_user_ptr, _, edge_bmk = build_graph_batched(
                        cf_network=cf_shim,
                        H_B=H,
                        S_soft_B=S_use,
                        device=H.device,
                        prune_by_S=False,
                        edge_mask_B=edge_mask,
                        return_edge_bmk=True,
                    )
                    graph["edge_score"] = g[edge_bmk[:, 0], edge_bmk[:, 1], edge_bmk[:, 2]]
                    self.last_gate_score = g
                else:
                    mul = self._layer_budget_mul(layer + 1)
                    edge_mask = self._select_edge_mask(
                        H, V, S_use, base_cand, s_thr,
                        mul, C_h_mul, C_eff_mul,
                    )
                    edge_index, _, batch_user_ptr, _ = build_graph_batched(
                        cf_network=cf_shim,
                        H_B=H,
                        S_soft_B=S_use,
                        device=H.device,
                        prune_by_S=False,
                        edge_mask_B=edge_mask
                    )
                    graph["edge_score"] = None
                graph["edge_index"] = edge_index
                graph["batch_user_ptr"] = batch_user_ptr
                self._record_mask_stats(edge_mask, S_use, s_thr)
                if use_gated:
                    self._extend_gated_stats(edge_mask, g, cand)

        if return_aux:
            aux = {
                "S": {
                    "S_soft": S_soft,
                    "S_hard": S_hard,
                },
                "layers": layers_aux,
                "config": {"S_from": "external_matching"}
            }
            return V, aux
        else:
            return V


class SKA_DU(SparseUnfoldingBeamformer):
    """The paper's four-layer SKA-DU configuration.

    This class validates the paper architecture but does not load trained
    weights. The generic base remains available for historical experiments.
    Pass checkpoint-derived ``s_cfg`` options (not checkpoint
    ``args`` directly) when reconstructing a run. Conflicting paper-structure
    options are rejected instead of silently labeling an ablation SKA-DU.

    The inherited forward expects a noise-normalized complex H [B,M,N,K]
    and externally computed association S [B,M,K]. It keeps the legacy
    ``return_aux`` default and optional V0/cand_mask overrides; either override
    changes the paper initialization or graph. The external training
    ``forward_fn`` computes deep-supervision loss from ``last_layer_vs``.
    Post-construction mutations of configuration/attributes are not checked.
    """

    def __init__(self, cf_network, n_layers=4, s_cfg=None, noise_power=1.0):
        if n_layers != 4:
            raise ValueError("SKA_DU requires four untied layers")
        cfg = dict(s_cfg or {})
        paper = {
            "init_mode": "rzf_fast",
            "prune_mode": "heuristic",
            "graph_edge_mode": "physics",
            "graph_C_h_mul": 3,
            "graph_C_eff_mul": 3,
            "graph_s_thr": 0.01,
            "graph_C_schedule": None,
            "graph_single_score": None,
            "use_user_weights": True,
            "phys_uw": True,
            "phys_grad_feat": True,
            "untie_layers": True,
            "zero_init_residual": True,
            "deep_supervision": True,
            "deep_supervision_weight": 0.3,
            "v_head_mode": "subproblem",
            # The supplement's forward-only component ablations must never be
            # labeled the paper model: only the full configuration is SKA-DU.
            "supplement_ablation": "none",
        }
        for key, value in paper.items():
            if key in cfg and cfg[key] != value:
                raise ValueError(f"SKA_DU requires {key}={value!r}, got {cfg[key]!r}")
            cfg[key] = value
        if cfg.get("graph_init") not in (None, "rzf_fast"):
            raise ValueError("SKA_DU requires the RZF initializer for its graph")
        refresh = cfg.setdefault("graph_refresh_every", 4)
        if int(refresh) < 4:
            raise ValueError("SKA_DU requires a graph fixed across all four layers")
        super().__init__(cf_network, n_layers=n_layers, s_cfg=cfg, noise_power=noise_power)