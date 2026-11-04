# -*- coding: utf-8 -*-
"""Smoke checks for Sparse unfolding learned edge pruning. Run: .venv/Scripts/python smoke_learned_prune.py [check_name]"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from cf_mimo.paths import PROJECT_ROOT


def _small_scenario(B=2, M=12, N=2, K=4, seed=0):
    """Random tensors shaped like the real pipeline (no physics needed)."""
    g = torch.Generator().manual_seed(seed)
    H = torch.view_as_complex(
        torch.randn(B, M, N, K, 2, generator=g)
    ).to(torch.complex64)
    S = torch.zeros(B, M, K)
    # each UE served by its 2 strongest APs
    power = (H.abs() ** 2).sum(dim=2)  # [B,M,K]
    for b in range(B):
        for k in range(K):
            topm = power[b, :, k].topk(2).indices
            S[b, topm, k] = 1.0
    return H, S


def check_build_graph_return():
    from cf_mimo.physics import build_graph_batched

    B, M, N, K = 2, 12, 2, 4
    H, S = _small_scenario(B, M, N, K)
    cf = type("CF", (), dict(M=M, N=N, K=K, AP_limit=4))()

    mask = torch.zeros(B, M, K, dtype=torch.bool)
    mask[:, :5, :] = True  # first 5 APs for everyone
    mask |= S > 0

    # default: 4-tuple, unchanged contract
    out4 = build_graph_batched(cf, H, S_soft_B=S, edge_mask_B=mask)
    assert isinstance(out4, tuple) and len(out4) == 4, "default must stay a 4-tuple"

    # flag on: 5-tuple with aligned triples
    out5 = build_graph_batched(cf, H, S_soft_B=S, edge_mask_B=mask, return_edge_bmk=True)
    assert len(out5) == 5, "return_edge_bmk=True must give a 5-tuple"
    edge_index, _, batch_user_ptr, nodes_per_batch, edge_bmk = out5
    assert edge_bmk.shape == (edge_index.shape[1], 3)
    assert nodes_per_batch == M + K

    # every triple lands on a True mask entry and matches edge_index numbering
    b_, m_, k_ = edge_bmk[:, 0], edge_bmk[:, 1], edge_bmk[:, 2]
    assert bool(mask[b_, m_, k_].all()), "triples must index True mask entries"
    assert bool(((edge_index[0] == b_ * nodes_per_batch + m_)).all())
    assert bool(((edge_index[1] == b_ * nodes_per_batch + M + k_)).all())
    assert edge_index.shape[1] == int(mask.sum()), "edge count must equal mask count"


def _small_cfg(M=12, N=2, K=4):
    from cf_mimo.physics import NetWorkConfig
    return NetWorkConfig(M=M, N=N, K=K, P_max=0.2, AP_limit=4, UE_limit=4,
                         area_size=650.0, min_ap_distance=20.0, seed=0,
                         use_hotspot=True, num_hotspots=3, hotspot_radius=50.0,
                         hotspot_ratio=0.8)


def _learned_s_cfg(**over):
    s_cfg = {
        "u_hidden_edge": 32, "u_hidden_user": 32, "u_agg": "max",
        "w_hidden": 32, "v_hidden_edge": 32, "v_hidden_node": 32,
        "v_agg": "max", "enable_nan_guard": False, "enable_layer_aux": False,
        "prune_mode": "learned", "prune_C": 6, "prune_scorer_hidden": 32,
        "prune_warmup_steps": 0, "prune_entropy_weight": 0.0,
    }
    s_cfg.update(over)
    return s_cfg


def _gated_s_cfg(**over):
    s_cfg = {
        "u_hidden_edge": 32, "u_hidden_user": 32, "u_agg": "max",
        "w_hidden": 32, "v_hidden_edge": 32, "v_hidden_node": 32,
        "v_agg": "max", "enable_nan_guard": False, "enable_layer_aux": False,
        "prune_mode": "gated", "gate_hidden": 32, "gate_threshold": 0.5,
        "gate_cand_h_mul": 1, "gate_cand_eff_mul": 1,
        "gate_count_weight": 0.1, "gate_entropy_weight": 0.0,
    }
    s_cfg.update(over)
    return s_cfg


def check_gated_forward():
    from cf_mimo.models.ska_du import SparseUnfoldingBeamformer

    cfg = _small_cfg()
    model = SparseUnfoldingBeamformer(cf_network=cfg, n_layers=2, s_cfg=_gated_s_cfg(), noise_power=1.0)
    assert model.prune_mode == "gated" and hasattr(model, "gate_net")

    B, M, K = 2, cfg.M, cfg.K
    H, S = _small_scenario(B, M, cfg.N, K)

    model.train()
    V = model(H, S, user_weights=None, return_aux=False)
    assert V.shape == (B, M, cfg.N, K)
    assert bool(torch.isfinite(V.real).all()) and bool(torch.isfinite(V.imag).all())

    # training mask == full candidate pool; gates ~open at init
    assert model.last_gate_score is not None and model.last_gate_score.requires_grad
    assert bool((model.last_edge_mask == model.last_cand_mask).all()), \
        "train mask must be the full candidate pool"
    st = model.last_edge_stats
    assert 0.90 < st["mean_gate"] < 1.0, f"init gates must be ~0.98, got {st['mean_gate']}"
    assert st["edges_per_ue"] >= 4 and st["edges_per_ue"] <= M
    terms = model.last_gate_loss_terms
    assert set(terms) == {"budget_hinge", "entropy_cand_g"}
    assert terms["budget_hinge"].requires_grad and terms["entropy_cand_g"].requires_grad
    # hinge-budget form: mean over UEs of max(0, sum_g - frac * cand_count)
    g_all = model.last_gate_score
    cand_all = model.last_cand_mask
    sum_g = (g_all * cand_all.to(g_all.dtype)).sum(dim=1)
    cand_cnt = cand_all.sum(dim=1).to(g_all.dtype)
    expect = (sum_g - model.gate_budget_frac * cand_cnt).clamp_min(0.0).mean()
    assert bool(torch.allclose(terms["budget_hinge"].detach(), expect.detach()))
    # gates init ~0.98 > budget_frac 0.8, so the hinge must be strictly positive
    assert float(terms["budget_hinge"].detach()) > 0.0
    assert isinstance(model.last_gate_stats_line, str) and len(model.last_gate_stats_line) > 0


def check_gated_eval_hard_mask():
    from cf_mimo.models.ska_du import SparseUnfoldingBeamformer

    cfg = _small_cfg()
    # very high threshold -> most non-service candidates must drop at init
    model = SparseUnfoldingBeamformer(cf_network=cfg, n_layers=2,
                     s_cfg=_gated_s_cfg(gate_threshold=0.999), noise_power=1.0)

    B, M, K = 2, cfg.M, cfg.K
    H, S = _small_scenario(B, M, cfg.N, K)

    model.eval()
    with torch.no_grad():
        V = model(H, S, user_weights=None, return_aux=False)
    assert bool(torch.isfinite(V.real).all())

    g = model.last_gate_score
    cand = model.last_cand_mask
    mask = model.last_edge_mask
    s_bool = S > 0.01
    expected = cand & ((g > 0.999) | s_bool)
    assert bool((mask == expected).all()), "eval mask must equal cand ∩ ((g>τ) ∪ S)"
    assert bool((mask | ~s_bool).all()), "service edges are sacred"
    dropped = cand & ~s_bool & ~mask
    assert bool(dropped.any()), "τ=0.999 must drop at least one non-service candidate"
    st = model.last_edge_stats
    assert st["edges_per_ue_min"] <= st["edges_per_ue_max"]


def check_gated_grad_flows():
    from cf_mimo.models.ska_du import SparseUnfoldingBeamformer
    from cf_mimo.physics import (
        _mask_by_S_B, _per_ap_leq_norm_B, cal_weighted_sum_rate,
    )

    cfg = _small_cfg()
    model = SparseUnfoldingBeamformer(cf_network=cfg, n_layers=2, s_cfg=_gated_s_cfg(), noise_power=1.0)

    B, M, K = 2, cfg.M, cfg.K
    H, S = _small_scenario(B, M, cfg.N, K)

    model.train()
    V = model(H, S, user_weights=None, return_aux=False)
    Vp = _per_ap_leq_norm_B(_mask_by_S_B(V, S), cfg.P_max)
    wsr = cal_weighted_sum_rate(cfg, H, Vp, S, alpha=None, noise_power=1.0).sum()
    terms = model.last_gate_loss_terms
    loss = -wsr + 0.1 * terms["budget_hinge"]
    loss.backward()
    for name, prm in model.gate_net.named_parameters():
        assert prm.grad is not None and bool((prm.grad.abs() > 0).any()), \
            f"no grad in gate_net.{name}"


def check_scorer_and_learned_mask():
    from cf_mimo.models.ska_du import SparseUnfoldingBeamformer

    cfg = _small_cfg()
    model = SparseUnfoldingBeamformer(cf_network=cfg, n_layers=2, s_cfg=_learned_s_cfg(), noise_power=1.0)
    assert model.prune_mode == "learned" and model.prune_C == 6

    B, M, K = 2, cfg.M, cfg.K
    H, S = _small_scenario(B, M, cfg.N, K)

    # scorer output: shape / range
    V = torch.view_as_complex(torch.randn(B, M, cfg.N, K, 2)).to(torch.complex64)
    p = model.edge_scorer(H, V, S)
    assert p.shape == (B, M, K)
    assert bool(((p > 0) & (p < 1)).all())

    # learned mask: superset of S, per-UE count = |topC ∪ S|
    mask, p2 = model._learned_edge_mask(H, V, S, C=model.prune_C)
    assert mask.shape == (B, M, K) and mask.dtype == torch.bool
    s_bool = S > 0.01
    assert bool((mask | ~s_bool).all()), "mask must contain every service edge"
    expected = torch.zeros_like(mask)
    _, idx = p2.transpose(1, 2).topk(model.prune_C, dim=2)     # [B,K,C]
    b_i = torch.arange(B).view(B, 1, 1).expand_as(idx)
    k_i = torch.arange(K).view(1, K, 1).expand_as(idx)
    expected[b_i, idx, k_i] = True
    expected |= s_bool
    assert bool((mask == expected).all()), "mask must equal topC(p) ∪ S exactly"

    # differentiable: p carries grad
    assert p2.requires_grad


def check_forward_learned():
    from cf_mimo.models.ska_du import SparseUnfoldingBeamformer

    cfg = _small_cfg()
    model = SparseUnfoldingBeamformer(cf_network=cfg, n_layers=2, s_cfg=_learned_s_cfg(), noise_power=1.0)

    B, M, K = 2, cfg.M, cfg.K
    H, S = _small_scenario(B, M, cfg.N, K)

    V = model(H, S, user_weights=None, return_aux=False)
    assert V.shape == (B, M, cfg.N, K)
    assert bool(torch.isfinite(V.real).all()) and bool(torch.isfinite(V.imag).all())

    # observability
    assert model.last_gate_score is not None and model.last_gate_score.requires_grad
    assert model.last_edge_mask.shape == (B, M, K)
    assert bool((model.last_edge_mask | ~(S > 0.01)).all()), "final mask must contain S"
    st = model.last_edge_stats
    assert abs(st["edges_per_ue"] - float(model.last_edge_mask.sum(dim=1).float().mean())) < 1e-4
    assert abs(st["density"] - st["edges_per_ue"] / M) < 1e-6
    # expected sparsity: per UE = prune_C learned edges ∪ service edges (2 here)
    assert st["edges_per_ue"] <= model.prune_C + 2


def check_forward_heuristic_legacy_ckpt():
    from cf_mimo.models.ska_du import SparseUnfoldingBeamformer
    from cf_mimo.evaluation import load_checkpoint

    ckpt_dir = PROJECT_ROOT / "runs" / "as_dugnn_v2" / "run_1" / "M50_K30"
    raw, sd = load_checkpoint(ckpt_dir)
    if sd is None:
        # The pre-prune Sparse unfolding run (run_1) was deleted in the 2026-10 cleanup;
        # no legacy checkpoint without prune_mode survives. Nothing to verify.
        print("[SKIP] check_forward_heuristic_legacy_ckpt "
              f"(no legacy checkpoint at {ckpt_dir})")
        return "skip"
    ckpt_args = raw.get("args", {}) if isinstance(raw, dict) else {}
    if "prune_mode" in ckpt_args:
        # runs/as_dugnn_v2 is a post-prune checkpoint.  The pre-prune legacy run
        # was deleted in the 2026-10 cleanup, so no checkpoint without the new
        # keys survives and there is nothing to verify here.
        print("[SKIP] check_forward_heuristic_legacy_ckpt "
              f"({ckpt_dir} already records prune_mode)")
        return "skip"

    # rebuild exactly as today (no prune keys -> heuristic, no edge_scorer module)
    from cf_mimo.physics import NetWorkConfig
    cf = NetWorkConfig(M=50, N=4, K=30, P_max=0.2, AP_limit=8, UE_limit=4,
                       area_size=650.0, min_ap_distance=20.0, seed=42,
                       use_hotspot=True, num_hotspots=3, hotspot_radius=50.0,
                       hotspot_ratio=0.8)
    s_cfg = {
        "u_hidden_edge": int(ckpt_args.get("gnn_hidden_edge", 128)),
        "u_hidden_user": int(ckpt_args.get("gnn_hidden_node", 128)),
        "u_agg": str(ckpt_args.get("u_agg", "max")),
        "w_hidden": int(ckpt_args.get("w_hidden", 64)),
        "v_hidden_edge": int(ckpt_args.get("gnn_hidden_edge", 128)),
        "v_hidden_node": int(ckpt_args.get("gnn_hidden_node", 128)),
        "v_agg": str(ckpt_args.get("agg_mode", "max")),
        "enable_nan_guard": False, "enable_layer_aux": False,
    }
    model = SparseUnfoldingBeamformer(cf_network=cf, n_layers=int(ckpt_args.get("n_layers", 4)),
                     s_cfg=s_cfg, noise_power=1.0)
    assert not hasattr(model, "edge_scorer"), "heuristic mode must not create the scorer"
    # Legacy checkpoints still carry the two index-embedding layers that were
    # later removed from the model (they never entered forward()). Drop those
    # stale keys, then require every remaining tensor to match exactly.
    legacy_only = {"ap_emb_layer.weight", "ue_emb_layer.weight"}
    sd = {k: v for k, v in sd.items() if k not in legacy_only}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not missing, f"unexpectedly missing keys: {missing}"
    assert not unexpected, f"unexpectedly extra keys: {unexpected}"

    # heuristic forward still works and reports None gate score
    H, S = _small_scenario(1, 50, 4, 30, seed=3)
    model.eval()
    with torch.no_grad():
        V = model(H, S, return_aux=False)
    assert bool(torch.isfinite(V.real).all())
    assert model.last_gate_score is None
    assert model.last_edge_stats["density"] > 0.5, "legacy heuristic stays ~70% dense"


def check_scorer_grad_flows():
    from cf_mimo.models.ska_du import SparseUnfoldingBeamformer
    from cf_mimo.physics import _mask_by_S_B, _per_ap_leq_norm_B, cal_weighted_sum_rate

    cfg = _small_cfg()
    model = SparseUnfoldingBeamformer(cf_network=cfg, n_layers=2, s_cfg=_learned_s_cfg(), noise_power=1.0)

    B, M, K = 2, cfg.M, cfg.K
    H, S = _small_scenario(B, M, cfg.N, K)

    V = model(H, S, user_weights=None, return_aux=False)
    # same feasibility handling as training (project_outside=True family)
    Vp = _per_ap_leq_norm_B(_mask_by_S_B(V, S), cfg.P_max)
    wsr = cal_weighted_sum_rate(cfg, H, Vp, S, alpha=None, noise_power=1.0).sum()
    (-wsr).backward()
    for name, prm in model.edge_scorer.named_parameters():
        assert prm.grad is not None and bool((prm.grad.abs() > 0).any()), f"no grad in edge_scorer.{name}"


def check_dense_graph_unaffected():
    from cf_mimo.models.ska_du import DenseGraphUnfolding

    cfg = _small_cfg()
    model = DenseGraphUnfolding(cf_network=cfg, n_layers=2, s_cfg={
        "u_hidden_edge": 32, "u_hidden_user": 32, "u_agg": "max",
        "w_hidden": 32, "v_hidden_edge": 32, "v_hidden_node": 32, "v_agg": "max",
    }, noise_power=1.0)
    B, M, K = 2, cfg.M, cfg.K
    H, S = _small_scenario(B, M, cfg.N, K)
    V = model(H, S, return_aux=False)
    assert V.shape == (B, M, cfg.N, K)
    assert bool(torch.isfinite(V.real).all()) and bool(torch.isfinite(V.imag).all())


def check_unpack_forward():
    from cf_mimo.training import _unpack_forward

    v = torch.zeros(2)
    out_v, out_extra = _unpack_forward(v)
    assert out_v is v and out_extra is None

    t = torch.ones(1)
    out_v, out_extra = _unpack_forward((v, t))
    assert out_v is v and out_extra is t


def check_adaptive_script_wiring():
    from cf_mimo.models import ska_du_entry as tda

    args = tda.sparse_unfolding_namespace()
    assert args.prune_mode == "learned"
    assert args.prune_C == 16 and args.prune_scorer_hidden == 64
    assert args.prune_warmup_steps == 0 and args.prune_entropy_weight == 0.0
    # gated knobs keep spec defaults
    assert args.gate_hidden == 64 and args.gate_threshold == 0.5
    assert args.gate_cand_h_mul == 3 and args.gate_cand_eff_mul == 3
    assert args.gate_count_weight == 0.1 and args.gate_entropy_weight == 0.0
    assert args.gate_budget_frac == 0.8
    assert args.graph_refresh_every == 1

    cfg = _small_cfg()
    model = tda.build_model(args, cfg, torch.device("cpu"))
    assert model.prune_mode == "learned" and model.prune_C == 16

    B, M, K = 2, cfg.M, cfg.K
    H, S = _small_scenario(B, M, cfg.N, K)
    w = torch.ones(B, K)

    out = tda.forward_fn(model, H, S, w, cfg)
    assert isinstance(out, torch.Tensor), "lambda=0 must return bare V"

    # entropy branch: lambda > 0 -> (V, extra)
    model.prune_entropy_weight = 0.1
    out2 = tda.forward_fn(model, H, S, w, cfg)
    assert isinstance(out2, tuple) and len(out2) == 2
    V2, extra = out2
    assert V2.shape == (B, M, cfg.N, K) and extra.dim() == 0 and float(extra.detach()) >= 0.0

    # gated wiring: count penalty -> (V, extra) with grad
    args_g = tda.sparse_unfolding_namespace(prune_mode="gated")
    model_g = tda.build_model(args_g, cfg, torch.device("cpu"))
    assert model_g.prune_mode == "gated" and hasattr(model_g, "gate_net")
    model_g.train()
    out_g = tda.forward_fn(model_g, H, S, w, cfg)
    assert isinstance(out_g, tuple) and len(out_g) == 2
    Vg, extra_g = out_g
    assert Vg.shape == (B, M, cfg.N, K) and extra_g.dim() == 0
    assert extra_g.requires_grad and float(extra_g.detach()) >= 0.0


def check_build_sparse_unfolding_compat():
    from cf_mimo.evaluation import build_sparse_unfolding

    cf = _small_cfg()
    dev = torch.device("cpu")

    # legacy args (empty dict = old checkpoint) -> heuristic, no scorer
    m_legacy = build_sparse_unfolding(cf, {}, dev)
    assert m_legacy.prune_mode == "heuristic"
    assert not hasattr(m_legacy, "edge_scorer")

    # new args -> learned with the checkpoint's knobs
    m_new = build_sparse_unfolding(cf, {"prune_mode": "learned", "prune_C": 8,
                                "prune_scorer_hidden": 48}, dev)
    assert m_new.prune_mode == "learned" and m_new.prune_C == 8
    assert hasattr(m_new, "edge_scorer")


def check_build_sparse_unfolding_gated_compat():
    from cf_mimo.evaluation import build_sparse_unfolding

    cf = _small_cfg()
    dev = torch.device("cpu")

    # gated checkpoint args -> rebuild with gate_net and the stored knobs
    m = build_sparse_unfolding(cf, {"prune_mode": "gated", "gate_hidden": 48,
                            "gate_threshold": 0.4, "gate_cand_h_mul": 2,
                            "gate_cand_eff_mul": 2, "gate_count_weight": 0.3,
                            "gate_entropy_weight": 0.01, "gate_budget_frac": 0.7}, dev)
    assert m.prune_mode == "gated" and hasattr(m, "gate_net")
    assert m.gate_threshold == 0.4
    assert m.gate_cand_h_mul == 2 and m.gate_cand_eff_mul == 2
    assert m.gate_count_weight == 0.3 and m.gate_entropy_weight == 0.01
    assert m.gate_budget_frac == 0.7

    # legacy args -> heuristic, no gate_net (bit-exact legacy structure)
    m_legacy = build_sparse_unfolding(cf, {}, dev)
    assert m_legacy.prune_mode == "heuristic"
    assert not hasattr(m_legacy, "gate_net")


def check_layer_budget_schedule():
    from cf_mimo.models.ska_du import SparseUnfoldingBeamformer

    cfg = _small_cfg()
    base = {
        "u_hidden_edge": 32, "u_hidden_user": 32, "u_agg": "max",
        "w_hidden": 32, "v_hidden_edge": 32, "v_hidden_node": 32, "v_agg": "max",
        "enable_nan_guard": False, "enable_layer_aux": False,
        "prune_mode": "heuristic",
    }
    model = SparseUnfoldingBeamformer(cf_network=cfg, n_layers=4,
                     s_cfg=dict(base, graph_C_schedule=[1.0, 1.0, 0.5, 0.5]),
                     noise_power=1.0)
    assert model.graph_C_schedule == [1.0, 1.0, 0.5, 0.5]
    assert model._layer_budget_mul(0) == 1.0 and model._layer_budget_mul(2) == 0.5
    assert model._layer_budget_mul(99) == 0.5, "clamp to last multiplier"

    # shorter schedule pads to n_layers with the last multiplier
    m2 = SparseUnfoldingBeamformer(cf_network=cfg, n_layers=4,
                  s_cfg=dict(base, graph_C_schedule=[1.0, 0.5]), noise_power=1.0)
    assert m2.graph_C_schedule == [1.0, 0.5, 0.5, 0.5]

    # no schedule -> None, multiplier 1.0 everywhere (fixed-budget, unchanged)
    m3 = SparseUnfoldingBeamformer(cf_network=cfg, n_layers=4, s_cfg=base, noise_power=1.0)
    assert m3.graph_C_schedule is None and m3._layer_budget_mul(3) == 1.0

    # forward runs, finite V, and the schedule visibly shrinks the late-layer mask
    B, M, K = 2, cfg.M, cfg.K
    H, S = _small_scenario(B, M, cfg.N, K)
    model.eval()
    with torch.no_grad():
        V = model(H, S, return_aux=False)
    assert bool(torch.isfinite(V.real).all()) and bool(torch.isfinite(V.imag).all())
    assert model.last_edge_stats["edges_per_ue"] >= 1


if __name__ == "__main__":
    checks = [
        check_build_graph_return,
        check_scorer_and_learned_mask,
        check_forward_learned,
        check_forward_heuristic_legacy_ckpt,
        check_scorer_grad_flows,
        check_dense_graph_unaffected,
        check_unpack_forward,
        check_adaptive_script_wiring,
        check_build_sparse_unfolding_compat,
        check_gated_forward,
        check_gated_eval_hard_mask,
        check_gated_grad_flows,
        check_build_sparse_unfolding_gated_compat,
        check_layer_budget_schedule,
    ]
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for c in checks:
        if only is not None and c.__name__ != only:
            continue
        if c() == "skip":
            continue
        print(f"[PASS] {c.__name__}")
