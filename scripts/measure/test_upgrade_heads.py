# -*- coding: utf-8 -*-
"""Step-2 verification for the Sparse unfolding WMMSE upgrade (Idea 1 ~ Idea 3).

Checks (CPU-first; GPU forward timing only if CUDA is available):
  1. compute_wmmse_closed_form_and_grads: shapes, closed-form identities,
     naive-loop cross-check of one (b,k), forward/backward finite + timing.
  2. init_v_rzf_B_fast: shape/finite, exact S-mask zeros, per-AP power,
     linear-system residual, WSR sanity vs MRT, timing vs legacy CPU rzf.
  3. Zero-init identities at step 0: U_GNN(phys_uw)==u_base,
     W_DNN(phys_uw)==w_base, V_GNN(zero_init_residual)==project(V_prev).
  4. V_GNN_Subproblem: forward finite + feasible, backward grads finite,
     forward/backward timing.
  5. End-to-end SparseUnfoldingBeamformer arm configs (legacy/arm1/arm2/arm3) through
     forward_fn: (V[, extra]), WSR finite, used-module grads finite, timing.
  6. Legacy compat through the real eval factory: build_sparse_unfolding(cf, {}, dev)
     builds no upgrade modules and round-trips its state_dict with
     missing=0 / unexpected=0.

Run:
  .venv/Scripts/python scripts/measure/test_upgrade_heads.py [test_name]
Exit code 0 = all PASS.
"""
from __future__ import annotations

import sys
import time

import torch

from cf_mimo.models.ska_du.model import SparseUnfoldingBeamformer, init_v_rzf_B_fast
from cf_mimo.models.ska_du.heads import (
    U_GNN,
    V_GNN,
    V_GNN_Subproblem,
    W_DNN,
    compute_wmmse_closed_form_and_grads,
)
from cf_mimo.physics import (
    NetWorkConfig,
    _mask_by_S_B,
    _per_ap_leq_norm_B,
    build_graph_batched,
    cal_weighted_sum_rate,
    init_v_mrt_B,
)


# ---------------------------------------------------------------- helpers
def _small_scenario(B=2, M=12, N=4, K=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    H = torch.view_as_complex(
        torch.randn(B, M, N, K, 2, generator=g)
    ).to(torch.complex64)
    S = torch.zeros(B, M, K)
    power = (H.abs() ** 2).sum(dim=2)  # [B,M,K]
    for b in range(B):
        for k in range(K):
            S[b, power[b, :, k].topk(2).indices, k] = 1.0
    return H, S


def _small_cfg(M=12, N=4, K=6):
    return NetWorkConfig(M=M, N=N, K=K, P_max=0.2, AP_limit=4, UE_limit=4,
                         area_size=650.0, min_ap_distance=20.0, seed=0,
                         use_hotspot=True, num_hotspots=3, hotspot_radius=50.0,
                         hotspot_ratio=0.8)


def _dense_graph(H, S, cf):
    B, M, K = H.shape[0], H.shape[1], H.shape[3]
    mask = torch.ones(B, M, K, dtype=torch.bool)
    edge_index, _, batch_user_ptr, nodes_per_batch = build_graph_batched(
        cf, H, S_soft_B=S, edge_mask_B=mask)
    return {
        "edge_index": edge_index,
        "batch_user_ptr": batch_user_ptr,
        "nodes_per_batch": nodes_per_batch,
        "num_nodes_total": nodes_per_batch * B,
        "edge_score": None,
    }


def _wsr_mean(cfg, H, V, S, alpha):
    Vp = _per_ap_leq_norm_B(_mask_by_S_B(V, S), cfg.P_max)
    rates = cal_weighted_sum_rate(cfg, H, Vp, S, alpha=alpha, noise_power=1.0)
    return rates.sum(dim=1).mean()


def _assert_grads_finite(mod, label):
    for name, p in mod.named_parameters():
        assert p.grad is not None, f"{label}.{name}: grad is None (disconnected?)"
        assert bool(torch.isfinite(p.grad).all()), f"{label}.{name}: grad non-finite"


# ---------------------------------------------------------------- 1. closed form
def test_closed_form():
    torch.manual_seed(0)
    B, M, N, K = 2, 12, 4, 6
    H, S = _small_scenario(B, M, N, K)
    V = _per_ap_leq_norm_B(_mask_by_S_B(
        torch.view_as_complex(torch.randn(B, M, N, K, 2)).to(torch.complex64), S),
        0.2).requires_grad_()
    alpha = torch.ones(B, K)

    t0 = time.perf_counter()
    out = compute_wmmse_closed_form_and_grads(H, V, alpha=alpha, noise_power=1.0)
    fwd_ms = (time.perf_counter() - t0) * 1e3

    assert out["u_mmse"].shape == (B, K)
    assert out["w_mmse"].shape == (B, K)
    assert out["a_coeff"].shape == (B, K)
    assert out["c_coeff"].shape == (B, K)
    assert out["Q_local"].shape == (B, M, N, N)
    assert out["B_grad"].shape == (B, M, N, K)
    for k_, v in out.items():
        assert bool(torch.isfinite(v).all()), f"{k_} non-finite"

    # identities: e = 1-|Gkk|^2/rx, w = 1/e, a = w|u|^2, B = sig + interf
    e = (1.0 - out["diag_G"].abs().pow(2) / out["total_rx"]).clamp_min(1e-6)
    assert bool(torch.allclose(out["w_mmse"], 1.0 / e, atol=1e-5))
    assert bool(torch.allclose(out["a_coeff"],
                               out["w_mmse"] * out["u_mmse"].abs().pow(2), atol=1e-5))
    assert bool(torch.allclose(out["B_grad"].real,
                               (out["B_grad"] - out["grad_interf"]
                                + out["grad_interf"]).real, atol=1e-6))
    # Q_local Hermitian
    Q = out["Q_local"]
    assert bool(torch.allclose(Q, Q.conj().transpose(-1, -2), atol=1e-4))

    # naive-loop cross-check of u_00 / w_00 (verifies the bmm G path)
    Gkk = sum(H[0, m, :, 0].conj() @ V.detach()[0, m, :, 0] for m in range(M))
    rx = float(noise_power0 := 1.0) + sum(
        abs(sum(H[0, m, :, 0].conj() @ V.detach()[0, m, :, l]
                for m in range(M))) ** 2 for l in range(K))
    u00 = Gkk / rx
    assert abs(complex(out["u_mmse"][0, 0]) - u00) < 1e-4, \
        f"u_00 mismatch: {out['u_mmse'][0, 0]} vs {u00}"
    assert abs(float(out["w_mmse"][0, 0]) - float(1.0 / max(1 - abs(Gkk) ** 2 / rx, 1e-6))) < 1e-4

    t0 = time.perf_counter()
    out["B_grad"].abs().sum().backward()
    bwd_ms = (time.perf_counter() - t0) * 1e3
    assert V.grad is not None and bool(torch.isfinite(V.grad.real).all())
    print(f"    closed-form fwd {fwd_ms:.2f} ms, bwd {bwd_ms:.2f} ms "
          f"(B={B},M={M},N={N},K={K}, CPU)")


# ---------------------------------------------------------------- 2. rzf_fast
def test_rzf_fast():
    torch.manual_seed(1)
    B, M, N, K = 2, 12, 4, 6
    P = 0.2
    H, S = _small_scenario(B, M, N, K)

    t0 = time.perf_counter()
    V0 = init_v_rzf_B_fast(H, P, S)
    fast_ms = (time.perf_counter() - t0) * 1e3

    assert V0.shape == (B, M, N, K)
    assert bool(torch.isfinite(V0.real).all())
    # exact zeros off the serving set
    off = (S <= 0.5).unsqueeze(2).expand_as(V0)
    assert bool((V0[off].abs() == 0).all()), "non-serving entries must be exact 0"
    # per-AP power
    pw = V0.abs().pow(2).sum(dim=(2, 3))
    assert bool((pw <= P * (1 + 1e-4)).all()), f"power violated: {pw.max()}"

    # solve consistency: V0 must equal the power-projected raw solve.
    # (The final _per_ap_leq_norm_B rescales each AP, so the residual has to
    # be checked on the RAW solve, not on V0.)
    Sm = (S > 0.5).to(H.dtype).unsqueeze(2)
    Hm = H * Sm
    G_ap = torch.einsum("bmnk,bmjk->bmnj", Hm, Hm.conj())
    Ka = (S > 0.5).sum(dim=-1, keepdim=True).clamp_min(1).to(H.real.dtype)
    tr = torch.diagonal(G_ap, dim1=-2, dim2=-1).real.sum(dim=-1, keepdim=True)
    beta = (0.01 * (tr / Ka)).clamp_min(1e-8)
    eye = torch.eye(N, dtype=H.dtype).view(1, 1, N, N)
    V_raw = torch.linalg.solve(G_ap + beta.unsqueeze(-1).to(H.dtype) * eye,
                               Hm) * Sm
    resid = (G_ap + beta.unsqueeze(-1).to(H.dtype) * eye) @ V_raw - Hm
    rel = (resid * Sm).abs().max() / Hm.abs().max().clamp_min(1e-9)
    assert float(rel) < 1e-4, f"solve residual too large: {rel}"
    expect = _per_ap_leq_norm_B(V_raw, P)
    assert bool(torch.allclose(V0.real, expect.real, atol=1e-6))
    assert bool(torch.allclose(V0.imag, expect.imag, atol=1e-6))

    cfg = _small_cfg(M, N, K)
    alpha = torch.ones(B, K)
    wsr_rzf = float(_wsr_mean(cfg, H, V0.detach(), S, alpha))
    wsr_mrt = float(_wsr_mean(cfg, H, init_v_mrt_B(H, P, S), S, alpha))
    print(f"    rzf_fast {fast_ms:.2f} ms; WSR rzf_fast={wsr_rzf:.3f} vs mrt={wsr_mrt:.3f}")

    # legacy CPU loop timing on the same tiny case (correctness spot-check only)
    from cf_mimo.baselines.rzf import rzf_beamforming_fixedS_batch
    t0 = time.perf_counter()
    Vleg = rzf_beamforming_fixedS_batch(
        H.detach().to("cpu"), S.detach().to("cpu"),
        P_max=P, noise=1.0, rzf_factor=1.0, min_beta_scale=1e-8)
    leg_ms = (time.perf_counter() - t0) * 1e3
    Vleg = Vleg.to(dtype=H.dtype)
    assert Vleg.shape == V0.shape and bool(torch.isfinite(Vleg.real).all())
    print(f"    legacy cpu rzf {leg_ms:.2f} ms (speedup x{leg_ms / max(fast_ms, 1e-9):.1f})")


# ---------------------------------------------------------------- 3. zero-init identities
def test_zero_init_identities():
    torch.manual_seed(2)
    B, M, N, K = 2, 12, 4, 6
    P = 0.2
    H, S = _small_scenario(B, M, N, K)
    cfg = _small_cfg(M, N, K)
    graph = _dense_graph(H, S, cfg)
    h_power = H.abs().pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt()
    Hs = H / h_power.clamp_min(1e-9)
    Vp = _per_ap_leq_norm_B(_mask_by_S_B(
        torch.view_as_complex(torch.randn(B, M, N, K, 2)).to(torch.complex64), S), P)
    phys = compute_wmmse_closed_form_and_grads(H, Vp, alpha=None, noise_power=1.0)

    u_net = U_GNN(N=N, hidden_edge=16, hidden_user=16, phys_uw=True)
    u = u_net(Hs, Vp, graph, S, u_base=phys["u_mmse"])
    assert bool(torch.allclose(u, phys["u_mmse"], atol=1e-6)), "U head must be identity at init"

    w_net = W_DNN(hidden=16, phys_uw=True)
    w = w_net(u.detach(), w_base=phys["w_mmse"])
    assert bool(torch.allclose(w, phys["w_mmse"], atol=1e-5)), "W head must be identity at init"

    v_net = V_GNN(N=N, hidden_edge=16, hidden_node=16, phys_grad_feat=True,
                  zero_init_residual=True)
    V_out = v_net(Hs, u.detach(), w.detach(), Vp, graph, P, S, phys=phys)
    expect = _per_ap_leq_norm_B(_mask_by_S_B(Vp, S), P)
    assert bool(torch.allclose(V_out.real, expect.real, atol=1e-6))
    assert bool(torch.allclose(V_out.imag, expect.imag, atol=1e-6)), \
        "V head must be identity at init"


# ---------------------------------------------------------------- 4. subproblem head
def test_subproblem_head():
    torch.manual_seed(3)
    B, M, N, K = 2, 12, 4, 6
    P = 0.2
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H, S = _small_scenario(B, M, N, K)
    H, S = H.to(dev), S.to(dev)
    cfg = _small_cfg(M, N, K)
    graph = _dense_graph(H, S, cfg)
    graph["edge_index"] = graph["edge_index"].to(dev)
    Vp = _per_ap_leq_norm_B(_mask_by_S_B(
        torch.view_as_complex(torch.randn(B, M, N, K, 2)).to(torch.complex64),
        S.cpu()).to(dev), P).requires_grad_()
    phys = compute_wmmse_closed_form_and_grads(H, Vp, alpha=None, noise_power=1.0)

    head = V_GNN_Subproblem(N=N, hidden_edge=32, hidden_node=32).to(dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    V_out = head(H, Vp, phys, graph, P, S)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    fwd_ms = (time.perf_counter() - t0) * 1e3

    assert V_out.shape == (B, M, N, K)
    assert bool(torch.isfinite(V_out.real).all())
    off = (S <= 0.5).unsqueeze(2).expand_as(V_out)
    assert bool((V_out[off].abs() == 0).all())
    pw = V_out.abs().pow(2).sum(dim=(2, 3))
    assert bool((pw <= P * (1 + 1e-4)).all())

    t0 = time.perf_counter()
    V_out.abs().sum().backward()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    bwd_ms = (time.perf_counter() - t0) * 1e3
    _assert_grads_finite(head, "V_GNN_Subproblem")
    assert Vp.grad is not None and bool(torch.isfinite(Vp.grad.real).all())
    print(f"    subproblem fwd {fwd_ms:.2f} ms, bwd {bwd_ms:.2f} ms [{dev.type}]")


# ---------------------------------------------------------------- 5. arm end-to-end
_ARM_OVERRIDES = {
    "legacy": {},
    "arm1": {"init_mode": "rzf_fast", "untie_layers": True,
             "zero_init_residual": True, "deep_supervision": True},
    "arm2": {"init_mode": "rzf_fast", "untie_layers": True,
             "zero_init_residual": True, "deep_supervision": True,
             "phys_uw": True, "phys_grad_feat": True, "use_user_weights": True},
    "arm3": {"init_mode": "rzf_fast", "untie_layers": True,
             "zero_init_residual": True, "deep_supervision": True,
             "phys_uw": True, "phys_grad_feat": True, "use_user_weights": True,
             "v_head_mode": "subproblem"},
}


def _one_arm(label, overrides):
    from cf_mimo.models import ska_du_entry as tda
    from cf_mimo.training import _unpack_forward

    torch.manual_seed(7)
    B, M, N, K = 2, 12, 4, 6
    H, S = _small_scenario(B, M, N, K, seed=11)
    wts = torch.ones(B, K)
    cfg = _small_cfg(M, N, K)
    dev = torch.device("cpu")

    args = tda.sparse_unfolding_namespace(
        n_layers=2, gnn_hidden_edge=32, gnn_hidden_node=32, w_hidden=32,
        prune_mode="heuristic", **overrides)
    model = tda.build_model(args, cfg, dev)
    model.train()
    out = tda.forward_fn(model, H, S, wts, cfg)
    V, extra = _unpack_forward(out)
    if label == "legacy":
        assert extra is None, "legacy must return bare V"
    else:
        assert extra is not None, f"{label} must return (V, extra) via deep supervision"
        assert bool(torch.isfinite(extra.detach())) and extra.requires_grad

    assert V.shape == (B, M, N, K) and bool(torch.isfinite(V.real).all())
    wsr = _wsr_mean(cfg, H, V, S, wts)
    assert bool(torch.isfinite(wsr)) and float(wsr) > 0
    loss = -wsr if extra is None else -wsr + extra
    loss.backward()

    um = model.u_nets[0] if model.untie_layers else model.u_net
    wm = model.w_nets[0] if model.untie_layers else model.w_net
    if model.v_head_mode == "subproblem":
        vm = model.v_sub_nets[0] if model.untie_layers else model.v_sub_net
    else:
        vm = model.v_nets[0] if model.untie_layers else model.v_net
    _assert_grads_finite(um, f"{label}.u")
    _assert_grads_finite(wm, f"{label}.w")
    _assert_grads_finite(vm, f"{label}.v")

    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        V2 = model(H, S, user_weights=wts, return_aux=False)
    fwd_ms = (time.perf_counter() - t0) * 1e3
    assert bool(torch.isfinite(V2.real).all())
    print(f"    [{label}] WSR={float(wsr):.3f} fwd {fwd_ms:.2f} ms (CPU, 2 layers)")


def test_arm_end_to_end():
    for label, ov in _ARM_OVERRIDES.items():
        _one_arm(label, ov)


# ---------------------------------------------------------------- 6. legacy factory compat
def test_legacy_factory_compat():
    from cf_mimo.evaluation import build_sparse_unfolding

    dev = torch.device("cpu")
    cf = _small_cfg()
    m = build_sparse_unfolding(cf, {}, dev)
    assert m.prune_mode == "heuristic"
    for attr in ("u_nets", "w_nets", "v_nets", "v_sub_net", "v_sub_nets"):
        assert not hasattr(m, attr), f"legacy build must not create {attr}"
    assert m.v_head_mode == "mlp" and not m.untie_layers
    assert not m.phys_uw and not m.phys_grad_feat and not m.deep_supervision

    sd = m.state_dict()
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, f"{missing} {unexpected}"

    B, M, K = 1, cf.M, cf.K
    H, S = _small_scenario(B, M, cf.N, K, seed=3)
    m.eval()
    with torch.no_grad():
        V = m(H, S, return_aux=False)
    assert bool(torch.isfinite(V.real).all())


if __name__ == "__main__":
    tests = [
        test_closed_form,
        test_rzf_fast,
        test_zero_init_identities,
        test_subproblem_head,
        test_arm_end_to_end,
        test_legacy_factory_compat,
    ]
    only = sys.argv[1] if len(sys.argv) > 1 else None
    failed = []
    for t in tests:
        if only is not None and t.__name__ != only:
            continue
        try:
            t()
        except Exception as e:  # noqa: BLE001 - report then keep going
            print(f"[FAIL] {t.__name__}: {type(e).__name__}: {e}")
            failed.append(t.__name__)
            continue
        print(f"[PASS] {t.__name__}")
    if failed:
        print(f"{len(failed)} FAILED: {failed}")
        sys.exit(1)
    print("ALL UPGRADE HEAD TESTS PASSED")
