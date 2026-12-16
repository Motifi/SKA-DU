# -*- coding: utf-8 -*-
"""Unit tests for the fair, physics-free GNN baselines.

These tests pin the contract of ``cf_mimo.models.blackbox_gnn``:

* the public ``BlackBoxGNN(N=4, P_max=0.2, AP_limit=8, residual=False)`` API,
  the SKA-DU deep-supervision attributes and the parameter-fairness budget
  (568632 +-10%, no padding, no mounted SKA-DU modules);
* GNN-Direct and RZF + GNN-Res both forward/backward with every parameter on a
  gradient path (no isolated gradient) and both use the same S-mask and
  per-AP power projection;
* the candidate graph is the SKA-DU physics rule, built exactly once, and is
  derived from the RZF seed -- which GNN-Direct uses *only* for the graph,
  never as an input feature or additive skip;
* RZF + GNN-Res starts from the seed and learns a complex residual;
* the interface stays valid for different ``M`` / ``K`` on one parameter set.

Run from the repository root:
    $env:PYTHONPATH=(Resolve-Path .\\src).Path; $env:OMP_NUM_THREADS='1';
    .\\.venv\\Scripts\\python.exe -m unittest tests.test_blackbox_gnn -v
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

import cf_mimo.models.blackbox_gnn as bgnn
from cf_mimo.models.blackbox_gnn import BlackBoxGNN
from cf_mimo.models.ska_du.model import (
    SparseUnfoldingBeamformer,
    init_v_rzf_B_fast,
)
from cf_mimo.models.ska_du_entry import forward_fn
from cf_mimo.physics import cal_weighted_sum_rate

# SKA-DU's active forward path has 568632 parameters (see
# scripts/measure/build_main_comparison_table.py).  The fairness band is +-10%.
PARAM_TARGET = 568_632
PARAM_TOL = 0.10
EXPECTED_PARAMS = 573_984  # 4 layers x (edge 128 / AP 128 / UE 128 / head 64)


def _inputs(B=2, M=10, N=4, K=6, seed=0, serves=2):
    """Random complex channel and a 0/1 association with `serves` APs per UE."""
    g = torch.Generator().manual_seed(seed)
    H = torch.randn(B, M, N, K, generator=g, dtype=torch.complex64)
    S = torch.zeros(B, M, K)
    n_serv = max(1, min(int(serves), M))
    for b in range(B):
        for k in range(K):
            ap = torch.randperm(M, generator=g)[:n_serv]
            S[b, ap, k] = 1.0
    return H, S


def _weights(B, K, seed=123):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(B, K, generator=g) + 0.5


def _param_count(model):
    return sum(p.numel() for p in model.parameters())


def _assert_feasible(testcase, V, S, P_max, atol=1e-5):
    """Support (V == 0 off S) and per-AP power (<= P_max) hold for V."""
    testcase.assertTrue(torch.isfinite(V).all())
    off_support = V.detach().abs().sum(dim=2)[S == 0]
    testcase.assertTrue(
        off_support.numel() == 0 or float(off_support.abs().max()) == 0.0,
        "beamformer must be zero on non-serving edges",
    )
    ap_power = (V.detach().abs() ** 2).sum(dim=(2, 3))
    testcase.assertLessEqual(float(ap_power.max()), P_max * (1.0 + atol))


def _ska_du_reference_mask(H, V_graph, S, AP_limit):
    """Call SKA-DU's own physics graph rule (it only reads self.AP_limit)."""
    shim = SimpleNamespace(AP_limit=int(AP_limit))
    return SparseUnfoldingBeamformer._dynamic_edge_mask(
        shim, H, V_graph, S, C_h_mul=3, C_eff_mul=3, s_thr=0.01
    )


class TestBlackBoxGNN(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    # ------------------------------------------------------------------
    # Public API, fairness budget, no mounted / dead modules
    # ------------------------------------------------------------------
    def test_public_api_and_parameter_budget(self):
        direct = BlackBoxGNN()
        self.assertEqual(direct.N, 4)
        self.assertEqual(direct.P_max, 0.2)
        self.assertEqual(direct.AP_limit, 8)
        self.assertFalse(direct.residual)
        self.assertEqual(direct.n_layers, 4)
        # SKA-DU deep-supervision interface (same attribute names/values).
        self.assertTrue(direct.deep_supervision)
        self.assertAlmostEqual(direct.deep_supervision_weight, 0.3)

        res = BlackBoxGNN(N=4, P_max=0.2, AP_limit=8, residual=True)
        self.assertTrue(res.residual)

        n_direct = _param_count(direct)
        n_res = _param_count(res)
        self.assertEqual(n_direct, EXPECTED_PARAMS)
        self.assertEqual(n_res, EXPECTED_PARAMS)
        for n in (n_direct, n_res):
            self.assertLessEqual(abs(n - PARAM_TARGET), PARAM_TOL * PARAM_TARGET)

        # Fair comparison: same parameter names and shapes in both variants.
        shapes_direct = {k: tuple(v.shape) for k, v in direct.state_dict().items()}
        shapes_res = {k: tuple(v.shape) for k, v in res.state_dict().items()}
        self.assertEqual(shapes_direct, shapes_res)

        # Four layers carry independent (untied) weights.
        for attr in ("edge_encs", "ap_upds", "ue_upds", "v_heads"):
            layers = getattr(direct, attr)
            self.assertEqual(len(layers), 4)
            ptrs = {layers[i].lin_in.weight.data_ptr() for i in range(4)}
            self.assertEqual(len(ptrs), 4, f"{attr} layers share weights")

        # No SKA-DU module is mounted and no physics head is present.
        for model in (direct, res):
            self.assertFalse(
                any(isinstance(m, SparseUnfoldingBeamformer) for m in model.modules())
            )
            self.assertFalse(
                any(
                    type(m).__module__.startswith("cf_mimo.models.ska_du")
                    for m in model.modules()
                )
            )
            self.assertFalse(hasattr(model, "v_sub_net"))
            self.assertFalse(hasattr(model, "u_net"))
            self.assertFalse(hasattr(model, "w_net"))

        # Constructor validation.
        for kwargs in ({"N": 0}, {"P_max": 0.0}, {"P_max": -1.0}, {"AP_limit": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                BlackBoxGNN(**kwargs)

    # ------------------------------------------------------------------
    # Forward: shape, support, power, deep-supervision snapshots, aux
    # ------------------------------------------------------------------
    def test_forward_support_power_and_deep_supervision(self):
        H, S = _inputs(B=2, M=10, K=6)
        weights = _weights(2, 6)
        for residual in (False, True):
            with self.subTest(residual=residual):
                model = BlackBoxGNN(residual=residual).train()
                V = model(H, S, weights, return_aux=False)
                self.assertEqual(tuple(V.shape), (2, 10, 4, 6))
                self.assertTrue(torch.is_complex(V))
                _assert_feasible(self, V, S, model.P_max)

                # Every intermediate layer is a valid, feasible beamformer.
                self.assertEqual(len(model.last_layer_vs), 4)
                for layer_v in model.last_layer_vs:
                    self.assertEqual(tuple(layer_v.shape), (2, 10, 4, 6))
                    self.assertTrue(layer_v.requires_grad)
                    _assert_feasible(self, layer_v, S, model.P_max)

                # return_aux mirrors SKA-DU's aux structure.
                V2, aux = model(H, S, weights, return_aux=True)
                self.assertTrue(torch.equal(V.detach(), V2.detach()))
                self.assertEqual(set(aux), {"S", "layers", "config"})
                self.assertEqual(len(aux["layers"]), 4)
                sr = aux["layers"][-1]["sum_rate_B"]
                ref = cal_weighted_sum_rate(None, H, V2, S, alpha=None).sum(dim=1)
                self.assertTrue(
                    torch.allclose(sr.float(), ref.detach().cpu().float(), atol=1e-5)
                )

        # eval() also exposes last_layer_vs (SKA-DU parity).
        model = BlackBoxGNN().eval()
        with torch.no_grad():
            model(H, S, weights)
        self.assertEqual(len(model.last_layer_vs), 4)

        # Smaller/larger power budget is enforced.
        tight = BlackBoxGNN(P_max=0.05).eval()
        with torch.no_grad():
            V_tight = tight(H, S, weights)
        _assert_feasible(self, V_tight, S, 0.05)

    def test_forward_input_validation_and_user_weights(self):
        H, S = _inputs(B=2, M=8, K=5)
        model = BlackBoxGNN().eval()
        with torch.no_grad():
            # [K] and [B, K] weights are both accepted.
            self.assertEqual(model(H, S, torch.ones(5)).shape, H.shape)
            self.assertEqual(model(H, S, torch.ones(2, 5)).shape, H.shape)
            # None -> SKA-DU energy-based weights.
            self.assertEqual(model(H, S, None).shape, H.shape)
        with self.assertRaises(TypeError):
            model(H.real, S)
        with self.assertRaises(ValueError):
            model(H, S[:, :-1, :])
        with self.assertRaises(ValueError):
            BlackBoxGNN(N=3)(H, S)
        with self.assertRaises(ValueError):
            model(H, S, torch.ones(2, 4))

        # Empty association: still a valid (all-zero) beamformer, no NaN.
        _, S_empty = _inputs(B=2, M=8, K=5)
        S_empty = torch.zeros_like(S_empty)
        with torch.no_grad():
            V_empty = model(H, S_empty)
        self.assertEqual(float(V_empty.abs().max()), 0.0)

    # ------------------------------------------------------------------
    # Backward in both variants, no isolated gradient
    # ------------------------------------------------------------------
    def test_backward_both_variants_no_isolated_gradient(self):
        H, S = _inputs(B=2, M=10, K=6)
        weights = _weights(2, 6)
        groups = ("edge_encs", "ap_upds", "ue_upds", "v_heads", "ap_emb", "ue_emb")
        for residual in (False, True):
            for seed in (0, 1, 2):
                with self.subTest(residual=residual, seed=seed):
                    torch.manual_seed(seed)
                    model = BlackBoxGNN(residual=residual).train()
                    V = model(H, S, weights)
                    # Training objective: weighted sum rate plus the same
                    # weighted deep-supervision auxiliary loss SKA-DU uses.
                    loss = -cal_weighted_sum_rate(
                        None, H, V, S, alpha=weights
                    ).sum()
                    for i, layer_v in enumerate(model.last_layer_vs[:-1]):
                        rates_l = cal_weighted_sum_rate(
                            None, H, layer_v, S, alpha=weights
                        )
                        loss = loss - 0.3 * (i + 1) * rates_l.sum()
                    loss.backward()

                    # No parameter -- not even a single tensor element -- may be
                    # left out of the gradient path in either variant.
                    for name, p in model.named_parameters():
                        self.assertIsNotNone(p.grad, f"isolated parameter: {name}")
                        self.assertTrue(
                            torch.isfinite(p.grad).all(),
                            f"non-finite grad: {name}",
                        )
                        self.assertGreater(
                            float(p.grad.detach().abs().sum()),
                            0.0,
                            f"zero-gradient (isolated) parameter: {name}",
                        )

                    # Every sub-module group actually receives gradient signal.
                    for group in groups:
                        total = sum(
                            float(p.grad.detach().abs().sum())
                            for name, p in model.named_parameters()
                            if name.startswith(group)
                        )
                        self.assertGreater(total, 0.0, f"no gradient into {group}")

                    # One optimiser step stays finite (training stability).
                    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
                    opt.step()
                    for name, p in model.named_parameters():
                        self.assertTrue(torch.isfinite(p).all(), name)

    # ------------------------------------------------------------------
    # Static graph: SKA-DU rule, built once, independent of the variant
    # ------------------------------------------------------------------
    def test_static_graph_matches_ska_du_rule_and_is_built_once(self):
        H, S = _inputs(B=2, M=30, K=6, seed=21)
        S = S.float()
        V0 = init_v_rzf_B_fast(H, 0.2, S)
        ref = _ska_du_reference_mask(H, V0, S, AP_limit=8)

        masks = {}
        for residual in (False, True):
            with self.subTest(residual=residual):
                model = BlackBoxGNN(residual=residual).eval()
                with patch.object(
                    bgnn, "build_physics_edge_mask",
                    wraps=bgnn.build_physics_edge_mask,
                ) as spy:
                    with torch.no_grad():
                        model(H, S)
                # Graph is built exactly once per forward, not per layer.
                self.assertEqual(spy.call_count, 1)
                self.assertTrue(torch.equal(model.last_edge_mask, ref))
                masks[residual] = model.last_edge_mask

        # Both variants share the same candidate graph.
        self.assertTrue(torch.equal(masks[False], masks[True]))

        # Paper rule: all serving edges are sacred and each UE keeps at most
        # 2 * C = 2 * min(M, 3 * AP_limit) candidate edges.
        serving = S > 0.01
        self.assertTrue(bool(model.last_edge_mask[serving].all()))
        nonserving = (model.last_edge_mask & ~serving).sum(dim=1)
        self.assertLessEqual(int(nonserving.max()), 2 * 24)
        self.assertGreaterEqual(int(model.last_edge_mask.sum()), int(serving.sum()))

        # Small M: C clamps to M, the rule still matches SKA-DU, and the whole
        # forward calls the reused SKA-DU RZF initialiser exactly once.
        H_small, S_small = _inputs(B=1, M=7, K=4, seed=22)
        model_small = BlackBoxGNN().eval()
        V0_small = init_v_rzf_B_fast(H_small, 0.2, S_small)
        ref_small = _ska_du_reference_mask(H_small, V0_small, S_small, AP_limit=8)
        with patch.object(
            bgnn, "init_v_rzf_B_fast", wraps=init_v_rzf_B_fast
        ) as init_spy:
            with torch.no_grad():
                model_small(H_small, S_small)
        self.assertEqual(init_spy.call_count, 1)
        self.assertEqual(init_spy.call_args.args[1], model_small.P_max)
        self.assertTrue(torch.equal(model_small.last_edge_mask, ref_small))

        # AP_limit changes C exactly as 3 * AP_limit.
        model_ap2 = BlackBoxGNN(AP_limit=2).eval()
        V0_ap2 = init_v_rzf_B_fast(H_small, 0.2, S_small)
        ref_ap2 = _ska_du_reference_mask(H_small, V0_ap2, S_small, AP_limit=2)
        with torch.no_grad():
            model_ap2(H_small, S_small)
        self.assertTrue(torch.equal(model_ap2.last_edge_mask, ref_ap2))

    # ------------------------------------------------------------------
    # Direct: seed is graph-only -- no input feature, no additive skip
    # ------------------------------------------------------------------
    def test_direct_uses_rzf_seed_only_for_graph(self):
        H, S = _inputs(B=1, M=6, K=4, seed=5)
        B, M, N, K = H.shape
        fixed_mask = torch.ones(B, M, K, dtype=torch.bool)
        g = torch.Generator().manual_seed(1)
        canary_a = torch.randn(B, M, N, K, generator=g, dtype=torch.complex64) * 0.1
        canary_b = -canary_a + 0.01

        def run(model, canary):
            with patch.object(
                bgnn, "build_physics_edge_mask", return_value=fixed_mask
            ) as graph_call, patch.object(
                BlackBoxGNN, "_init_beamformer",
                new=lambda self, Hx, Sx: canary,
            ):
                out = model(H, S)
            return out, graph_call

        direct = BlackBoxGNN(residual=False).eval()
        with torch.no_grad():
            v_a, call_a = run(direct, canary_a)
            v_b, _ = run(direct, canary_b)
        # With the graph held fixed, the Direct output cannot depend on the
        # seed at all -- it is never an input feature and never a skip term.
        self.assertTrue(torch.equal(v_a, v_b))
        # The seed is still passed to the graph builder (graph-only usage).
        self.assertTrue(torch.equal(call_a.call_args.args[1], canary_a))

        # Res, by contrast, starts from the seed and therefore does depend on it.
        res = BlackBoxGNN(residual=True).eval()
        with torch.no_grad():
            r_a, _ = run(res, canary_a)
            r_b, _ = run(res, canary_b)
        self.assertFalse(torch.allclose(r_a, r_b))

        # Res starts from V0: at initialisation the iterate is already within a
        # fraction of a percent of the RZF seed (exact after zeroing the head).
        torch.manual_seed(0)
        res_init = BlackBoxGNN(residual=True).eval()
        with torch.no_grad():
            v_init = res_init(H, S)
            v0_init = res_init.last_v0
        rel_start_error = float(
            (v_init - v0_init).abs().max() / v0_init.abs().max().clamp_min(1e-9)
        )
        self.assertLess(rel_start_error, 0.02)

        # Zeroed head: Direct has no MRT/seed skip to fall back on ...
        for head in direct.v_heads:
            nn.init.zeros_(head.lin_out.weight)
            nn.init.zeros_(head.lin_out.bias)
        with torch.no_grad():
            v_zero = direct(H, S)
        self.assertEqual(float(v_zero.abs().max()), 0.0)
        # ... while Res collapses exactly onto its RZF seed V0.
        for head in res.v_heads:
            nn.init.zeros_(head.lin_out.weight)
            nn.init.zeros_(head.lin_out.bias)
        with torch.no_grad():
            v_res_zero = res(H, S)
        v0 = init_v_rzf_B_fast(H, res.P_max, S)
        self.assertTrue(torch.allclose(v_res_zero, v0, atol=1e-6, rtol=0.0))

        # The phase-aligned coordinate map is unitary / invertible.
        h = torch.randn(7, 4, generator=torch.Generator().manual_seed(3),
                        dtype=torch.complex64)
        phase = BlackBoxGNN._aligned_phase(h)
        self.assertTrue(torch.allclose(phase.abs(), torch.ones_like(phase.abs())))
        z = torch.randn_like(h)
        self.assertTrue(torch.allclose(phase * (phase.conj() * z), z, atol=1e-6))

    # ------------------------------------------------------------------
    # One parameter set, several K / M (and no lazy parameters)
    # ------------------------------------------------------------------
    def test_different_k_and_m_same_instance(self):
        model = BlackBoxGNN(residual=False).eval()
        names_before = set(dict(model.named_parameters()))
        n_before = _param_count(model)
        cases = [(6, 1), (10, 3), (12, 6), (30, 8), (5, 8)]
        for M, K in cases:
            with self.subTest(M=M, K=K):
                H, S = _inputs(B=2, M=M, N=4, K=K, seed=100 + K)
                with torch.no_grad():
                    V = model(H, S)
                self.assertEqual(tuple(V.shape), (2, M, 4, K))
                self.assertEqual(tuple(model.last_edge_mask.shape), (2, M, K))
                _assert_feasible(self, V, S, model.P_max)
                self.assertEqual(len(model.last_layer_vs), 4)
        # Forward never creates/loses parameters (fully data-dependent M, K).
        self.assertEqual(set(dict(model.named_parameters())), names_before)
        self.assertEqual(_param_count(model), n_before)

        res = BlackBoxGNN(residual=True).eval()
        H, S = _inputs(B=1, M=5, K=7, seed=7)
        with torch.no_grad():
            V = res(H, S)
        self.assertEqual(tuple(V.shape), (1, 5, 4, 7))
        _assert_feasible(self, V, S, res.P_max)

    # ------------------------------------------------------------------
    # Deep-supervision contract consumed by the SKA-DU training entry
    # ------------------------------------------------------------------
    def test_deep_supervision_matches_ska_du_training_entry(self):
        H, S = _inputs(B=2, M=8, K=5, seed=11)
        weights = _weights(2, 5)
        cfg = SimpleNamespace(M=8, N=4, K=5, P_max=0.2, AP_limit=8)
        model = BlackBoxGNN(residual=True).train()

        out = forward_fn(model, H, S, weights, cfg)
        self.assertIsInstance(out, tuple)
        V, extra = out
        self.assertEqual(tuple(V.shape), H.shape)
        self.assertTrue(extra.requires_grad)

        # Same combined objective the paper training loop differentiates.
        loss = -cal_weighted_sum_rate(cfg, H, V, S, alpha=weights).sum() + extra
        loss.backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)

        # Disabling the flag restores the plain forward contract.
        model.zero_grad(set_to_none=True)
        model.deep_supervision = False
        out_plain = forward_fn(model, H, S, weights, cfg)
        self.assertIsInstance(out_plain, torch.Tensor)
        self.assertIsNone(model.last_layer_vs)

    # ------------------------------------------------------------------
    # Checkpoint round-trip and eval determinism
    # ------------------------------------------------------------------
    def test_state_dict_roundtrip_and_determinism(self):
        H, S = _inputs(B=1, M=9, K=5, seed=13)
        first = BlackBoxGNN(residual=False).eval()
        second = BlackBoxGNN(residual=False).eval()
        second.load_state_dict(first.state_dict(), strict=True)
        with torch.no_grad():
            v1 = first(H, S)
            v2 = second(H, S)
            v1_again = first(H, S)
        self.assertTrue(torch.equal(v1, v2))
        self.assertTrue(torch.equal(v1, v1_again))
        self.assertTrue(torch.equal(first.last_edge_mask, second.last_edge_mask))


if __name__ == "__main__":
    unittest.main()
