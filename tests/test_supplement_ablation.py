"""Supplement component-ablation switches for the paper SKA-DU forward pass.

The four switches selected by ``s_cfg["supplement_ablation"]`` are forward-only:
``no_curvature`` (force delta_log_a = 0), ``no_gradient`` (force
delta_B_full = 0, keeping every physical edge feature), ``no_uw`` (skip the
learned U/W heads in every layer and feed the closed-form u_mmse / w_mmse to the
V subproblem) and ``no_damping`` (pin tau = 1, keeping lambda).

Two properties are checked for every arm:

* the arm is a *single-variable* edit -- with identical weights it reproduces
  bit-exactly the full model with that one term surgically removed, which is
  what separates an ablation from "some other model";
* the arm keeps the paper model's parameter layout, so a legacy checkpoint
  (which never recorded this option) still loads with ``strict=True`` and the
  default ``"none"`` path is numerically unchanged.

``no_ds`` is intentionally absent: the deep-supervision ablation is done with
``deep_supervision_weight=0`` in the training entry point, not here.
"""
import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from cf_mimo.models import SKA_DU, SparseUnfoldingBeamformer
from cf_mimo.models.ska_du.heads import (
    SUPPLEMENT_ABLATIONS,
    U_GNN,
    W_DNN,
    V_GNN_Subproblem,
)

# The four forward switches (no_ds lives in the training entry point).
ARMS = ("no_curvature", "no_gradient", "no_uw", "no_damping")
N_LAYERS = 4
# Perturbation applied identically to every arm so the zero-initialized
# correction heads stop being identity, i.e. each switch becomes observable.
PERTURB_SEED = 20240117
PERTURB_SCALE = 0.05


class TestSupplementAblation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.net = SimpleNamespace(M=5, N=2, K=3, P_max=0.2, AP_limit=1, UE_limit=3)
        torch.manual_seed(11)
        self.paper = SKA_DU(self.net).eval()
        self.cfg = dict(self.paper.s_cfg)
        # A "legacy" state dict: recorded before supplement_ablation existed, so
        # it carries no trace of the option.
        self.state = {k: v.clone() for k, v in self.paper.state_dict().items()}
        gen = torch.Generator().manual_seed(1234)
        self.H = torch.randn(1, 5, 2, 3, dtype=torch.complex64, generator=gen)
        self.S = torch.tensor(
            [[[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 0, 1]]],
            dtype=torch.float32,
        )

    # ---- helpers ----
    def _build(self, arm, perturb=True):
        """Full-model layout for `arm`, loaded strictly from the legacy state.

        Every arm is built in the same order and perturbed with the same seed, so
        cross-arm comparisons differ only in the ablation itself.
        """
        model = SparseUnfoldingBeamformer(
            self.net, n_layers=N_LAYERS,
            s_cfg=dict(self.cfg, supplement_ablation=arm),
        ).eval()
        loaded = model.load_state_dict(self.state, strict=True)
        self.assertEqual((loaded.missing_keys, loaded.unexpected_keys), ([], []))
        self.assertEqual(list(model.state_dict()), list(self.state))
        if perturb:
            gen = torch.Generator().manual_seed(PERTURB_SEED)
            with torch.no_grad():
                for param in model.parameters():
                    param.add_(
                        torch.randn(param.shape, generator=gen, dtype=param.dtype)
                        * PERTURB_SCALE
                    )
        return model

    def _sub_heads(self, model):
        return list(model.v_sub_nets)

    def _forward(self, model):
        with torch.no_grad():
            return model(self.H, self.S, return_aux=False)

    # ---- surgical interventions used as the single-variable references ----
    def _zero_edge_channels(self, model, stack, channels):
        """Full model with the given edge_dec output channels forced to 0."""
        for head in self._sub_heads(model):
            original = head.edge_dec.forward

            def patched(edge_input, _original=original):
                out = _original(edge_input).clone()
                out[:, channels] = 0.0
                return out

            stack.enter_context(patch.object(head.edge_dec, "forward", patched))

    def _pin_tau_to_one(self, model, stack):
        """Full model with the damping step pinned to 1 (lambda_m untouched)."""
        for head in self._sub_heads(model):
            bias = head.ap_param_head.bias
            original = bias.detach().clone()
            with torch.no_grad():
                bias[1] = 1e6          # sigmoid(1e6) == 1.0 exactly in float32
            stack.callback(self._restore, bias, original)

    @staticmethod
    def _restore(param, value):
        with torch.no_grad():
            param.copy_(value)

    # Plain functions installed as U_GNN / W_DNN forward replacements. Assigned
    # on the class they bind normally, hence the leading instance argument.
    @staticmethod
    def _closed_form_u(_self, H, V, prebuilt_graph, S_soft=None, alpha=None, u_base=None):
        return u_base

    @staticmethod
    def _closed_form_w(_self, u, alpha=None, w_base=None):
        return w_base

    def _use_closed_form_uw(self, model, stack):
        """Full model with the learned U/W heads replaced by the closed form."""
        for cls, replacement in ((U_GNN, self._closed_form_u),
                                 (W_DNN, self._closed_form_w)):
            stack.enter_context(patch.object(cls, "forward", replacement))

    # ---- tests ----
    def test_default_path_matches_legacy_config_bit_exactly(self):
        """Old configs (no option recorded) build the unchanged default path."""
        legacy_cfg = dict(self.cfg)
        legacy_cfg.pop("supplement_ablation", None)
        self.assertNotIn("supplement_ablation", legacy_cfg)
        legacy = SparseUnfoldingBeamformer(
            self.net, n_layers=N_LAYERS, s_cfg=legacy_cfg
        ).eval()
        loaded = legacy.load_state_dict(self.state, strict=True)
        self.assertEqual((loaded.missing_keys, loaded.unexpected_keys), ([], []))
        self.assertEqual(legacy.supplement_ablation, "none")
        # The strict paper model also defaults to the full configuration.
        self.assertEqual(self.paper.supplement_ablation, "none")
        expected = self._forward(self.paper)
        self.assertTrue(torch.equal(expected, self._forward(legacy)))
        self.assertTrue(torch.equal(expected, self._forward(self._build("none", perturb=False))))

    def test_arms_share_one_checkpoint_layout(self):
        """Every arm loads legacy weights strictly and keeps the same parameters."""
        reference_keys = list(self.paper.state_dict())
        reference_numel = sum(p.numel() for p in self.paper.parameters())
        edge_dim = 8 * self.net.N + 6
        for arm in SUPPLEMENT_ABLATIONS:
            with self.subTest(arm=arm):
                model = self._build(arm)
                self.assertEqual(model.supplement_ablation, arm)
                self.assertEqual(list(model.state_dict()), reference_keys)
                self.assertEqual(
                    sum(p.numel() for p in model.parameters()), reference_numel
                )
                for head in self._sub_heads(model):
                    self.assertEqual(head.supplement_ablation, arm)
                    # The physical B_grad / grad_interf features are always fed in,
                    # including under "no_gradient".
                    self.assertEqual(head.edge_enc[0].in_features, edge_dim)

    def test_each_switch_is_a_single_variable_edit(self):
        """Each arm equals the full model with exactly that one term removed."""
        cases = {
            # no_curvature: the last edge_dec channel is delta_log_a.
            "no_curvature": lambda m, s: self._zero_edge_channels(
                m, s, slice(2 * self.net.N, 2 * self.net.N + 1)),
            # no_gradient: the first 2N edge_dec channels are delta_B.
            "no_gradient": lambda m, s: self._zero_edge_channels(
                m, s, slice(0, 2 * self.net.N)),
            "no_uw": self._use_closed_form_uw,
            "no_damping": self._pin_tau_to_one,
        }
        self.assertEqual(set(cases), set(ARMS))
        for arm, intervene in cases.items():
            with self.subTest(arm=arm):
                got = self._forward(self._build(arm))
                reference = self._build("none")
                with contextlib.ExitStack() as stack:
                    intervene(reference, stack)
                    expected = self._forward(reference)
                self.assertTrue(torch.equal(expected, got))

    def test_each_switch_changes_the_forward_pass(self):
        """No switch is a silent no-op, and no two arms coincide."""
        expected = self._forward(self._build("none"))
        outputs = {}
        for arm in ARMS:
            with self.subTest(arm=arm):
                out = self._forward(self._build(arm))
                self.assertTrue(torch.isfinite(out).all())
                self.assertFalse(torch.equal(out, expected), f"{arm} is a no-op")
                outputs[arm] = out
        for i, first in enumerate(ARMS):
            for second in ARMS[i + 1:]:
                with self.subTest(first=first, second=second):
                    self.assertFalse(torch.equal(outputs[first], outputs[second]))

    def test_power_and_service_support(self):
        """Every arm stays inside the per-AP power budget and honours S."""
        p_max = float(self.net.P_max)
        for arm in ("none",) + ARMS:
            with self.subTest(arm=arm):
                V = self._forward(self._build(arm))
                self.assertEqual(V.shape, self.H.shape)
                self.assertTrue(torch.isfinite(V).all())
                ap_power = (V.abs() ** 2).sum(dim=(2, 3))
                self.assertTrue(torch.all(ap_power <= p_max + 1e-5), arm)
                # Zero energy on every non-served (m, k) pair.
                self.assertTrue(torch.all(V.abs().sum(dim=2)[self.S == 0] == 0), arm)

    def test_gradients(self):
        """Subproblem heads stay trainable; only no_uw drops the U/W gradients."""
        for arm in ("none",) + ARMS:
            with self.subTest(arm=arm):
                model = self._build(arm)
                model.zero_grad(set_to_none=True)
                V = model(self.H, self.S, return_aux=False)
                (V.abs() ** 2).sum().backward()
                for head in self._sub_heads(model):
                    for name, param in head.named_parameters():
                        self.assertIsNotNone(param.grad, f"{arm}: {name} has no grad")
                        self.assertTrue(torch.isfinite(param.grad).all(),
                                        f"{arm}: {name} grad not finite")
                self.assertTrue(
                    any(p.grad is not None and p.grad.abs().sum() > 0
                        for p in self._sub_heads(model)[0].edge_dec.parameters()),
                    f"{arm}: edge_dec received no gradient",
                )
                uw_params = [p for n in list(model.u_nets) + list(model.w_nets)
                             for p in n.parameters()]
                if arm == "no_uw":
                    # The heads still exist (state-dict layout) but are not called.
                    self.assertTrue(all(p.grad is None for p in uw_params), arm)
                else:
                    self.assertTrue(all(p.grad is not None for p in uw_params), arm)

    def test_no_uw_skips_the_learned_heads_in_every_layer(self):
        """no_uw calls neither U_GNN nor W_DNN; the full model calls them per layer."""
        for arm, expected_calls in (("none", N_LAYERS), ("no_uw", 0)):
            with self.subTest(arm=arm):
                model = self._build(arm)
                with patch.object(U_GNN, "forward", autospec=True,
                                  side_effect=U_GNN.forward) as u_fwd, \
                     patch.object(W_DNN, "forward", autospec=True,
                                  side_effect=W_DNN.forward) as w_fwd:
                    self._forward(model)
                self.assertEqual(u_fwd.call_count, expected_calls)
                self.assertEqual(w_fwd.call_count, expected_calls)

    def test_rejects_unknown_values_and_paper_ablation_arms(self):
        """Unknown strings raise, and the strict paper SKA_DU only accepts none."""
        for bad in ("no_ds", "", "None", "none ", "NONE", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SparseUnfoldingBeamformer(
                    self.net, n_layers=N_LAYERS,
                    s_cfg=dict(self.cfg, supplement_ablation=bad),
                )
        # Validation is independent of the head mode.
        with self.assertRaises(ValueError):
            SparseUnfoldingBeamformer(self.net, s_cfg={"supplement_ablation": "bogus"})
        with self.assertRaises(ValueError):
            V_GNN_Subproblem(N=self.net.N, supplement_ablation="bogus")
        for arm in ARMS:
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                SKA_DU(self.net, s_cfg={"supplement_ablation": arm})
        self.assertEqual(
            SKA_DU(self.net, s_cfg={"supplement_ablation": "none"}).supplement_ablation,
            "none",
        )


if __name__ == "__main__":
    unittest.main()
