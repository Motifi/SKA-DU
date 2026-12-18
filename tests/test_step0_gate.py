"""Check all ten physical solvers and the actual edge encoder inputs."""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.supplement import count_params
from cf_mimo.evaluation.step0_gate import GRID, decide, paired_rows, paired_stats
from cf_mimo.models.ska_du_entry import sparse_unfolding_namespace
from cf_mimo.models.supplement import GATE, build_variant
from scripts.train.train_ska_du import PAPER_MODEL_DEFAULTS


class GateModelTest(unittest.TestCase):
    def test_closed_form_features_and_compact_state(self):
        cfg = SimpleNamespace(M=6, N=4, K=3, P_max=.2, AP_limit=2, UE_limit=3)
        args = sparse_unfolding_namespace(**PAPER_MODEL_DEFAULTS)
        args.n_layers = args.graph_refresh_every = 10
        args.variant = "no_uw"
        torch.manual_seed(42)
        old = build_variant(args, cfg, "cpu").eval()
        args.variant = GATE
        torch.manual_seed(42)
        new = build_variant(args, cfg, "cpu").eval()
        self.assertEqual(count_params(GATE, new), (1058670, 1058670))
        self.assertEqual(list(dict(new.named_children())), ["v_sub_nets"])
        self.assertTrue(all(k.startswith("v_sub_nets.") for k in new.state_dict()))
        for k, v in new.state_dict().items():
            self.assertTrue(torch.equal(v, old.state_dict()[k]))
        new.load_state_dict({k: v for k, v in old.state_dict().items()
                             if k.startswith("v_sub_nets.")}, strict=True)
        h = torch.randn(2, 6, 4, 3, dtype=torch.complex64)
        s = torch.eye(3).repeat(2, 2, 1)
        alpha = torch.rand(2, 3) + .5
        expected = []
        observed = []

        def check_physics(module, args):
            channel, v, phys, graph = args[:4]
            g = channel.flatten(1, 2).mH @ v.flatten(1, 2)
            d = g.diagonal(dim1=1, dim2=2)
            r = g.abs().square().sum(2) + 1
            u = d / r
            w = (1 - d.abs().square() / r).clamp_min(1e-6).reciprocal()
            torch.testing.assert_close(phys["u_mmse"], u)
            torch.testing.assert_close(phys["w_mmse"], w)
            torch.testing.assert_close(phys["a_coeff"], alpha * w * u.abs().square())
            torch.testing.assert_close(phys["c_coeff"], alpha * w * u)
            dst, size = graph["edge_index"][1], graph["nodes_per_batch"]
            b, k = dst // size, dst % size
            expected.append(torch.stack([u.real, u.imag, w.log()], -1)[b, k - cfg.M])

        def check_features(module, args):
            observed.append(args[0][:, 8 * cfg.N + 1:8 * cfg.N + 4])

        for layer in new.v_sub_nets:
            layer.register_forward_pre_hook(check_physics)
            layer.edge_enc.register_forward_pre_hook(check_features)
        with torch.no_grad():
            for model in (old, new):
                model(h, s, user_weights=alpha, return_aux=False)
        self.assertEqual((len(expected), len(observed), len(new.last_layer_vs)), (10, 10, 10))
        for target, actual in zip(expected, observed, strict=True):
            torch.testing.assert_close(actual, target)
        for ref, actual in zip(old.last_layer_vs, new.last_layer_vs, strict=True):
            torch.testing.assert_close(actual, ref, rtol=0, atol=0)


class GateDecisionTest(unittest.TestCase):
    def setUp(self):
        self.curves = pd.DataFrame([dict(panel=panel, x=i, n=1000, delta=-.5,
                                         ci95_low=-.6, ci95_high=-.4)
                                    for panel, n in GRID.items() for i in range(n)])
        self.rules = dict(max_loss=.5, min_cpu_reduction_pct=20, max_point_loss=.5)

    def test_inclusive_thresholds_and_each_veto(self):
        limit = 42.12 * .8
        self.assertEqual(decide(204.21, limit, self.curves, self.rules)["verdict"], "GO")
        for score, cpu in ((204.2099, limit), (204.21, limit + 1e-5)):
            self.assertEqual(decide(score, cpu, self.curves, self.rules)["verdict"], "NO-GO")
        self.curves.loc[0, "delta"] = -.50001
        result = decide(205., 31., self.curves, self.rules)
        self.assertEqual(result["verdict"], "NO-GO")
        self.assertEqual(len(result["failures"]), 1)

    def test_paired_topology_interval_and_reject_bad_grid(self):
        sid = np.arange(1000)
        ref = pd.DataFrame(dict(sample_id=sid, map_idx=sid // 10, fade_idx=sid % 10, wsr=100.))
        values = np.zeros((1000, 3))
        values[:, 0] = np.where(sid < 500, 99., 101.)
        stats = paired_stats(paired_rows(values, ref))
        self.assertEqual(stats["delta"], 0.)
        self.assertAlmostEqual(stats["ci95_high"], 1.9842169515 / np.sqrt(99))
        with self.assertRaises(AssertionError):
            paired_rows(values, ref.iloc[::-1])
        with self.assertRaises(ValueError):
            decide(205, 32, self.curves.iloc[1:], self.rules)
