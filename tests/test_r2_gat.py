import math
import unittest
from unittest.mock import patch

import torch

from cf_mimo.evaluation.supplement import samples, check_and_score
from cf_mimo.models.bipartite_gat import BipartiteGAT, _pool
from cf_mimo.models.ska_du import SKA_DU
from cf_mimo.models.ska_du_entry import forward_fn


class BipartiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cf, h, s, a = samples(30, maps=1)
        cls.h, cls.s, cls.a = h[:2], s[:2], a[:2]
        cls.x = cls.h / math.sqrt(cls.cf.noise_power)

    def setUp(self):
        torch.manual_seed(1234)
        self.model = BipartiteGAT()

    def test_multihead_is_a_weighted_sum_not_max(self):
        z = torch.tensor([[1., 2., 3., 4.], [3., 6., 9., 12.]])
        score = torch.log(torch.tensor([[1., 3.], [1., 1.]]))
        pooled = _pool(z, score, torch.tensor([0, 0]), 2)
        torch.testing.assert_close(pooled, torch.tensor([[2., 4., 4.5, 6.], [0., 0., 0., 0.]]))

    def test_shared_graph_budget_projection_and_supervision(self):
        m = self.model
        self.assertEqual(len({id(layer) for layer in m.layers}), 4)
        self.assertLess(abs(sum(p.numel() for p in m.parameters()) / 568632 - 1), .1)
        with patch.object(torch.linalg, "solve", wraps=torch.linalg.solve) as solve:
            v, ds = forward_fn(m, self.x, self.s, self.a, self.cf)
            self.assertEqual(solve.call_count, 1)
        self.assertEqual(len(m.last_layer_vs), 4)
        ref = SKA_DU(self.cf)
        seed = ref._make_init(self.x, self.s, "rzf_fast")
        torch.testing.assert_close(m.last_v0, seed, atol=0, rtol=0)
        self.assertTrue(torch.equal(m.last_edge_mask, ref._dynamic_edge_mask(self.x, seed, self.s)))
        for beam in m.last_layer_vs:
            check_and_score(self.cf, self.h, self.s, self.a, beam)
        score = check_and_score(self.cf, self.h, self.s, self.a, v)[0]
        (ds - score.mean()).backward()
        for name, p in m.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().max() > 0, name)

    def test_cartesian_bias_is_independent_of_antenna_phase(self):
        m = self.model.eval()
        with torch.no_grad():
            for layer in m.layers:
                layer.decode.weight.zero_()
                layer.decode.bias.zero_()
            m.layers[-1].decode.bias[1] = .1
            v = m(self.x, self.s, self.a)
            target = m.last_v0.clone()
            target[:, :, 0] += .005j * self.s
            from cf_mimo.physics import _per_ap_leq_norm_B
            torch.testing.assert_close(v, _per_ap_leq_norm_B(target, .2), rtol=1e-5, atol=1e-7)

    def test_no_sample_mixing_or_user_order_dependence(self):
        m = self.model.eval()
        with torch.no_grad():
            v = m(self.x, self.s, self.a)
            perm = torch.randperm(30)
            vp = m(self.x[:1, ..., perm], self.s[:1, ..., perm], self.a[:1, perm])
            torch.testing.assert_close(vp, v[:1, ..., perm], rtol=.001, atol=2e-5)
            self.assertEqual(m(self.x, self.s * 0, self.a).abs().max().item(), 0.)
