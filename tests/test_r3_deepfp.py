import unittest
from unittest.mock import patch

import torch

from cf_mimo.evaluation.final_r3 import select
from cf_mimo.models.deepfp_journal import JournalDeepFP, direction, fastfp_teacher, gaussian_start
from cf_mimo.physics import cal_weighted_sum_rate, init_v_rzf_B_fast
from cf_mimo.models.ska_du.model import init_v_rzf_B_fast as ska_start


class JournalTest(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(42)
        self.h = torch.randn(8, 4, 4, 5, dtype=torch.complex128, generator=rng)
        self.s = (torch.rand(8, 4, 5, generator=rng) > .3).double()
        self.a = torch.rand(8, 5, generator=rng).double()
        self.v = gaussian_start(self.h, self.s, .2, rng)

    def test_joint_direction(self):
        v = self.v.clone().requires_grad_()
        rate = cal_weighted_sum_rate(None, self.h, v, self.s, self.a)
        g, = torch.autograd.grad(rate.sum(), v)
        z, _ = direction(self.h, self.v, self.a)
        torch.testing.assert_close(g * torch.log(torch.tensor(2., dtype=torch.double))/2,
                                   z * self.s.unsqueeze(2), rtol=1e-10, atol=1e-10)

    def test_teacher_ascent(self):
        v = self.v
        for _ in range(5):
            nxt = fastfp_teacher(self.h, self.s, self.a, v, .2, 1)
            def w(x):
                return cal_weighted_sum_rate(None, self.h, x, self.s, self.a).sum(1)
            self.assertTrue((w(nxt) >= w(v) - 1e-12).all())
            self.assertLessEqual(nxt.abs().square().sum((2, 3)).max(), .20000001)
            self.assertEqual((nxt * (1-self.s.unsqueeze(2))).abs().max(), 0)
            v = nxt

    def test_no_eigenvalue_inference(self):
        model = JournalDeepFP()
        h, v = self.h.cfloat(), self.v.cfloat()
        with patch("torch.linalg.eigvalsh", side_effect=AssertionError):
            y = model(h, self.s.float(), .2, self.a.float(), v)
        self.assertLessEqual(y.abs().square().sum((2, 3)).max(), .200001)
        self.assertEqual((y * (1-self.s.unsqueeze(2))).abs().max(), 0)
        y.abs().sum().backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))

    def test_initializers_match(self):
        self.assertTrue(torch.equal(init_v_rzf_B_fast(self.h, .2, self.s),
                                    ska_start(self.h, .2, self.s)))

    def test_decision_is_validation_only(self):
        self.assertEqual(select(dict(original=10., aligned=11.49, journal=9.)), "original")
        self.assertEqual(select(dict(original=10., aligned=11.50, journal=9.)), "aligned")
        self.assertEqual(select(dict(original=10., aligned=11.51, journal=15.)), "journal")
        with self.assertRaises(ValueError):
            select(dict(original=10., aligned=12.))
