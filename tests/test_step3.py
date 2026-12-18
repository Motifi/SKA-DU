"""Distributional, feasibility, and reference-solver checks for Step 3."""
import unittest
import torch

from cf_mimo.physics.estimation import estimate, moments, topk_gain, slow_weights
from cf_mimo.solvers.association import select_topk_association
from cf_mimo.solvers.centralized import partial_directions, global_directions, centralized


class CentralizedTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(42)
        self.h = torch.randn(2, 6, 2, 5, generator=g, dtype=torch.cdouble)
        self.s = topk_gain(self.h.abs().square().sum(2), 3, 2)
        self.s[:, :, 4] = 0

    def test_partial_matches_unpadded_subarrays(self):
        h, s, p = self.h, self.s, .24
        ref = torch.zeros_like(h)
        for b in range(2):
            for k in range(5):
                served = s[b, :, k].bool()
                if not served.any():
                    continue
                shared = s[b, served].bool().any(0)
                x = h[b, served].reshape(-1, 5)
                y = x[:, shared]
                mat = y @ y.mH + torch.eye(len(x), dtype=x.dtype)/p
                ref[b, served, :, k] = torch.linalg.solve(mat, x[:, k]).reshape(-1, 2)
        torch.testing.assert_close(partial_directions(h, s, p, 3), ref)

    def test_global_matches_primal(self):
        h = self.h.flatten(1, 2)
        ref = torch.linalg.solve(h @ h.mH + torch.eye(12, dtype=h.dtype)/.24, h)
        torch.testing.assert_close(global_directions(self.h, self.s, .24),
                                   ref.reshape_as(self.h)*self.s.unsqueeze(2))

    def test_projection_and_unserved_users(self):
        for key in ("pmmse", "rzf"):
            for policy in ("weighted", "equal"):
                a = torch.tensor([[.1, 1., 1., 4., .1]], dtype=torch.double).expand(2, -1)
                v = centralized(self.h, self.s, a, .2, key, policy, 3)
                self.assertTrue(torch.isfinite(v).all())
                self.assertLessEqual(v.abs().square().sum((2, 3)).max(), .2+1e-12)
                self.assertEqual((v*(1-self.s.unsqueeze(2))).abs().max(), 0)
                self.assertGreater(v.norm(), 0)

    def test_association_and_slow_weights(self):
        gain = self.h.abs().square().sum(2)
        torch.testing.assert_close(topk_gain(gain, 3, 2), select_topk_association(self.h, 3, 2))
        a = slow_weights(gain, 2, .1)
        torch.testing.assert_close(a.mean(1), torch.ones(2, dtype=a.dtype))


class OrthogonalEstimatorTest(unittest.TestCase):
    def test_empirical_relative_nmse_and_orthogonality(self):
        # Independent Monte Carlo at bounded known link variances. The frozen
        # test panel with shadowing is checked separately, without rescaling e.
        g = torch.Generator().manual_seed(3100042)
        beta = .25 + 1.75*torch.rand(1000, 50, 30, dtype=torch.double, generator=g)
        shape = (1000, 50, 4, 30)
        h = beta.sqrt().unsqueeze(2)*torch.randn(shape, dtype=torch.cdouble, generator=g)
        z = torch.randn(shape, dtype=torch.cdouble, generator=g)
        for db in (-25, -20, -15, -10, -5):
            with self.subTest(db=db):
                eta = 10**(db/10)
                hat = estimate(h, beta, eta, z)
                diag = moments(h, hat)
                self.assertLess(abs(diag["mean_ratio"]/eta - 1), .02)
                self.assertLess(abs(diag["aggregate"]/eta - 1), .02)
                self.assertLess(diag["correlation"], .005)

    def test_mixed_estimation_and_endpoints(self):
        h = torch.ones((3, 2, 4, 1), dtype=torch.cdouble)
        beta = torch.ones((3, 2, 1), dtype=torch.double)
        eta = torch.tensor([0., .5, 1.], dtype=torch.double).reshape(3, 1, 1, 1)
        hat = estimate(h, beta, eta, h*1j)
        torch.testing.assert_close(hat[0], h[0])
        torch.testing.assert_close(hat[1], h[1]*(.5+.5j))
        torch.testing.assert_close(hat[2], h[2]*0)
