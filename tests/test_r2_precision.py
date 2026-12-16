"""Small CPU regressions for the precision diagnostic, independent of timing data."""
import unittest
from unittest.mock import patch

import torch

from cf_mimo.solvers import grwmmse_solver_fixedS
from scripts.measure import measure_parallel_latency_K30 as parallel


class VectorizedPrecisionTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(42)
        self.h = torch.randn(2, 4, 2, 3, generator=generator, dtype=torch.complex64)
        self.s = torch.tensor([[[1, 0, 1], [1, 1, 0], [0, 1, 1], [0, 0, 0]],
                               [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 1, 1]]])
        self.a = torch.tensor([[.8, 1.2, 1.], [1., .7, 1.3]])

    def test_default_is_double_and_agrees_with_reference(self):
        args = (self.h[0], self.s[0], .2, .1, 5, self.a[0])
        solve = parallel.grwmmse_parallel_vectorized
        default, _, _ = solve(*args)
        explicit, _, _ = solve(*args, compute_dtype=torch.complex128)
        reference = grwmmse_solver_fixedS(*args, mode="parallel")
        self.assertEqual(default.dtype, torch.complex128)
        self.assertTrue(torch.equal(default, explicit))
        torch.testing.assert_close(default, reference, rtol=1e-10, atol=1e-12)

    def test_single_precision_internal_operations_and_feasibility(self):
        with patch.object(torch.linalg, "solve", wraps=torch.linalg.solve) as rzf, \
             patch.object(torch.linalg, "eigh", wraps=torch.linalg.eigh) as evd, \
             patch.object(parallel, "_waterfill_lambda_batch",
                          wraps=parallel._waterfill_lambda_batch) as waterfill:
            v, snaps, steps = parallel.grwmmse_parallel_vectorized(
                self.h.cdouble(), self.s, .2, .1, 5, self.a.double(),
                snapshot_steps=(1, 3, 5), compute_dtype=torch.complex64)
        self.assertEqual(steps, 5)
        self.assertTrue(rzf.called)
        self.assertEqual(evd.call_count, steps)
        self.assertEqual(waterfill.call_count, steps)
        for operation in (rzf, evd):
            for call in operation.call_args_list:
                self.assertEqual(call.args[0].dtype, torch.complex64)
        for call in waterfill.call_args_list:
            self.assertEqual(call.args[0].dtype, torch.float32)
            self.assertEqual(call.args[1].dtype, torch.float32)
        self.assertEqual(set(snaps), {1, 3, 5})
        self.assertTrue(torch.equal(snaps[5], v))
        for t, beam in snaps.items():
            self.assertEqual(beam.dtype, torch.complex64)
            self.assertTrue(torch.isfinite(beam).all())
            self.assertLessEqual(beam.abs().square().sum((2, 3)).max().item(), .2 + 1e-6)
            self.assertEqual((beam * (1 - self.s[:, :, None])).abs().max().item(), 0.)
            for i in range(len(self.h)):
                single, _, _ = parallel.grwmmse_parallel_vectorized(
                    self.h[i], self.s[i], .2, .1, t, self.a[i], compute_dtype=torch.complex64)
                torch.testing.assert_close(beam[i], single, rtol=1e-5, atol=1e-6)

    def test_batched_snapshots_freeze_early_stopped_samples(self):
        self.s[0].zero_()
        for dtype in (torch.complex64, torch.complex128):
            v, snaps, steps = parallel.grwmmse_parallel_vectorized(
                self.h, self.s, .2, .1, 4, self.a, snapshot_steps=(1, 4), compute_dtype=dtype)
            self.assertEqual(steps, 4)
            self.assertEqual(v[0].count_nonzero().item(), 0)
            self.assertTrue(torch.equal(snaps[1][0], snaps[4][0]))
            self.assertFalse(torch.equal(snaps[1][1], snaps[4][1]))
            self.assertTrue(torch.equal(v, snaps[4]))

    def test_real_dtype_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "compute_dtype"):
            parallel.grwmmse_parallel_vectorized(
                self.h, self.s, .2, .1, 1, self.a, compute_dtype=torch.float32)
