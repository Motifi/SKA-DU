from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch

from cf_mimo.baselines.mrt import mrt_beamforming_fixedS
from cf_mimo.evaluation.supplement import (
    check_and_score, count_params, head, methods, samples,
)
from cf_mimo.models.deepfp_cf.DeepFP_CF import DeepFP_CF
from cf_mimo.models.ska_du import SKA_DU
from cf_mimo.paths import PROJECT_ROOT

with patch.object(sys, "path", [str(PROJECT_ROOT / "scripts" / "measure"),
                                str(PROJECT_ROOT / "scripts" / "train"), *sys.path]):
    from build_supplement_tables import check_grid
    from audit_supplement import reference_wsr
    from train_supplement import options


class SupplementProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cf, cls.h, cls.s, cls.a = samples(30, maps=1)
        cls.hn = cls.h * (1. / np.sqrt(cls.cf.noise_power))

    def test_fast_rzf_exact_and_mrt_equal_power(self):
        model = SKA_DU(self.cf)
        rzf = head("rzf", None, self.hn, self.s, self.a, .2)
        expected = model._make_init(self.hn, self.s, "rzf_fast")
        torch.testing.assert_close(rzf, expected, atol=1e-7, rtol=1e-6)
        mrt = head("mrt", None, self.hn, self.s, self.a, .2)
        ref = mrt_beamforming_fixedS(self.h[0], self.s[0], .2)
        torch.testing.assert_close(mrt[0].to(torch.complex128), ref, atol=1e-7, rtol=1e-6)
        for v in (mrt, rzf):
            scores, _, leak = check_and_score(self.cf, self.h, self.s, self.a, v)
            self.assertTrue(torch.isfinite(scores).all())
            self.assertEqual(float(leak.max()), 0.)

    def test_score_rejects_leakage_and_power_excess(self):
        for v in ((1-self.s[:, :, None]).expand_as(self.h)*1e-4,
                  self.s[:, :, None].expand_as(self.h)):
            with self.assertRaises(ValueError):
                check_and_score(self.cf, self.h, self.s, self.a, v.to(self.h.dtype))

    def test_depth_graph_and_deep_supervision(self):
        self.assertEqual(methods(30).count("ska"), 1)
        self.assertNotIn("C24", methods(30))
        for n in (1, 2, 6):
            args = options(f"L{n}", 30, Path("."))
            self.assertEqual(args.n_layers, args.graph_refresh_every)
        args = options("no_ds", 30, Path("."))
        self.assertEqual(args.deep_supervision_weight, 0.)
        self.assertEqual((args.steps, args.batch_size, args.seed), (6000, 64, 42))
        self.assertTrue(args.phys_uw and args.phys_grad_feat and args.untie_layers)
        self.assertEqual(count_params("deepfp_large", DeepFP_CF(N=4, n_layers=8,
                         hidden_size=130)), (565776, 565776))

    def test_realization_index_and_sample_std(self):
        ids = np.arange(1000)
        data = pd.DataFrame(dict(sample_id=ids, map_idx=ids//10, fade_idx=ids%10, wsr=ids%10))
        self.assertAlmostEqual(check_grid(data).wsr.std(), np.std(ids%10, ddof=1))
        for bad in (pd.concat([data.iloc[1:], data.iloc[-1:]]), data.iloc[:100],
                    data.assign(fade_idx=0), data.assign(wsr=np.nan)):
            with self.assertRaises(ValueError):
                check_grid(bad)

    def test_independent_joint_transmission_score(self):
        v = head("mrt", None, self.hn, self.s, self.a, .2).to(torch.complex128)
        w, _, _ = check_and_score(self.cf, self.h, self.s, self.a, v)
        independent = reference_wsr(self.h.numpy(), v.numpy(), self.a.numpy(), self.cf.noise_power)
        np.testing.assert_allclose(w.numpy(), independent, atol=1e-10, rtol=0)

    def test_learned_only_channel_sweep_has_no_percentage_denominator(self):
        with patch.object(torch, "set_num_interop_threads"), patch.object(torch, "set_num_threads"):
            from scripts.evaluate import run_channel_generalization_test_new as sweep
        with TemporaryDirectory() as directory:
            argv = ["sweep", "--K", "30", "--test_size", "1", "--out_dir", directory,
                    "--algorithms", "topk_sparse_unfolding", "topk_deepfp_cf"]
            mocks = dict(setup_thread_limits=Mock(), set_seed=Mock(), find_ckpt=Mock(return_value=None),
                         build_sparse=Mock(), build_deepfp_cf=Mock(), load_weights=Mock(return_value=True),
                         gen_channel=Mock(return_value=self.h[0]), eval_sparse=Mock(return_value=10.),
                         eval_deepfp_cf=Mock(return_value=9.), run_wmmse_fixed_s=Mock(side_effect=AssertionError))
            with patch.object(sys, "argv", argv), patch.multiple(sweep, **mocks), redirect_stdout(StringIO()):
                sweep.main()
            self.assertEqual(len(list(Path(directory).glob("*.csv"))), 3)
            for name, n in (("rayleigh", 19), ("rician", 19), ("los", 9)):
                table = pd.read_csv(Path(directory) / f"general_{name}_new_raw.csv")
                self.assertNotIn("G_R_WMMSE", table)
                self.assertEqual(len(table), n)
                self.assertTrue(table.ADAPTIVE_UNFOLDING.eq(10).all())
                self.assertTrue(table.DEEPFP_CF.eq(9).all())
