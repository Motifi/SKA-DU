"""CPU fixtures for the Fig. 9 replay. No checkpoints or CUDA required."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch

from scripts.evaluate import r3_robustness as r


class RobustnessTests(unittest.TestCase):
    def test_rng_replays_whole_interference_vectors_without_global_draws(self):
        h = torch.ones(4, 5, 4, 3, dtype=torch.complex64)
        s = torch.zeros(4, 5, 3)
        s[:, 0] = 1
        rng = torch.Generator().manual_seed(10141)
        before = torch.random.get_rng_state()
        draws = list(r.corruptions(h, s))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(len(draws), 21)
        self.assertEqual(draws[0][:2], ("random", 0))
        for panel, x, current in draws[1:11]:
            self.assertEqual(panel, "random")
            keep = torch.rand((4, 5, 1, 3), generator=rng) >= x / 100
            keep[:, 0] = True
            self.assertTrue(torch.equal(current, h * keep))
        self.assertEqual(draws[10][2][:, 1:].count_nonzero(), 0)

    def test_targeted_is_per_sample_and_can_break_up_serving_links(self):
        h = torch.arange(1, 21).reshape(2, 1, 2, 5).cfloat()
        s = torch.ones(2, 1, 5)
        panel, x, half = list(r.corruptions(h, s))[15]
        self.assertEqual((panel, x), ("targeted", 50))
        self.assertEqual(half[:, :, 0].count_nonzero(), 0)
        self.assertTrue(torch.equal(half[:, :, 1], h[:, :, 1]))
        self.assertEqual(r.mismatches(r.packed(half == 0), r.packed(h == 0)), 10)

    def test_estimated_input_true_channel_scoring_and_global_index(self):
        cf = SimpleNamespace(P_max=.2)
        h = torch.full((35, 1, 1, 2), 1+0j, dtype=torch.complex64)
        h[:, :, :, 1] = 2
        estimate = h.clone()
        estimate[:, :, :, 0] = 0
        s = torch.zeros(35, 1, 2)
        s[:, :, 0] = 1
        v = torch.zeros_like(h)
        v[:, :, :, 0] = .4
        api = SimpleNamespace(predict=Mock(side_effect=lambda *args: v[:len(args[2])]))
        metrics = r.point_metrics(api, cf, h, estimate, s, {"gat": None}, "gat")
        self.assertEqual([call.args[-1] for call in api.predict.call_args_list], [0, 32])
        for call in api.predict.call_args_list:
            self.assertTrue((call.args[4][:, 0] > 1.99).all())
        np.testing.assert_allclose(metrics[:, 0], np.log2(1.16) * 4/3, rtol=1e-5)
        for value in (.6, complex(float("nan"), 0)):
            bad = v.clone()
            bad[0, 0, 0, 0] = value
            with self.assertRaises(ValueError):
                r.score(cf, h, s, bad)
        v[0, 0, 0, 1] = .01
        with self.assertRaises(ValueError):
            r.score(cf, h, s, v)

    def test_solver_calls_use_archived_budget_and_project(self):
        h = torch.ones(2, 1, 1, 2, dtype=torch.complex128)
        s = torch.tensor([[[1., 0.]], [[0., 1.]]])
        a = torch.ones(2, 2, dtype=torch.float64)
        for name, key, budget in (("wmmse_jt_batched", "WMMSE5", 5),
                                  ("grwmmse_parallel_batched", "GR100", 100)):
            with patch.object(r.archive, name, return_value=(h, budget)) as fn:
                v = r.solve(key, SimpleNamespace(P_max=.2), h, s, a)
                self.assertEqual(fn.call_args.args[3:], (1., budget))
                self.assertEqual(fn.call_args.kwargs["eigh_impl"], "real8")
                self.assertTrue(torch.equal(fn.call_args.kwargs["user_weights"], a))
                self.assertTrue(torch.equal(v.abs() > 0, s.unsqueeze(2).bool()))
                self.assertLessEqual(v.abs().square().sum((2, 3)).max().item(), .200001)

    def test_witness_fingerprint_includes_init_mode(self):
        model = torch.nn.Identity()
        model.init_mode = "mrt"
        old = r.fingerprint(model)
        model.init_mode = "rzf"
        self.assertNotEqual(old, r.fingerprint(model))

    def test_collation_reuses_zero_point_and_converts_population_std(self):
        with TemporaryDirectory() as tmp, patch.object(r, "COUNT", 2), \
                patch.object(r, "HISTORY", Path(tmp)), \
                patch.object(r, "historical_deepfp", return_value=np.array([1., 3.])):
            labels = {key: key for keys in r.PARTS.values() for key in keys}
            api = SimpleNamespace(OUT=Path(tmp), LABEL=labels)
            out = api.OUT / "fig9"
            z = np.array([[1., .1, 0.], [3., .2, 0.]])
            ref = dict(WMMSE_mean=2., WMMSE_std=1., G_R_WMMSE_mean=2., G_R_WMMSE_std=1., n=2)
            history = {panel: {f"{x/100:.1f}": ref for x in r.LEVELS[1:]} for panel in r.PANELS}
            history["drop0"] = ref
            (r.HISTORY / "imperfect_csi_wmmse_baselines.json").write_text(json.dumps(history))
            for part, keys in r.PARTS.items():
                folder = out / part
                folder.mkdir(parents=True)
                (folder / "protocol.json").write_text(json.dumps({"channels": "common"}))
                for panel in r.PANELS:
                    for x in r.LEVELS:
                        if panel == "targeted" and x == 0:
                            continue
                        np.savez(r.point_path(folder, panel, x), **{k: z for k in keys},
                                 drop=np.array([0], np.uint8), support=np.array([1], np.uint8),
                                 witness=z)
            with redirect_stdout(StringIO()):
                r.collate(api)
            stats = pd.read_csv(out / "summary.csv")
            self.assertEqual(len(stats), 110)
            self.assertEqual(len(pd.read_csv(out / "samples.csv")), 220)
            self.assertTrue(stats.n.eq(2).all())
            np.testing.assert_allclose(stats.std_wsr, np.sqrt(2))
            self.assertEqual(pd.read_csv(out / "solver_history.csv").sample_std_delta.abs().max(), 0.)
