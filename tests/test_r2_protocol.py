import unittest

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.final_r2 import GRAPH, GRID, TIMED, frontier, choose_depth
from cf_mimo.evaluation.supplement import load_method, samples, head
from cf_mimo.models.ska_du.model import init_v_rzf_B_fast
from cf_mimo.paths import RUNS_ROOT


class DecisionTests(unittest.TestCase):
    def test_threshold_is_inclusive_and_both_must_be_nondominated(self):
        df = pd.DataFrame(dict(method=["L8", "L10", "other"], mean_wsr=[200., 201.5, 199.],
                               cpu_mean_ms=[35., 44., 20.]))
        df["nondominated"] = frontier(df)
        self.assertEqual(choose_depth(df)["L_best"], 10)
        df.loc[1, "mean_wsr"] = 201.499
        self.assertEqual(choose_depth(df)["L_best"], 8)
        df.loc[1, "mean_wsr"] = 204.
        df.loc[2, "mean_wsr"] = 201.
        df["nondominated"] = frontier(df)
        self.assertEqual(choose_depth(df)["L_best"], 8)
        df.loc[0, "cpu_mean_ms"] = np.nan
        with self.assertRaises(ValueError):
            frontier(df)

    def test_one_main_shared_row_and_grid(self):
        self.assertEqual(list(GRAPH.values()), [0, 4, 8, 12, 16, 24, 50])
        self.assertEqual(GRID, (1, 2, 3, 5, 10, 20, 50, 100))
        self.assertEqual(len(TIMED), len(set(TIMED)))
        self.assertEqual(TIMED.count("ska"), 1)
        self.assertNotIn("C24", TIMED)

    @unittest.skipUnless((RUNS_ROOT / "as_dugnn_v2/run_1/M50_K30/best.pt").exists(),
                         "paper checkpoint unavailable")
    @torch.no_grad()
    def test_fractional_budgets_equal_explicit_top_c_union(self):
        cf, h, s, a = samples(30, maps=1)
        h, s, a = h[:2] * (1 / np.sqrt(cf.noise_power)), s[:2], a[:2]
        v0 = init_v_rzf_B_fast(h, cf.P_max, s)
        for key, c in GRAPH.items():
            model, _ = load_method(key, cf, None, "cpu")
            head(key, model, h, s, a, cf.P_max)
            expected = s.bool().clone()
            if c:
                p = (h.real**2 + h.imag**2).sum(2)
                z = torch.einsum("bmnk,bmni->bmki", h.conj(), v0).abs().square()
                e = z.sum(-1) - z.diagonal(dim1=-2, dim2=-1)
                for scores in (p, e):
                    expected.scatter_(1, scores.transpose(1, 2).topk(c, dim=2).indices.transpose(1, 2), True)
            self.assertTrue(torch.equal(model.last_edge_mask.bool(), expected), (key, c))
