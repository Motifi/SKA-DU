"""Sparse graph semantics, shared initialization, and the timing plan."""
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.step1 import GRID, PREVIOUS, RULES, config, load_checked, selection
from cf_mimo.evaluation.supplement import count_params
from cf_mimo.models import SKA_DGU
from cf_mimo.models.supplement import COMPACT, branch_score, build_variant
from scripts.evaluate.select_step1 import calibrate
from scripts.measure.measure_step1 import schedule
from scripts.measure.tables_step1 import contrast


class SparseTests(unittest.TestCase):
    def setUp(self):
        self.net = SimpleNamespace(M=13, N=4, K=5, AP_limit=3, UE_limit=4, P_max=.2)
        rng = torch.Generator().manual_seed(123)
        self.h = torch.randn(7, 13, 4, 5, dtype=torch.complex64, generator=rng)
        self.s = torch.rand((7, 13, 5), generator=rng) < .2
        self.s[:, 0] = True
        self.v = torch.randn(self.h.shape, dtype=torch.complex64, generator=rng) * self.s.unsqueeze(2)

    def test_compact_any_depth_and_budget(self):
        for depth, budget in ((1, 0), (3, 5), (7, 11), (8, 13)):
            model = SKA_DGU(self.net, depth, budget)
            self.assertEqual(count_params(COMPACT, model), (105867 * depth,) * 2)
            self.assertEqual(list(dict(model.named_children())), ["v_sub_nets"])
            self.assertEqual(model.s_cfg["graph_refresh_every"], depth)
            with torch.no_grad():
                model(self.h, self.s.float(), return_aux=False)
            self.assertTrue(model.last_edge_mask[self.s].all())
            if budget == 0:
                self.assertTrue(torch.equal(model.last_edge_mask, self.s))
            if budget == 13:
                self.assertTrue(model.last_edge_mask.all())
            with self.assertRaises(ValueError):
                model.set_graph_budget(14)

    def test_top_union_and_paired_initialization(self):
        model = SKA_DGU(self.net, 2, 3)
        for c in (1, 2, 4, 7, 11):
            model.set_graph_budget(c)
            expect = self.s.clone()
            for rule in RULES[:2]:
                score = branch_score(rule, self.h, self.v, self.s, 0, 42)
                expect.scatter_(1, score.topk(c, dim=1).indices, True)
            actual = model._select_edge_mask(self.h, self.v, self.s, None, .01, 1, 3, 3)
            self.assertTrue(torch.equal(actual, expect))
        torch.manual_seed(42)
        old = build_variant(config(4, 4), self.net, "cpu")
        torch.manual_seed(42)
        new = SKA_DGU(self.net, 4, 0)
        for k, v in old.state_dict().items():
            self.assertTrue(torch.equal(v, new.state_dict()[k]))

    def test_matched_budgets_and_sample_stable_randomness(self):
        target = int(self.s.sum()) + 113
        for rule in RULES:
            values = branch_score(rule, self.h, self.v, self.s, 0, 42)
            plan = calibrate(values, self.s, target, 42)
            ctrl = SKA_DGU(self.net, 2, 4, graph_rule=rule, control=plan).eval()
            before = torch.get_rng_state()
            actual = ctrl._control_mask(self.h, self.v, self.s)
            self.assertEqual(int(actual.sum()), target)
            self.assertTrue(actual[self.s].all())
            ctrl.eval()
            pieces = [ctrl._control_mask(h, v, s) for h, v, s in
                      zip(self.h.split(2), self.v.split(2), self.s.split(2))]
            self.assertTrue(torch.equal(actual, torch.cat(pieces)))
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            if rule == "random":
                self.assertTrue((values[self.s] == -1).all())
                self.assertTrue(((actual & ~self.s).sum(1) >= plan["base"]).all())

    def test_candidate_strict_density_inclusive_quality_and_timing(self):
        grid = pd.DataFrame(dict(C=GRID, mean_wsr=[97., 98, 99, 99, 101, 99, 100],
                                 density_pct=[10, 20, 30, 40, 50, 62, 100]))
        self.assertEqual(selection(grid)["candidate"], 8)
        grid.loc[2, "mean_wsr"] = 98.99
        self.assertEqual(selection(grid)["candidate"], 12)
        self.assertNotIn(16, selection(grid)["eligible"])
        grid.loc[3, "mean_wsr"] = 98.99
        with self.assertRaises(ValueError):
            selection(grid)
        for c in (8, 12, 16):
            order = schedule(c)
            self.assertEqual(len(set(order)), 33)
            self.assertEqual(order.count(("L10_C24", 24)), 1)
        effect = contrast(np.full(1000, 99.), np.full(1000, 100.))
        self.assertEqual(effect["retention_pct"], 99.)

    @unittest.skipUnless((PREVIOUS / "best.pt").exists(), "Step 0 checkpoint not present")
    def test_step0_strict_load(self):
        net = SimpleNamespace(M=50, N=4, K=30, AP_limit=8, UE_limit=4, P_max=.2)
        model, meta = load_checked(net, 10, 24, "dual", "cpu")
        self.assertEqual((model.graph_budget, model.n_layers, meta["source"]), (24, 10, "step0"))
        with self.assertRaises(ValueError):
            config(10, 24)
