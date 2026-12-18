"""Step 2 selection, clean ablations and measurement invariants."""
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.step2 import (
    ARMS, BASES, DEPTH, ABLATE, LOCK, LOAD, REUSE, args_for, choose, effective_params,
    name, read_json, S1, OUT, PROJECT_ROOT, relative,
)
from cf_mimo.models import SKA_DGU
from scripts.evaluate.eval_step2 import grouping
from scripts.measure.cost_step2 import Arithmetic, row
from scripts.measure.measure_step2 import ORDER, eligible


class Step2(unittest.TestCase):
    def test_selection(self):
        a = pd.DataFrame(dict(depth=[4]*4,C=[8,12,16,50],mean_wsr=[98.,99.,100.,100.]))
        c = a.assign(depth=10,mean_wsr=[99.,98.,99.,100.])
        self.assertEqual(choose(a,c)[0],8)
        c.loc[0,"mean_wsr"] = 98.9
        self.assertEqual(choose(a,c)[0],16)
        c.loc[1,"mean_wsr"] = 99.
        self.assertEqual(choose(a,c)[0],12)
        with self.assertRaises(ValueError):
            choose(a,c[c.C!=12])

    def test_timing_coverage(self):
        self.assertEqual(len(ORDER),len(set(ORDER)))
        for key in [*BASES,*map(name,DEPTH+ABLATE+LOAD)]:
            self.assertIn(key,ORDER)
            self.assertTrue(eligible(key,"cpu"))
            self.assertEqual(eligible(key,"cuda"),not key.startswith("WMMSE"))

    def test_same_seed_and_disjoint_switches(self):
        network = SimpleNamespace(M=13,K=5,N=4,AP_limit=3,UE_limit=4,P_max=.2)
        torch.manual_seed(3)
        h = torch.randn(2,13,4,5,dtype=torch.complex64)
        s = (torch.rand(2,13,5)<.3).float()
        s[:,0] = 1.
        states = []
        for arm in ("full",*ARMS):
            torch.manual_seed(42)
            model = SKA_DGU(network, n_layers=2, graph_budget=8, component=arm)
            states.append(model.v_sub_nets.state_dict())
            has_uw = arm == "with_uw"
            self.assertEqual(set(dict(model.named_children())),
                             {"v_sub_nets","u_nets","w_nets"} if has_uw else {"v_sub_nets"})
            self.assertEqual(model.deep_supervision_weight,0. if arm=="no_ds" else .3)
            self.assertEqual(model.supplement_ablation, "none" if has_uw else "no_uw")
            for sub in model.v_sub_nets:
                if arm in ("no_gradient","no_curvature","no_damping"):
                    self.assertEqual(sub.supplement_ablation,arm)
            v = model(h,s,return_aux=False)
            self.assertTrue(torch.isfinite(v).all())
            v.real.sum().backward()
            for sub in model.v_sub_nets:
                if arm == "no_curvature":
                    self.assertEqual(sub.edge_dec[-1].bias.grad[-1].item(),0.)
                if arm == "no_gradient":
                    self.assertTrue((sub.edge_dec[-1].bias.grad[:-1]==0).all())
                if arm == "no_damping":
                    self.assertEqual(sub.ap_param_head.bias.grad[-1].item(),0.)
        for state in states[1:]:
            for k,w in states[0].items():
                self.assertTrue(torch.equal(w,state[k]))

    def test_energy_quintiles(self):
        energy = np.arange(20).reshape(2,10)
        np.testing.assert_array_equal(grouping(energy),np.tile([5,5,4,4,3,3,2,2,1,1],(2,1)))

    @torch.inference_mode()
    def test_contraction_cost(self):
        a,b = torch.ones((2,3)),torch.ones((3,4))
        x,y = a.cfloat(), b.cfloat()
        with Arithmetic() as trace:
            torch.einsum("ij,jk->ik",x,y)
            torch.mm(a,b)
        totals = row("test",30,0,trace.counts)
        self.assertEqual(totals["macs"],120)
        self.assertEqual(totals["flops"],240)

    @unittest.skipUnless(LOCK.is_file(), "Step 2 lock not present")
    def test_artifact_paths_and_effective_counts(self):
        cfg = read_json(LOCK)
        network = SimpleNamespace(M=50,K=30,N=4,AP_limit=8,UE_limit=4,P_max=.2)
        for job in DEPTH+LOAD+ABLATE:
            root = S1 if job in REUSE else OUT
            self.assertTrue((PROJECT_ROOT/cfg["checkpoints"][name(job)]).is_relative_to(root))
            args = args_for(job)
            self.assertEqual(args.graph_budget,cfg["C_STAR"])
            self.assertEqual((args.seed,args.steps,args.batch_size),(42,6000,64))
        for arm,n in zip(ARMS,[422952,422952,419340,423468,568632]):
            model = SKA_DGU(network,4,cfg["C_STAR"],component=arm)
            self.assertEqual(effective_params(model,(4,30,arm)),n)
