"""SKA-DU public API and legacy-checkpoint regression tests."""
import importlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from cf_mimo.models import SparseUnfoldingBeamformer, SKA_DU, ServingOnlyUnfolding, DenseGraphUnfolding
from cf_mimo.models.ska_du import SKA_DU as SKA_DU_package
from cf_mimo.models.ska_du.model import SKA_DU as SKA_DU_module
from cf_mimo.models.ska_du_entry import build_model, sparse_unfolding_namespace


class TestSKADU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.net = SimpleNamespace(M=5, N=2, K=3, P_max=0.2, AP_limit=1, UE_limit=3)

    def test_exports_and_legacy_defaults(self):
        self.assertIs(SKA_DU, SKA_DU_package)
        self.assertIs(SKA_DU, SKA_DU_module)
        old = SparseUnfoldingBeamformer(self.net)
        self.assertEqual(old.init_mode, "mrt")
        self.assertEqual(old.prune_mode, "heuristic")
        self.assertFalse(old.untie_layers)
        self.assertFalse(old.phys_uw)
        self.assertEqual(old.v_head_mode, "mlp")
        self.assertEqual(old.s_cfg.get("graph_refresh_every", 1), 1)

    def test_architectures_and_removed_import_paths(self):
        import cf_mimo.models as models
        for old_class in ("AS_DUGNN", "DUSGNN", "DenseDUGNN"):
            self.assertFalse(hasattr(models, old_class), old_class)
        for path in ("cf_mimo.models.as_dugnn_entry", "cf_mimo.models.dusgnn",
                     "cf_mimo.models.dusgnn.AS_DUGNN"):
            with self.subTest(path=path), self.assertRaises(ModuleNotFoundError):
                importlib.import_module(path)
        serving = ServingOnlyUnfolding(self.net).eval()
        dense = DenseGraphUnfolding(self.net).eval()
        # A generic model configured with serving edges is not the old serving model.
        sparse = SparseUnfoldingBeamformer(self.net, s_cfg={"graph_edge_mode": "serving"}).eval()
        self.assertNotIsInstance(serving, SparseUnfoldingBeamformer)
        self.assertNotIsInstance(dense, SparseUnfoldingBeamformer)
        self.assertIsNot(type(serving.u_net), type(dense.u_net))
        self.assertIsNot(type(serving.u_net), type(sparse.u_net))
        H = torch.randn(1, 5, 2, 3, dtype=torch.complex64)
        S = torch.zeros(1, 5, 3); S[0, 0, :] = 1
        mask = serving._dynamic_edge_mask(H, H, S)
        self.assertTrue(torch.equal(mask, S.bool()))
        graph = dense._build_dense_graph(H, S)
        self.assertEqual(graph["edge_index"].shape[1], 5 * 3)
        for model in (serving, dense, sparse):
            with torch.no_grad():
                result = model(H, S, return_aux=False)
            self.assertEqual(result.shape, H.shape)
            self.assertTrue(torch.isfinite(result).all())

    def test_historical_graph_checkpoint_roundtrips_when_available(self):
        root = Path(__file__).resolve().parents[1]
        from cf_mimo.evaluation.checkpoints import build_serving_only, build_dense_graph
        cases = (("dusgnn/run_2", "train_serving_only", ServingOnlyUnfolding, build_serving_only),
                 ("dugnn_dense/run_1", "train_dense_graph", DenseGraphUnfolding, build_dense_graph))
        for run, script_name, expected, eval_builder in cases:
            with self.subTest(run=run):
                path = root / "runs" / run / "M50_K30/best.pt"
                if not path.is_file():
                    self.skipTest(f"optional historical checkpoint unavailable: {path}")
                ckpt = torch.load(path, map_location="cpu", weights_only=False)
                spec = importlib.util.spec_from_file_location(script_name, root / "scripts/train" / (script_name + ".py"))
                module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
                net = SimpleNamespace(M=50, N=4, K=30, P_max=.2, AP_limit=8, UE_limit=4)
                args = SimpleNamespace(**ckpt["args"])
                first = module.build_model(args, net, torch.device("cpu")).eval()
                second = eval_builder(net, ckpt["args"], torch.device("cpu")).eval()
                self.assertIs(type(first), expected)
                state = ckpt["model_state_dict"]
                # Save bare historical weights to a disposable location; never modify the source.
                with tempfile.TemporaryDirectory() as tmp:
                    bare = Path(tmp) / "state.pt"
                    torch.save(state, bare)
                    state = torch.load(bare, map_location="cpu", weights_only=True)
                self.assertEqual(list(state), list(ckpt["model_state_dict"]))
                for key, value in state.items():
                    self.assertTrue(torch.equal(value, ckpt["model_state_dict"][key]), key)
                for model in (first, second):
                    loaded = model.load_state_dict(state, strict=True)
                    self.assertEqual((loaded.missing_keys, loaded.unexpected_keys), ([], []))
                    self.assertEqual(set(model.state_dict()), set(state))
                    for key, value in state.items():
                        self.assertTrue(torch.equal(model.state_dict()[key], value), key)
                H = torch.randn(1, 50, 4, 30, dtype=torch.complex64)
                S = torch.zeros(1, 50, 30)
                for k in range(30): S[0, k, k] = 1
                with torch.no_grad():
                    self.assertTrue(torch.equal(first(H, S, return_aux=False), second(H, S, return_aux=False)))

    def test_rejects_non_paper_structure(self):
        variants = [
            {"init_mode": "mrt"}, {"graph_init": "mrt"},
            {"prune_mode": "learned"}, {"graph_edge_mode": "serving"},
            {"graph_single_score": "channel"}, {"graph_C_h_mul": 1},
            {"graph_C_schedule": [1, 1, 1, 1]}, {"graph_refresh_every": 1},
            {"phys_uw": False}, {"phys_grad_feat": False},
            {"untie_layers": False}, {"use_user_weights": False},
            {"v_head_mode": "mlp"}, {"deep_supervision": False},
        ]
        for variant in variants:
            with self.subTest(variant=variant), self.assertRaises(ValueError):
                SKA_DU(self.net, s_cfg=variant)
        with self.assertRaises(ValueError):
            SKA_DU(self.net, n_layers=3)

    def test_same_weights_forward_and_fixed_graph(self):
        torch.manual_seed(7)
        paper = SKA_DU(self.net).eval()
        legacy = SparseUnfoldingBeamformer(self.net, s_cfg=dict(paper.s_cfg)).eval()
        legacy.load_state_dict(paper.state_dict(), strict=True)
        H = torch.randn(1, 5, 2, 3, dtype=torch.complex64)
        S = torch.tensor([[[1, 0, 0], [0, 1, 0], [0, 0, 1],
                           [1, 1, 0], [0, 0, 1]]], dtype=torch.float32)
        weights = torch.tensor([[0.8, 1.0, 1.2]])
        with torch.no_grad(), patch.object(paper, "_select_edge_mask", wraps=paper._select_edge_mask) as select:
            v = paper(H, S, user_weights=weights, return_aux=False)
            self.assertEqual(select.call_count, 1)
            old_v = legacy(H, S, user_weights=weights, return_aux=False)
        self.assertTrue(torch.equal(v, old_v))
        self.assertTrue(torch.isfinite(v).all())
        self.assertEqual(len(paper.last_layer_vs), 4)
        self.assertTrue(torch.all(v.abs().sum(dim=2)[S == 0] == 0))
        self.assertTrue(torch.all((v.abs() ** 2).sum(dim=(2, 3)) <= 0.20001))

    def test_real_v2_checkpoint_if_available(self):
        path = Path(__file__).resolve().parents[1] / "runs/as_dugnn_v2/run_1/M50_K30/best.pt"
        if not path.is_file():
            self.skipTest("optional gitignored paper checkpoint is unavailable")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        net = SimpleNamespace(M=50, N=4, K=30, P_max=0.2, AP_limit=8, UE_limit=4)
        old = build_model(sparse_unfolding_namespace(**ckpt["args"]), net, torch.device("cpu")).eval()
        from cf_mimo.evaluation.checkpoints import build_sparse_unfolding
        evaluation = build_sparse_unfolding(net, ckpt["args"], torch.device("cpu")).eval()
        paper = SKA_DU(net, n_layers=ckpt["args"]["n_layers"], s_cfg=old.s_cfg).eval()
        state = ckpt["model_state_dict"]
        with tempfile.TemporaryDirectory() as tmp:
            bare = Path(tmp) / "state.pt"
            torch.save(state, bare)
            state = torch.load(bare, map_location="cpu", weights_only=True)
        self.assertEqual(list(state), list(ckpt["model_state_dict"]))
        for key, value in state.items():
            self.assertTrue(torch.equal(value, ckpt["model_state_dict"][key]), key)
        for model in (old, evaluation, paper):
            loaded = model.load_state_dict(state, strict=True)
            self.assertEqual((loaded.missing_keys, loaded.unexpected_keys), ([], []))
            self.assertEqual(set(model.state_dict()), set(state))
            for key, value in state.items():
                self.assertTrue(torch.equal(model.state_dict()[key], value), key)
        self.assertEqual(sum(p.numel() for p in paper.parameters()), 1131688)
        torch.manual_seed(8)
        H = torch.randn(1, 50, 4, 30, dtype=torch.complex64)
        S = torch.zeros(1, 50, 30)
        for k in range(30):
            S[0, k, k] = 1
            S[0, (k + 1) % 50, k] = 1
        weights = torch.linspace(0.5, 1.5, 30).unsqueeze(0)
        with torch.no_grad():
            expected = old(H, S, user_weights=weights, return_aux=False)
            self.assertTrue(torch.equal(expected, evaluation(H, S, user_weights=weights, return_aux=False)))
            self.assertTrue(torch.equal(expected, paper(H, S, user_weights=weights, return_aux=False)))


if __name__ == "__main__":
    unittest.main()
