"""Opt-in paper evaluation must not change legacy results or overwrite CSVs."""
import importlib.util
import tempfile
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import torch

from cf_mimo.evaluation import (ALGO_REGISTRY, EvalConfig, PAPER_ALGO_REGISTRY,
                                load_ska_du, reserve_paper_outputs,
                                validate_paper_selection)
from cf_mimo.evaluation.checkpoints import _PAPER_MODEL_ARGS, build_sparse_unfolding

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "evaluate" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PaperEvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.net = SimpleNamespace(M=5, N=2, K=3, P_max=0.2, AP_limit=1, UE_limit=3)
        cls.args = dict(_PAPER_MODEL_ARGS)
        cls.state = build_sparse_unfolding(cls.net, cls.args, torch.device("cpu")).state_dict()

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_selection_keeps_legacy_all_unchanged(self):
        self.assertNotIn("topk_ska_du", ALGO_REGISTRY)
        self.assertEqual(ALGO_REGISTRY["topk_sparse_unfolding"]["label"], "TopK Association + Sparse Unfolding")
        self.assertEqual(PAPER_ALGO_REGISTRY["topk_ska_du"]["label"], "TopK Association + SKA-DU")
        from cf_mimo.viz import normalize_algorithm_name
        self.assertEqual(normalize_algorithm_name(PAPER_ALGO_REGISTRY["topk_ska_du"]["label"]), "SKA_DU")
        for algorithms in (["topk_ska_du", "all"], ["topk_ska_du", "topk_sparse_unfolding"],
                           ["topk_ska_du", "topk_ska_du"]):
            with self.subTest(algorithms=algorithms), self.assertRaises(ValueError):
                validate_paper_selection(algorithms)
        for name in ("compare_wsr", "compare_sinr"):
            parser = script(name).build_parser()
            self.assertEqual(parser.parse_args(["--algorithms", "topk_ska_du"]).algorithms, ["topk_ska_du"])
            self.assertIn("topk_sparse_unfolding", parser.parse_args([]).algorithms)

    def test_new_and_historical_cli_select_same_generic_run(self):
        for name in ("compare_wsr", "compare_sinr"):
            module = script(name)
            for root_flag, run_flag, algorithm in (("--root_ska_du", "--run_ska_du", "topk_sparse_unfolding"),
                                                    ("--root_dugnn", "--run_dugnn", "topk_dugnn")):
                with self.subTest(script=name, root_flag=root_flag), tempfile.TemporaryDirectory() as tmp:
                    argv = [name, root_flag, tmp, run_flag, "7", "--algorithms", algorithm,
                            "--save_dir", tmp]
                    with patch.object(sys, "argv", argv), patch.object(module, "run_comparison") as run:
                        module.main()
                    cfg = run.call_args.args[0]
                    self.assertEqual(cfg.root_sparse_unfolding, tmp)
                    self.assertEqual(cfg.run_sparse_unfolding, 7)
                    self.assertEqual(cfg.algorithms, ["topk_sparse_unfolding"])
                    self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_all_runs_only_the_legacy_registry_for_both_scripts(self):
        for name in ("compare_wsr", "compare_sinr"):
            with self.subTest(script=name), tempfile.TemporaryDirectory() as tmp:
                module = script(name)
                cfg = EvalConfig(K_list=[3], num_maps=1, test_size=1, algorithms=["all"],
                                 save_dir=tmp, save_csv="summary.csv")
                selected = []
                def evaluate(cf, channels, models, eval_cfg, device, pool, metric):
                    selected.extend(eval_cfg.algorithms)
                    return {}, {}
                patches = (patch.object(module, "device_select", return_value=torch.device("cpu")),
                           patch.object(module, "_needs_solver_pool", return_value=False),
                           patch.object(module, "gen_model", return_value=object()),
                           patch.object(module, "make_base_cfg", return_value=object()),
                           patch.object(module, "load_all_models", return_value={}),
                           patch.object(module, "generate_test_set", return_value=(object(), object())),
                           patch.object(module, "eval_all_metrics", side_effect=evaluate))
                from contextlib import ExitStack
                with ExitStack() as stack:
                    for p in patches:
                        stack.enter_context(p)
                    module.run_comparison(cfg)
                self.assertEqual(selected, list(ALGO_REGISTRY))
                self.assertNotIn("topk_ska_du", selected)

    def test_factories_preserve_explicit_family(self):
        from cf_mimo.evaluation.checkpoints import build_dense_graph, build_serving_only
        from cf_mimo.models import SparseUnfoldingBeamformer, ServingOnlyUnfolding, DenseGraphUnfolding
        device = torch.device("cpu")
        generic = build_sparse_unfolding(self.net, {"graph_edge_mode": "serving"}, device)
        serving = build_serving_only(self.net, {}, device)
        dense = build_dense_graph(self.net, {}, device)
        self.assertIs(type(generic), SparseUnfoldingBeamformer)
        self.assertIs(type(serving), ServingOnlyUnfolding)
        self.assertIs(type(dense), DenseGraphUnfolding)
        self.assertIsNot(type(serving.u_net), type(generic.u_net))
        self.assertIsNot(type(serving.u_net), type(dense.u_net))

    def test_strict_loader_rejects_bad_or_missing_metadata_and_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            def check(args, sd=None, k=3):
                torch.save({"args": args, "model_state_dict": self.state if sd is None else sd, "K": k}, path)
                return load_ska_du(path.parent, self.net, torch.device("cpu"))
            self.assertEqual(type(check(dict(self.args))).__name__, "SKA_DU")
            for key, value in (("prune_mode", "learned"), ("graph_refresh_every", 1),
                               ("phys_uw", False), ("graph_s_thr", 0.02)):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    check({**self.args, key: value})
            missing = dict(self.args)
            del missing["graph_refresh_every"]
            with self.assertRaises(ValueError):
                check(missing)
            with self.assertRaises(ValueError):
                check(dict(self.args), k=4)
            broken = dict(self.state)
            broken.pop(next(iter(broken)))
            with self.assertRaises(RuntimeError):
                check(dict(self.args), sd=broken)

    def test_real_paper_checkpoint_when_available(self):
        run = ROOT / "runs" / "as_dugnn_v2" / "run_1" / "M50_K30"
        if not (run / "best.pt").is_file():
            self.skipTest("optional paper checkpoint unavailable")
        net = SimpleNamespace(M=50, N=4, K=30, P_max=.2, AP_limit=8, UE_limit=4)
        model = load_ska_du(run, net, torch.device("cpu"))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1131688)

    def test_reservation_preserves_each_existing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "summary.csv", Path(tmp) / "detail.csv"
            for old, new in ((a, b), (b, a)):
                old.write_bytes(b"historical,unchanged\n")
                with self.assertRaises(FileExistsError):
                    reserve_paper_outputs(a, b)
                self.assertEqual(old.read_bytes(), b"historical,unchanged\n")
                self.assertFalse(new.exists())
                old.unlink()
            with self.assertRaises(ValueError):
                reserve_paper_outputs(a, a)
            if __import__("os").name == "nt":
                with self.assertRaises(ValueError):
                    reserve_paper_outputs(a, Path(str(a).upper()))
                self.assertFalse(a.exists())

    def test_both_scripts_write_isolated_paper_labels(self):
        for name, detail, metric_name in (("compare_wsr", "detailed_wsr_per_sample_allK.csv", "Mean WSR"),
                                         ("compare_sinr", "detailed_sinr_per_user_allK.csv", "Mean SINR")):
            with self.subTest(script=name), tempfile.TemporaryDirectory() as tmp:
                module = script(name)
                cfg = EvalConfig(K_list=[3], num_maps=1, test_size=1, algorithms=["topk_ska_du"],
                                 save_dir=tmp, save_csv="summary.csv")
                sample = torch.tensor([1.0]) if name == "compare_wsr" else torch.tensor([[1.0, 2.0, 3.0]])
                det = {"TopK Association + SKA-DU": sample}
                patches = (patch.object(module, "device_select", return_value=torch.device("cpu")),
                           patch.object(module, "gen_model", return_value=object()),
                           patch.object(module, "make_base_cfg", return_value=object()),
                           patch.object(module, "load_all_models", return_value={}),
                           patch.object(module, "generate_test_set", return_value=(object(), object())),
                           patch.object(module, "eval_all_metrics", return_value=(det, {next(iter(det)): 0.1})))
                from contextlib import ExitStack
                with ExitStack() as stack:
                    for p in patches:
                        stack.enter_context(p)
                    module.run_comparison(cfg)
                summary, detailed = Path(tmp) / "summary.csv", Path(tmp) / detail
                self.assertEqual(pd.read_csv(summary)["Algorithm"].tolist(), list(det))
                self.assertIn(metric_name, pd.read_csv(summary).columns)
                self.assertEqual(set(pd.read_csv(detailed)["Algorithm"]), set(det))
                old_summary, old_detail = summary.read_bytes(), detailed.read_bytes()
                with self.assertRaises(FileExistsError):
                    module.run_comparison(cfg)
                self.assertEqual(summary.read_bytes(), old_summary)
                self.assertEqual(detailed.read_bytes(), old_detail)


if __name__ == "__main__":
    unittest.main()
