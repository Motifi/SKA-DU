"""Fast checks for the paper SKA-DU entry; no training is run."""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/train/train_ska_du.py"
spec = importlib.util.spec_from_file_location("train_ska_du", SCRIPT)
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


class PaperEntryTests(unittest.TestCase):
    def test_paper_defaults_and_controls(self):
        args = entry.build_parser().parse_args([])
        self.assertEqual((args.M, args.N, args.K_list, args.AP_limit, args.UE_limit, args.P_max),
                         (50, 4, [10, 20, 30, 40, 50], 8, 4, 0.2))
        self.assertEqual((args.seed, args.steps, args.reuse_epochs, args.batch_size), (42, 6000, 10, 64))
        self.assertEqual((args.lr, args.weight_decay, args.max_grad_norm), (3e-4, 1e-4, 1.0))
        self.assertEqual(args.lr_decay_steps, [2000, 3800, 5000])
        self.assertEqual(args.lr_decay_scales, [0.4, 0.15, 0.05])
        self.assertEqual((args.num_workers, args.train_maps_per_buffer, args.train_fades_per_map), (8, 200, 40))
        self.assertEqual((args.val_maps, args.val_fades_per_map, args.val_every, args.save_every), (100, 3, 200, 200))
        self.assertEqual((args.val_topo_seed_start, args.val_fade_seed_start), (1_000_000, 2_000_000))
        self.assertEqual((args.prune_mode, args.graph_edge_mode, args.graph_refresh_every), ("heuristic", "physics", 4))
        self.assertEqual((args.init_mode, args.graph_init, args.v_head_mode), ("rzf_fast", None, "subproblem"))
        for name in ("phys_uw", "phys_grad_feat", "untie_layers", "zero_init_residual", "deep_supervision", "use_user_weights"):
            self.assertTrue(getattr(args, name), name)
        args = entry.build_parser().parse_args(["--K_list", "50", "--steps", "1", "--num_workers", "0", "--no_phys_uw"])
        self.assertEqual((args.K_list, args.steps, args.num_workers, args.phys_uw), ([50], 1, 0, False))

    def test_factory_distinguishes_model_from_training_overrides(self):
        from types import SimpleNamespace
        from cf_mimo.models import SKA_DU, SparseUnfoldingBeamformer
        cfg = SimpleNamespace(M=5, N=2, K=3, P_max=.2, AP_limit=1, UE_limit=3)
        parser = entry.build_parser()
        device = torch.device("cpu")
        for options, expected in (([], SKA_DU),
                                  (["--steps", "1", "--seed", "8", "--batch_size", "1"], SKA_DU),
                                  (["--no_phys_uw"], SparseUnfoldingBeamformer),
                                  (["--graph_refresh_every", "5"], SparseUnfoldingBeamformer),
                                  (["--gate_hidden", "32"], SparseUnfoldingBeamformer)):
            with self.subTest(options=options):
                model = entry.build_model(parser.parse_args(options), cfg, device)
                self.assertIs(type(model), expected)

    def test_shared_factory_class_selection_is_explicit(self):
        from types import SimpleNamespace
        from cf_mimo.models import SKA_DU, SparseUnfoldingBeamformer
        from cf_mimo.models.ska_du_entry import build_model as generic_factory
        cfg = SimpleNamespace(M=5, N=2, K=3, P_max=.2, AP_limit=1, UE_limit=3)
        args = entry.build_parser().parse_args([])
        device = torch.device("cpu")
        self.assertIs(type(generic_factory(args, cfg, device)), SparseUnfoldingBeamformer)
        self.assertIs(type(generic_factory(args, cfg, device, model_class=SKA_DU)), SKA_DU)
        with self.assertRaises(TypeError):
            generic_factory(args, cfg, device, SKA_DU)
        bad = entry.build_parser().parse_args(["--no_phys_uw"])
        with self.assertRaises(ValueError):
            generic_factory(bad, cfg, device, model_class=SKA_DU)

    def test_paper_factory_matches_generic_initialization_forward_and_adamw(self):
        from types import SimpleNamespace
        from cf_mimo.models import SKA_DU, SparseUnfoldingBeamformer
        from cf_mimo.models.ska_du_entry import build_model as generic_factory
        cfg = SimpleNamespace(M=5, N=2, K=3, P_max=.2, AP_limit=1, UE_limit=3)
        args = entry.build_parser().parse_args([])
        device = torch.device("cpu")
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with torch.random.fork_rng():
                torch.manual_seed(103)
                H = torch.randn(1, 5, 2, 3, dtype=torch.complex64)
                S = torch.tensor([[[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 0, 1]]], dtype=torch.float32)
                weights = torch.tensor([[.8, 1., 1.2]])
                torch.manual_seed(77)
                generic = generic_factory(args, cfg, device)
                generic_rng = torch.get_rng_state().clone()
                torch.manual_seed(77)
                paper = entry.build_model(args, cfg, device)
                self.assertIs(type(generic), SparseUnfoldingBeamformer)
                self.assertIs(type(paper), SKA_DU)
                self.assertTrue(torch.equal(generic_rng, torch.get_rng_state()))
                self.assertEqual(list(generic.state_dict()), list(paper.state_dict()))
                for key, value in generic.state_dict().items():
                    self.assertTrue(torch.equal(value, paper.state_dict()[key]), key)
                self.assertEqual([name for name, _ in generic.named_parameters()],
                                 [name for name, _ in paper.named_parameters()])
                opt_generic = torch.optim.AdamW(generic.parameters(), lr=3e-4, weight_decay=1e-4)
                opt_paper = torch.optim.AdamW(paper.parameters(), lr=3e-4, weight_decay=1e-4)
                initial_rng = torch.get_rng_state().clone()
                outputs = []
                for model in (generic, paper):
                    torch.set_rng_state(initial_rng)
                    out = model(H, S, user_weights=weights, return_aux=False)
                    out.abs().square().sum().backward()
                    outputs.append((out.detach().clone(), torch.get_rng_state().clone()))
                self.assertTrue(torch.equal(outputs[0][0], outputs[1][0]))
                self.assertTrue(torch.equal(outputs[0][1], outputs[1][1]))
                updated = False
                for (name, a), (other, b) in zip(generic.named_parameters(), paper.named_parameters()):
                    self.assertEqual(name, other)
                    self.assertEqual(a.grad is None, b.grad is None, name)
                    if a.grad is not None:
                        self.assertTrue(torch.equal(a.grad, b.grad), name)
                        updated |= bool(torch.count_nonzero(a.grad))
                self.assertTrue(updated, "the optimizer regression must exercise nonzero gradients")
                before_step = {key: value.clone() for key, value in generic.state_dict().items()}
                torch.set_rng_state(initial_rng)
                opt_generic.step()
                after_generic = torch.get_rng_state().clone()
                torch.set_rng_state(initial_rng)
                opt_paper.step()
                self.assertTrue(torch.equal(after_generic, torch.get_rng_state()))
                changed = False
                for key, value in generic.state_dict().items():
                    self.assertTrue(torch.equal(value, paper.state_dict()[key]), key)
                    changed |= not torch.equal(before_step[key], value)
                self.assertTrue(changed, "the AdamW step must update parameters")
                for (name, a), (_, b) in zip(generic.named_parameters(), paper.named_parameters()):
                    state_a, state_b = opt_generic.state.get(a, {}), opt_paper.state.get(b, {})
                    self.assertEqual(set(state_a), set(state_b), name)
                    for key in state_a:
                        self.assertTrue(torch.equal(state_a[key], state_b[key]), (name, key))
                    if state_a:
                        self.assertEqual(int(state_a["step"].item()), 1)
        finally:
            torch.set_num_threads(old_threads)

    def test_exact_checkpoint_args_when_available(self):
        root = ROOT / "runs/as_dugnn_v2/run_1"
        checkpoints = [root / f"M50_K{k}" / "best.pt" for k in (10, 20, 30, 40, 50)]
        if not all(p.is_file() for p in checkpoints):
            self.skipTest("paper checkpoints are optional local artifacts")
        actual = vars(entry.build_parser().parse_args([]))
        for checkpoint in checkpoints:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)["args"]
            # Only the fresh destination is intentionally different.
            self.assertEqual({k: v for k, v in actual.items() if k != "run_dir"},
                             {k: v for k, v in saved.items() if k != "run_dir"}, str(checkpoint))

    def test_paper_checkpoint_matches_factory_when_available(self):
        checkpoint = ROOT / "runs/as_dugnn_v2/run_1/M50_K30/best.pt"
        if not checkpoint.is_file():
            self.skipTest("paper checkpoint is an optional local artifact")
        from cf_mimo.training import make_network_config
        args = entry.build_parser().parse_args([])
        model = entry.build_model(args, make_network_config(args, 30), torch.device("cpu"))
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
        from cf_mimo.models import SKA_DU
        self.assertIs(type(model), SKA_DU)
        result = model.load_state_dict(state, strict=True)
        self.assertEqual((result.missing_keys, result.unexpected_keys), ([], []))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1_131_688)

    def test_shared_engine_wiring_and_rng_untouched(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(entry, "run_wsr_training") as run:
            random.seed(123); np.random.seed(123); torch.manual_seed(123)
            py_before = random.getstate(); np_before = np.random.get_state(); torch_before = torch.get_rng_state().clone()
            entry.main(["--run_dir", tmp, "--K_list", "30", "--steps", "1"])
            self.assertEqual(random.getstate(), py_before)
            np_after = np.random.get_state()
            self.assertEqual(np_before[0], np_after[0]); np.testing.assert_array_equal(np_before[1], np_after[1])
            self.assertEqual(np_before[2:], np_after[2:]); self.assertTrue(torch.equal(torch_before, torch.get_rng_state()))
            args, build, forward = run.call_args.args
            self.assertEqual(args.K_list, [30]); self.assertEqual(Path(args.run_dir), Path(tmp) / "run_1")
            self.assertIs(build, entry.build_model); self.assertIs(forward, entry.forward_fn)
            self.assertEqual(run.call_args.kwargs, {"model_name": "SKA-DU", "project_outside": True, "fade_seed_stride": 10_000})

    def test_experimental_override_reports_the_generic_model(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(entry, "run_wsr_training") as run:
            entry.main(["--run_dir", tmp, "--no_phys_uw"])
            args, build, forward = run.call_args.args
            self.assertFalse(args.phys_uw)
            self.assertIs(build, entry.build_model)
            self.assertIs(forward, entry.forward_fn)
            self.assertEqual(run.call_args.kwargs, {
                "model_name": "SparseUnfoldingBeamformer (experimental override)",
                "project_outside": True, "fade_seed_stride": 10_000})

    def test_reserve_existing_run_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            old = base / "run_1"; old.mkdir()
            marker = old / "marker"; marker.write_text("unchanged", encoding="utf-8")
            self.assertEqual(entry.reserve_run_dir(tmp), base / "run_2")
            self.assertEqual(entry.reserve_run_dir(tmp), base / "run_3")
            with self.assertRaises(FileExistsError):
                entry.reserve_run_dir(str(old))
            with mock.patch.object(entry, "run_wsr_training") as run, contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    entry.main(["--run_dir", str(old)])
                run.assert_not_called()
            self.assertEqual(marker.read_text(encoding="utf-8"), "unchanged")

    def test_validation_before_reservation(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            for extra in (["--K_list", "30", "30"], ["--steps", "0"],
                          ["--num_workers", "-1"], ["--train_maps_per_buffer", "1", "--train_fades_per_map", "1"],
                          ["--lr_decay_steps", "10"]):
                with self.subTest(extra=extra), self.assertRaises(SystemExit):
                    entry.main(["--run_dir", tmp, *extra])
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_new_training_cli_names(self):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "src")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("train_sparse_unfolding.py", "train_serving_only.py", "train_dense_graph.py"):
                with self.subTest(script=name):
                    result = subprocess.run([sys.executable, str(ROOT / "scripts/train" / name), "--help"],
                                            cwd=tmp, env=env, capture_output=True, text=True, timeout=60)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("--run_dir", result.stdout)
                    self.assertIn("--n_layers", result.stdout)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_help_from_cli(self):
        env = os.environ.copy(); env["PYTHONPATH"] = str(ROOT / "src")
        result = subprocess.run([sys.executable, str(SCRIPT), "--help"], cwd=ROOT,
                                env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--run_dir", result.stdout)
        self.assertIn("--no_phys_uw", result.stdout)
        self.assertIn("seeds once", result.stdout)


if __name__ == "__main__":
    unittest.main()
