# -*- coding: utf-8 -*-
"""
tests/test_resume_roundtrip.py

Unit test for the checkpoint-resume path (deliverable 4.1).

Round-trips a checkpoint through common.training.save_checkpoint ->
common.train_engine._try_load_resume_state (the function run_wsr_training uses
to resolve + load a resume checkpoint) and asserts every field survives, then
loads the state dicts into FRESHLY built model/optimizer objects -- exactly what
run_wsr_training does on resume -- and asserts equality of parameters, buffers
and the AdamW optimizer state.

Also covers: resume-path resolution (file / run-root dir / missing),
K-mismatch skipping, code_version provenance, and the append-mode CSVLogger
that keeps train_log.csv/timing.csv across a resume.

Run:  .venv\\Scripts\\python.exe tests\\test_resume_roundtrip.py
"""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from cf_mimo.training import (  # noqa: E402
    CSVLogger,
    TRAIN_LOG_HEADER,
    TIMING_LOG_HEADER,
    code_version,
    save_checkpoint,
)
from cf_mimo.training import _resolve_resume_path, _try_load_resume_state  # noqa: E402


class TinyNet(nn.Module):
    """Small stand-in for a beamforming net: parameters + a persistent buffer."""

    def __init__(self, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.fc1 = nn.Linear(8, 6)
        self.fc2 = nn.Linear(6, 3)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g))
        self.register_buffer("running_scale", torch.tensor([2.5, -1.25, 0.75]))

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def make_args(**over):
    base = dict(
        run_dir="runs/resume_test_unit",
        seed=42,
        M=50,
        N=4,
        K_list=[30],
        AP_limit=8,
        UE_limit=4,
        P_max=0.2,
        steps=1500,
        batch_size=64,
        train_maps_per_buffer=20,
        train_fades_per_map=5,
        reuse_epochs=10,
        val_maps=10,
        val_fades_per_map=2,
    )
    base.update(over)
    return argparse.Namespace(**base)


def train_a_few_steps(model, optimizer, seed=0, n=3):
    """Give the optimizer real AdamW state (exp_avg / exp_avg_sq / step)."""
    g = torch.Generator().manual_seed(seed)
    for _ in range(n):
        x = torch.randn(4, 8, generator=g)
        loss = model(x).pow(2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return float(loss.item())


def tensor_state_equal(a, b, path="") -> None:
    if isinstance(a, dict):
        assert set(a.keys()) == set(b.keys()), f"key mismatch at {path}: {a.keys()} vs {b.keys()}"
        for k in a:
            tensor_state_equal(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), f"length mismatch at {path}"
        for i, (x, y) in enumerate(zip(a, b)):
            tensor_state_equal(x, y, f"{path}[{i}]")
    elif torch.is_tensor(a):
        assert torch.is_tensor(b), f"type mismatch at {path}"
        assert a.dtype == b.dtype, f"dtype mismatch at {path}: {a.dtype} vs {b.dtype}"
        assert a.shape == b.shape, f"shape mismatch at {path}"
        assert torch.equal(a, b), f"value mismatch at {path}"
    else:
        assert a == b, f"value mismatch at {path}: {a!r} vs {b!r}"


class ResumeRoundTripTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="resume_unit_")
        self.root = Path(self.tmp.name)
        self.scenario = self.root / "M50_K30"
        self.scenario.mkdir(parents=True)
        self.args = make_args()

    def tearDown(self):
        self.tmp.cleanup()

    # ---------------------------------------------------------------- helpers
    def _write_checkpoint(self, path: Path, K=30, step=300, best=7.5,
                          cycle_idx=3, step_in_cycle=50, resumed_from=None,
                          seed=0):
        model = TinyNet(seed)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        train_a_few_steps(model, opt, seed=seed)
        save_checkpoint(
            path,
            model=model,
            optimizer=opt,
            step=step,
            best_val_wsr=best,
            args=self.args,
            K_users=K,
            cycle_idx=cycle_idx,
            step_in_cycle=step_in_cycle,
            resumed_from=resumed_from,
        )
        return model, opt

    # ---------------------------------------------------------------- tests
    def test_01_roundtrip_every_field(self):
        ckpt_path = self.scenario / "latest.pt"
        model, opt = self._write_checkpoint(
            ckpt_path,
            resumed_from=[{"at": "2026-09-11T10:00:00+08:00", "step": 200, "from": "x.pt", "K": 30}],
        )

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        # historical fields
        self.assertEqual(ckpt["step"], 300)
        self.assertEqual(ckpt["best_val_wsr"], 7.5)
        self.assertEqual(ckpt["K"], 30)
        self.assertEqual(ckpt["args"], vars(self.args))
        # new provenance / resume fields
        self.assertEqual(ckpt["cycle_idx"], 3)
        self.assertEqual(ckpt["step_in_cycle"], 50)
        self.assertEqual(
            ckpt["resumed_from"],
            [{"at": "2026-09-11T10:00:00+08:00", "step": 200, "from": "x.pt", "K": 30}],
        )
        cv = code_version()
        self.assertEqual(ckpt["code_version"], cv["code_version"])
        self.assertEqual(ckpt["code_version_sha"], cv["code_version_sha"])
        self.assertEqual(ckpt["code_version_dirty"], cv["code_version_dirty"])
        self.assertRegex(ckpt["code_version"], r"^([0-9a-f]{40}(-dirty)?|unknown)$")
        # saved_at is an ISO-8601 timestamp with a timezone offset
        self.assertRegex(
            ckpt["saved_at"],
            r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}([+-]\d{2}:\d{2})?$",
        )
        # every field the resume path reads is present
        for key in ("model_state_dict", "optimizer_state_dict"):
            self.assertIn(key, ckpt)

    def test_02_state_dicts_restore_into_fresh_objects(self):
        """This mirrors run_wsr_training: rebuild, then load into the new objects."""
        ckpt_path = self.scenario / "latest.pt"
        model, opt = self._write_checkpoint(ckpt_path)

        fresh = TinyNet(seed=12345)          # different init on purpose
        fresh_opt = torch.optim.AdamW(fresh.parameters(), lr=1e-9, weight_decay=0.0)
        self.assertFalse(torch.equal(fresh.fc1.weight, model.fc1.weight))

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        fresh.load_state_dict(ckpt["model_state_dict"])
        fresh_opt.load_state_dict(ckpt["optimizer_state_dict"])

        tensor_state_equal(model.state_dict(), fresh.state_dict(), "model")
        tensor_state_equal(
            opt.state_dict()["state"], fresh_opt.state_dict()["state"], "optimizer.state"
        )
        self.assertEqual(
            opt.state_dict()["param_groups"][0]["lr"],
            fresh_opt.state_dict()["param_groups"][0]["lr"],
        )
        # AdamW step counter must survive (it drives bias correction)
        first_state = next(iter(fresh_opt.state_dict()["state"].values()))
        self.assertEqual(int(first_state["step"].item()), 3)

    def test_03_resolve_and_load_paths(self):
        ckpt_path = self.scenario / "latest.pt"
        self._write_checkpoint(ckpt_path)

        # (a) default: <scenario dir>/latest.pt
        self.assertEqual(
            _resolve_resume_path(None, ckpt_path, self.args, 30), ckpt_path
        )
        # (b) explicit file
        self.assertEqual(
            _resolve_resume_path(str(ckpt_path), self.root / "nope.pt", self.args, 30),
            ckpt_path,
        )
        # (c) explicit run-root dir -> <dir>/M{M}_K{K}/latest.pt
        self.assertEqual(
            _resolve_resume_path(str(self.root), self.root / "nope.pt", self.args, 30),
            ckpt_path,
        )
        # (d) nothing on disk -> None (fresh start)
        self.assertIsNone(
            _resolve_resume_path(None, self.root / "absent.pt", self.args, 30)
        )
        # (e) a bogus --resume_from is an error, not a silent fresh start
        with self.assertRaises(FileNotFoundError):
            _resolve_resume_path(str(self.root / "absent.pt"), ckpt_path, self.args, 30)

        ckpt, path = _try_load_resume_state(None, ckpt_path, self.scenario, self.args, 30)
        self.assertEqual(path, ckpt_path)
        self.assertEqual(ckpt["step"], 300)

        # (f) checkpoint trained at another K is skipped, not misapplied
        other = self.scenario / "otherK.pt"
        self._write_checkpoint(other, K=50)
        self.assertIsNone(
            _try_load_resume_state(str(other), ckpt_path, self.scenario, self.args, 30)
        )

    def test_04_code_version_matches_git(self):
        cv = code_version()
        try:
            expected_sha = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=20,
            ).stdout.strip()
            porcelain = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=20,
            ).stdout.strip()
        except Exception as exc:  # pragma: no cover - git not installed
            self.skipTest(f"git unavailable: {exc}")
        if not expected_sha:
            self.skipTest("not a git checkout")
        expected = f"{expected_sha}-dirty" if porcelain else expected_sha
        self.assertEqual(cv["code_version_sha"], expected_sha)
        self.assertEqual(cv["code_version"], expected)
        # cached: a second call must return the identical object (no re-shelling)
        self.assertIs(code_version(), cv)

    def test_code_version_new_and_legacy_environment_override(self):
        import cf_mimo.training.infra as infra
        with patch.object(infra, "_CODE_VERSION_CACHE", None):
            for env, expected in (({"SDUGNN_CODE_VERSION": "old"}, "old"),
                                  ({"SKA_DU_CODE_VERSION": "new"}, "new"),
                                  ({"SKA_DU_CODE_VERSION": "new", "SDUGNN_CODE_VERSION": "old"}, "new"),
                                  ({"SKA_DU_CODE_VERSION": "", "SDUGNN_CODE_VERSION": "old"}, "old")):
                with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                    self.assertEqual(code_version(refresh=True), {
                        "code_version": expected, "code_version_sha": expected,
                        "code_version_dirty": False})

    def test_05_csv_logger_append_keeps_rows(self):
        log = self.scenario / "train_log.csv"
        first = CSVLogger(log, TRAIN_LOG_HEADER)
        first.append([100, 1.0, -1.0, 3e-4, 5.0, 5.0, 20, 5, 10, 2])

        # a resumed run must APPEND, keeping the header and the pre-crash rows
        resumed = CSVLogger(log, TRAIN_LOG_HEADER, append=True)
        resumed.append([200, 2.0, -2.0, 3e-4, 6.0, 6.0, 20, 5, 10, 2])

        lines = log.read_text().strip().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0], ",".join(TRAIN_LOG_HEADER))
        self.assertTrue(lines[1].startswith("100,"))
        self.assertTrue(lines[2].startswith("200,"))

        # append=False keeps the historical truncating behaviour
        CSVLogger(log, TRAIN_LOG_HEADER)
        self.assertEqual(len(log.read_text().strip().splitlines()), 1)

        timing = self.scenario / "timing.csv"
        t1 = CSVLogger(timing, TIMING_LOG_HEADER)
        t1.append([1, 0, 10, "12.5", 10, "1.1000", "1.500", "0.200"])
        t2 = CSVLogger(timing, TIMING_LOG_HEADER, append=True)
        t2.append([2, 10, 20, "11.5", 10, "1.0000", "1.500", "0.400"])
        rows = timing.read_text().strip().splitlines()
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0], ",".join(TIMING_LOG_HEADER))


if __name__ == "__main__":
    unittest.main(verbosity=2)
