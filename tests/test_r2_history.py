# -*- coding: utf-8 -*-
"""Unit tests for the historical TCOM figure replay.

The tests use synthetic fixtures in a temporary directory.  They do not read
the archived experiment results and never write outside ``TemporaryDirectory``.
Run from the repository root (``-B`` avoids bytecode writes in the read-only
sandbox checkout)::

    $env:PYTHONPATH=(Resolve-Path .\\src).Path
    .\\.venv\\Scripts\\python.exe -B -m unittest tests.test_r2_history -v
"""
from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# The editable install in this checkout points at another source tree; put the
# repository's src first so the shared tcom_r2 style module is importable.
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_PLOT = ROOT / "scripts" / "plot" / "plot_r2_history.py"
_SPEC = importlib.util.spec_from_file_location("plot_r2_history", _PLOT)
history = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = history  # required by @dataclass during module exec
_SPEC.loader.exec_module(history)


class HistoryReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        history.setup_style()

    def setUp(self):
        # ``tempfile.TemporaryDirectory`` sets a restrictive DACL that the DSH
        # sandbox token cannot write to in this checkout.  A plain mkdir under
        # the platform temp root inherits the writable ACL and still keeps the
        # tests outside the repository.
        self.addCleanup(plt.close, "all")
        self.root = Path(tempfile.gettempdir()) / f"r2_history_test_{uuid.uuid4().hex}"
        self.root.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    # ---- pure data helpers -------------------------------------------------

    def test_ecdf_is_unsmoothed_right_continuous_and_keeps_zero(self):
        x, y = history.empirical_cdf([0.0, 0.0, 1.0, 2.0])
        np.testing.assert_allclose(x, [0.0, 0.0, 1.0, 2.0])
        np.testing.assert_allclose(y, [0.0, 0.5, 0.75, 1.0])
        # Every step height is an exact observation count, not a fitted curve.
        np.testing.assert_allclose(np.diff(y), [0.5, 0.25, 0.25])

    def test_ecdf_rejects_empty_input(self):
        with self.assertRaises(ValueError):
            history.empirical_cdf([])

    def test_pchip_reproduces_linear_data_and_endpoints(self):
        x = np.array([1.0, 200.0, 1000.0, 6000.0])
        y = 5.0 + 0.01 * x
        grid = np.array([1.0, 20.0, 600.0, 3000.0, 6000.0])
        plotted = history._pchip_interpolate(x, y, grid)
        np.testing.assert_allclose(plotted, 5.0 + 0.01 * grid, rtol=1e-12, atol=1e-10)
        self.assertAlmostEqual(float(plotted[0]), float(y[0]))
        self.assertAlmostEqual(float(plotted[-1]), float(y[-1]))

    def test_pchip_preserves_monotonicity(self):
        x = np.array([1.0, 200.0, 400.0, 1200.0, 6000.0])
        y = np.array([10.0, 12.0, 18.0, 19.0, 25.0])
        grid = np.linspace(1.0, 6000.0, 200)
        plotted = history._pchip_interpolate(x, y, grid)
        self.assertTrue(np.all(np.diff(plotted) >= -1e-12))
        self.assertAlmostEqual(float(plotted[0]), 10.0)
        self.assertAlmostEqual(float(plotted[-1]), 25.0)

    def test_smooth_train_log_resamples_and_smooths(self):
        steps = np.array([1.0, 200.0, 400.0, 6000.0])
        values = np.array([10.0, 20.0, 30.0, 40.0])
        curve = history.smooth_train_log(pd.DataFrame({"step": steps, "val_wsr": values}))
        self.assertEqual(curve["grid"][0], 1.0)
        self.assertEqual(curve["grid"][-1], 6000.0)
        self.assertEqual(len(curve["grid"]), 301)  # step 1 + 300 grid points (20..6000)
        self.assertAlmostEqual(float(curve["plotted"][0]), 10.0)
        expected_last = (
            pd.Series(values).ewm(alpha=history.EMA_ALPHA, adjust=False).mean().iloc[-1]
        )
        self.assertAlmostEqual(float(curve["plotted"][-1]), float(expected_last))
        np.testing.assert_allclose(np.diff(curve["grid"][1:]), 20.0)

    def test_smooth_train_log_deduplicates_and_requires_columns(self):
        frame = pd.DataFrame(
            {
                "step": [1.0, 200.0, 200.0, 400.0],
                "val_wsr": [10.0, 20.0, 99.0, 30.0],
            }
        )
        curve = history.smooth_train_log(frame, max_step=400.0)
        self.assertEqual(curve["step"].tolist(), [1.0, 200.0, 400.0])
        self.assertEqual(curve["raw"].tolist(), [10.0, 99.0, 30.0])
        with self.assertRaises(ValueError):
            history.smooth_train_log(pd.DataFrame({"step": [1.0, 2.0]}))

    # ---- source validation -------------------------------------------------

    def _k10_frame(self, maps=2, fades=2, users=2):
        rows = []
        for algorithm in ("WMMSE (100 iters)", "G-R-WMMSE (100 iters)", "DeepFP-CF", "SKA-DU"):
            for sample_id in range(maps * fades):
                for user_idx in range(users):
                    rows.append(
                        {
                            "sample_id": sample_id,
                            "map_idx": sample_id // fades,
                            "fade_idx": sample_id % fades,
                            "user_idx": user_idx,
                            "algorithm": algorithm,
                            "rate_bps_hz": 1.0 + 0.01 * sample_id + 0.1 * user_idx,
                            "alpha": 1.0 + 0.01 * user_idx,
                        }
                    )
        return pd.DataFrame(rows)

    def test_validate_k10_reshapes_archived_grid(self):
        rates = history.validate_k10(self._k10_frame(), maps=2, fades=2, users=2)
        self.assertEqual(len(rates["ska"]), 8)
        np.testing.assert_allclose(
            rates["ska"],
            [1.0, 1.1, 1.01, 1.11, 1.02, 1.12, 1.03, 1.13],
        )
        with self.assertRaises(ValueError):
            history.validate_k10(self._k10_frame().iloc[:-1], maps=2, fades=2, users=2)

    def test_validate_k10_rejects_alias_collision(self):
        frame = self._k10_frame()
        frame["algorithm"] = frame["algorithm"].replace(
            {"SKA-DU": "AS-DUGNN"}
        )
        # One SKA-DU row group remains under the old name only; this must not
        # silently split into two different series.
        frame = pd.concat(
            [
                frame,
                pd.DataFrame(
                    [
                        {
                            "sample_id": 0,
                            "map_idx": 0,
                            "fade_idx": 0,
                            "user_idx": 0,
                            "algorithm": "SKA-DU",
                            "rate_bps_hz": 1.0,
                            "alpha": 1.0,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
        with self.assertRaisesRegex(ValueError, "conflicting aliases"):
            history.validate_k10(frame, maps=2, fades=2, users=2)

    def test_validate_diff_sources_relabels_historical_alias(self):
        cross = pd.DataFrame(
            {
                "train_K": [50, 50],
                "test_K": [10, 50],
                "WMMSE_100": [10.0, 20.0],
                "DEEPFP_CF": [9.0, 19.0],
                "AS_DUGNN": [8.0, 18.0],
            }
        )
        metrics = pd.DataFrame(
            {
                "K": [10, 50, 10, 50],
                "Algorithm": [
                    "TopK Association + WMMSE",
                    "TopK Association + WMMSE",
                    "TopK Association + AS-DUGNN",
                    "TopK Association + AS-DUGNN",
                ],
                "Mean WSR": [10.0, 20.0, 11.0, 21.0],
            }
        )
        diff = history.validate_diff_sources(cross, metrics)
        self.assertEqual(diff["train_k"], 50)
        np.testing.assert_allclose(diff["cross"]["ska"], [8.0, 18.0])
        np.testing.assert_allclose(diff["ceiling"], [11.0, 21.0])
        self.assertLess(diff["wmmse_delta_max"], 1e-12)
        bad = cross.copy()
        bad.loc[0, "WMMSE_100"] = 12.0
        with self.assertRaisesRegex(ValueError, "WMMSE_100 disagrees"):
            history.validate_diff_sources(bad, metrics)

    def test_validate_sweeps_builds_four_absolute_curves(self):
        x = np.arange(0.0, 1.0 + 1e-9, 0.1)
        random = pd.DataFrame(
            {
                "interference_drop_ratio": x,
                "DEEPFP_CF": 100.0 - 10.0 * x,
                "AS_DUGNN": 110.0 - 10.0 * x,
                "WMMSE": 90.0 - 10.0 * x,
                "G_R_WMMSE": 120.0 - 10.0 * x,
            }
        )
        targeted = pd.DataFrame(
            {
                "weakest_complete_drop_ratio": x,
                "DEEPFP_CF": 100.0 - 5.0 * x,
                "AS_DUGNN": 110.0 - 5.0 * x,
                "WMMSE": 90.0 - 5.0 * x,
                "G_R_WMMSE": 120.0 - 5.0 * x,
            }
        )
        sweeps = history.validate_sweeps(random, targeted)
        np.testing.assert_allclose(sweeps["panels"]["random"]["x"], 100.0 * x)
        np.testing.assert_allclose(sweeps["panels"]["targeted"]["x"], 100.0 * x)
        self.assertEqual(
            set(sweeps["panels"]["random"]["values"]), {"gr", "wmmse", "deepfp", "ska"}
        )
        table = history.build_robustness_table(sweeps)
        self.assertEqual(len(table), 88)  # 2 panels x 4 series x 11 points
        self.assertNotIn("RZF", set(table["algorithm"]))
        self.assertEqual(float(table["x_percent"].min()), 0.0)
        self.assertEqual(float(table["x_percent"].max()), 100.0)

    # ---- end-to-end rendering (synthetic data, temp output) ----------------

    def _synthetic_diff(self):
        k = np.array([10, 20, 30, 40, 50])
        return {
            "train_k": 50,
            "test_k": k,
            "cross": {
                "wmmse": np.array([120.0, 190.0, 216.0, 224.0, 228.0]),
                "deepfp": np.array([103.0, 154.0, 177.0, 188.0, 194.0]),
                "ska": np.array([105.0, 159.0, 184.0, 197.0, 204.0]),
            },
            "ceiling": np.array([115.0, 162.0, 185.0, 197.0, 204.1]),
            "wmmse_delta_max": 0.0,
        }

    def _synthetic_sweeps(self):
        x = np.arange(0.0, 100.0 + 1e-9, 10.0)
        return {
            "panels": {
                "random": {
                    "x": x,
                    "values": {
                        "gr": 200.0 - 1.2 * x,
                        "wmmse": 178.0 - 1.0 * x,
                        "deepfp": 177.0 - 1.0 * x,
                        "ska": 185.0 - 0.9 * x,
                    },
                },
                "targeted": {
                    "x": x,
                    "values": {
                        "gr": 203.0 - 0.2 * x,
                        "wmmse": 178.0 - 0.3 * x,
                        "deepfp": 177.0 - 0.4 * x,
                        "ska": 185.0 - 0.2 * x,
                    },
                },
            },
            "check_delta_max": 0.0,
        }

    def test_all_four_figures_use_fixed_canvas(self):
        rates = history.validate_k10(
            self._k10_frame(maps=5, fades=2, users=3), maps=5, fades=2, users=3
        )
        conv_curves = []
        for series in history.CONVERGENCE_SERIES:
            base = 100.0 + 10.0 * len(conv_curves)
            frame = pd.DataFrame(
                {
                    "step": [1.0] + list(np.arange(200.0, 6000.1, 200.0)),
                    "val_wsr": base + 20.0 * np.log1p(
                        np.array([0.0] + list(np.arange(200.0, 6000.1, 200.0))) / 200.0
                    ),
                }
            )
            conv_curves.append((series, history.smooth_train_log(frame)))

        history.draw_cdf(rates, self.root)
        history.draw_convergence(conv_curves, self.root)
        history.draw_diff(self._synthetic_diff(), self.root)
        history.draw_robustness(self._synthetic_sweeps(), self.root)

        expected = {
            "per_user_rate_cdf_K10.png": (1380, 990),
            "convergence_v2_K30.png": (1380, 990),
            "diff_user_compare.png": (1380, 990),
            "robustness_combined_abs.png": (2580, 945),
        }
        for name, pixels in expected.items():
            self.assertTrue((self.root / name).exists(), name)
            self.assertEqual(history._png_size(self.root / name), pixels)
            self.assertGreater((self.root / name).stat().st_size, 1000)
            self.assertGreater((self.root / name.replace(".png", ".pdf")).stat().st_size, 1000)

    def test_fixed_canvas_guard_rejects_oversized_artists(self):
        fig, ax = plt.subplots(figsize=(4.6, 3.3))
        ax.plot([0.0, 1.0], [0.0, 1.0])
        ax.text(0.5, 1.5, "outside", transform=ax.transAxes)
        with self.assertRaises(RuntimeError):
            history._assert_canvas(fig, "probe")

    # ---- provenance helpers ------------------------------------------------

    def test_png_size_rejects_non_png(self):
        path = self.root / "not.png"
        path.write_text("hello", encoding="utf-8")
        with self.assertRaises(ValueError):
            history._png_size(path)

    def test_fingerprint_check_reports_missing_and_mismatch(self):
        good = self.root / "good.bin"
        good.write_bytes(b"payload")
        spec = history.SourceSpec(
            path=str(good),
            sha256=history.sha256_file(good),
            role="probe",
        )
        with patch.dict(history.EXPECTED_PAPER_PDFS, {}, clear=True):
            with patch.dict(history.EXPECTED_SOURCES, {"probe": spec}, clear=True):
                self.assertEqual(history.verify_historical_fingerprints(), [])
            spec_bad = history.SourceSpec(path=str(good), sha256="0" * 64, role="probe")
            with patch.dict(history.EXPECTED_SOURCES, {"probe": spec_bad}, clear=True):
                problems = history.verify_historical_fingerprints()
            self.assertEqual(len(problems), 1)
            self.assertEqual(problems[0]["reason"], "sha256 mismatch")
            with patch.dict(
                history.EXPECTED_SOURCES,
                {"missing": history.SourceSpec(str(self.root / "nope"), "0" * 64, "probe")},
                clear=True,
            ):
                problems = history.verify_historical_fingerprints()
            self.assertEqual(problems[0]["reason"], "missing")


if __name__ == "__main__":
    unittest.main()
