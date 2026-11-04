"""Regression tests for old and current plot input schemas.

All input fixtures and output paths are temporary. Figure saves are intercepted;
no experiment results or existing figures are read or overwritten.
"""
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


PLOT_ROOT = Path(__file__).resolve().parents[1] / "scripts" / "plot"


def load_plot(name):
    spec = importlib.util.spec_from_file_location(name, PLOT_ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


csi = load_plot("plot_csi_removal_protocol")
cross_k = load_plot("plot_diff_user_compare")
profile = load_plot("plot_aplimit_vram")
latency = load_plot("plot_ablation_latency_comparison")


class PlotNameCompatibilityTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(plt.close, "all")
        self.root = Path(self.temp.name)
        self.saved = []

    def csv(self, name, data):
        path = self.root / name
        pd.DataFrame(data).to_csv(path, index=False)
        return path

    def capture_figure(self, *_args, **_kwargs):
        self.saved.append([
            [(line.get_label(), list(line.get_xdata()), list(line.get_ydata()))
             for line in ax.lines]
            for ax in plt.gcf().axes
        ])

    def test_csi_old_and_current_columns_preserve_values(self):
        for name in ("AS_DUGNN", "AS-DUGNN", "ADAPTIVE_UNFOLDING"):
            with self.subTest(name=name):
                path = self.csv("csi.csv", {
                    "interference_drop_ratio": [0.0, 0.5],
                    "RZF": [4.0, 3.0], name: [5.0, 4.0],
                    "RZF_perfectCSI": [10.0, 10.0],
                })
                key, x, series = csi.read_sweep(path)
                self.assertEqual(key, "interference_drop_ratio")
                self.assertEqual(x, [0.0, 50.0])
                self.assertEqual(series["ADAPTIVE_UNFOLDING"], [50.0, 40.0])
                self.assertEqual(series["RZF"], [40.0, 30.0])
                self.assertNotIn("SKA_DU", series)

    def test_csi_rejects_alias_collision(self):
        path = self.csv("csi_collision.csv", {
            "interference_drop_ratio": [0.0], "RZF": [1.0],
            "RZF_perfectCSI": [1.0], "AS_DUGNN": [2.0],
            "ADAPTIVE_UNFOLDING": [3.0],
        })
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            csi.read_sweep(path)

    def test_cross_k_old_and_current_plot_same_coordinates(self):
        for name in ("AS_DUGNN", "ADAPTIVE_UNFOLDING"):
            with self.subTest(name=name):
                path = self.csv("cross.csv", {"test_K": [10, 20], name: [44.0, 55.0]})
                self.saved.clear()
                with patch.object(cross_k, "load_per_k_ska_du", return_value={10: 60.0, 20: 70.0}), \
                     patch.object(cross_k, "apply_ieee_style"), \
                     patch.object(plt, "savefig", side_effect=self.capture_figure):
                    cross_k.plot_diff_user_curve(path, self.root / "figures")
                self.assertTrue(self.saved)
                curves = self.saved[0][0]
                self.assertEqual(curves[0][1:], ([10, 20], [44.0, 55.0]))
                self.assertIn("Sparse unfolding", curves[0][0])
                self.assertEqual(curves[1][1:], ([10, 20], [60.0, 70.0]))
                self.assertEqual(curves[1][0], cross_k.PER_K_LABEL)

    def test_cross_k_rejects_alias_collision(self):
        path = self.csv("cross_collision.csv", {
            "test_K": [10], "AS_DUGNN": [1.0], "ADAPTIVE_UNFOLDING": [2.0],
        })
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            cross_k.plot_diff_user_curve(path, self.root / "figures")

    def test_per_k_reference_requires_paper_provenance(self):
        path = self.csv("reference.csv", {
            "K": [10], "Algorithm": ["ADAPTIVE_UNFOLDING"], "Mean WSR": [42.0],
        })
        with self.assertRaises(SystemExit):
            cross_k.load_per_k_ska_du(path)
        path = self.csv("reference.csv", {
            "K": [10], "Algorithm": ["TopK Association + AS-DUGNN"], "Mean WSR": [42.0],
        })
        with self.assertRaises(SystemExit):
            cross_k.load_per_k_ska_du(path)
        with patch.object(cross_k, "PER_K_CSV", path):
            self.assertEqual(cross_k.load_per_k_ska_du(path), {10: 42.0})
        path = self.csv("reference.csv", {
            "K": [10], "Algorithm": ["SKA-DU"], "Mean WSR": [43.0],
        })
        self.assertEqual(cross_k.load_per_k_ska_du(path), {10: 43.0})

    def test_profile_old_and_current_plot_same_coordinates(self):
        for adaptive, dense in (("AS_DUGNN", "DUGNN"),
                                ("ADAPTIVE_UNFOLDING", "DENSE_UNFOLDING")):
            with self.subTest(adaptive=adaptive, dense=dense):
                path = self.csv("profile.csv", {
                    "AP_limit": [1, 2],
                    f"{adaptive}_Inf_VRAM_MB": [11.0, 12.0],
                    f"{adaptive}_Train_VRAM_MB": [21.0, 22.0],
                    f"{dense}_Inf_VRAM_MB": [31.0, 32.0],
                    f"{dense}_Train_VRAM_MB": [41.0, 42.0],
                })
                self.saved.clear()
                with patch.object(profile, "apply_ieee_style"), \
                     patch.object(plt, "savefig", side_effect=self.capture_figure):
                    profile.plot_aplimit_vram(path, self.root / "profile.png")
                self.assertTrue(self.saved)
                axes = self.saved[0]
                self.assertEqual([line[1:] for line in axes[0]],
                                 [([1, 2], [11.0, 12.0]), ([1, 2], [31.0, 32.0])])
                self.assertEqual([line[1:] for line in axes[1]],
                                 [([1, 2], [21.0, 22.0]), ([1, 2], [41.0, 42.0])])
                self.assertNotEqual(axes[0][0][0], axes[0][1][0])
                self.assertNotIn("SKA-DU", [line[0] for line in axes[0]])

    def test_profile_rejects_alias_collision(self):
        path = self.csv("profile_collision.csv", {
            "AP_limit": [1], "AS_DUGNN_Inf_VRAM_MB": [1.0],
            "ADAPTIVE_UNFOLDING_Inf_VRAM_MB": [2.0],
        })
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            profile.plot_aplimit_vram(path, self.root / "profile.png")

    def test_latency_local_dense_mapping_and_collision(self):
        for adaptive, dense in (("AS_DUGNN", "DUGNN"),
                                ("ADAPTIVE_UNFOLDING", "DENSE_UNFOLDING")):
            with self.subTest(adaptive=adaptive, dense=dense):
                path = self.csv("latency.csv", {"K": [10, 20], adaptive: [1.0, 2.0], dense: [3.0, 4.0]})
                self.saved.clear()
                with patch.object(latency, "apply_ieee_style"), \
                     patch.object(plt, "savefig", side_effect=self.capture_figure):
                    latency.plot_latency_curve(path, self.root / "latency.png")
                self.assertEqual([line[1:] for line in self.saved[0][0]],
                                 [([10, 20], [1.0, 2.0]), ([10, 20], [3.0, 4.0])])
        path = self.csv("latency_collision.csv", {
            "K": [10], "AS_DUGNN": [1.0], "DUGNN": [2.0], "DENSE_UNFOLDING": [3.0],
        })
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            latency.plot_latency_curve(path, self.root / "latency.png")


if __name__ == "__main__":
    unittest.main()
