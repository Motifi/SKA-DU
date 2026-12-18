"""Regression checks for the v2 redraw. No model or experiment data required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.plot import plot_tcom_paper_final_v2 as plots


class PaperRedrawTest(TestCase):
    def test_table_only_method_excluded_from_charts(self):
        raw = {
            "3": pd.DataFrame(columns=["K", *plots.CORE, "pmmse"]),
            "9": pd.DataFrame({"key": ["pmmse", plots.S, "ft", "WMMSE5"]}),
            "A": pd.DataFrame(columns=["batch", "L4", "L5", "ska30", "deepfp",
                                       "deepfp_large", "gat", "gr100", "pmmse"]),
            "table": pd.DataFrame({"key": ["pmmse", "L10_K30"]}),
        }
        data = plots.plot_inputs(raw)
        self.assertEqual(list(data["3"]), ["K", *plots.CORE])
        self.assertEqual(list(data["9"].key), [plots.S, "ft", "WMMSE5"])
        self.assertNotIn("pmmse", data["A"])
        self.assertEqual(list(data["table"].key), ["pmmse", "L10_K30"])
        self.assertIn("pmmse", raw["3"])
        self.assertEqual(plots.S, "SKA-DGU")

    def test_marker_interleaving_preserves_full_paths(self):
        fig, ax = plots.plt.subplots()
        self.addCleanup(plots.plt.close, fig)
        line = plots.draw(ax, plots.S, [1, 2, 3], [0, 3, 1], marks=[0, 2])
        np.testing.assert_array_equal(line.get_xydata(), [[1, 0], [2, 3], [3, 1]])
        self.assertEqual(ax.lines[-1].get_markevery(), [0, 2])
        self.assertEqual(ax.get_legend_handles_labels()[1], ["SKA-DGU (L=10)"])
        self.assertEqual(plots.fmt("ft")["marker"], "*")
        self.assertEqual(plots.fmt("deepfp_deep")["mfc"], "#006B4F")

    def test_k10_cdf_uses_all_rates_and_no_symbols(self):
        data = {}
        summary = []
        for k in (10, 30):
            samples = np.repeat([0., 2., 5.], [100*k, 300*k, 600*k])
            data[f"rates{k}"] = pd.concat(
                [pd.DataFrame({"key": key, "rate": samples}) for key in plots.CORE])
            summary.extend((k, key, len(samples), np.quantile(samples, .1)) for key in plots.CORE)
        data["5"] = pd.DataFrame(summary, columns=["K", "key", "n", "p10"])
        with TemporaryDirectory() as folder, patch.object(plots, "OUT", Path(folder)):
            (plots.OUT/"data").mkdir()
            fig = plots.fig5(data)
            self.addCleanup(plots.plt.close, fig)
            self.assertEqual(len(fig.axes), 1)
            for ax in fig.axes:
                self.assertEqual(len(ax.lines), 5)
                for line in ax.lines:
                    self.assertFalse(line.get_marker())
                    np.testing.assert_allclose(line.get_ydata(), [0, .1, .4, 1])
            self.assertTrue((plots.OUT/"data/fig5_ecdf.csv").is_file())
