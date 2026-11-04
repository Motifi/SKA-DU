"""Explicit solver iteration budgets must not be conflated in figures."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from cf_mimo.viz import normalize_algorithm_name, normalize_algorithm_columns, load_results_csv
from cf_mimo.viz.style import FULL_ALGORITHM_ORDER, get_style


class AlgorithmNamesTest(unittest.TestCase):
    def test_iteration_budget_aliases(self):
        cases = {
            "WMMSE@5": "WMMSE",
            "WMMSE@100": "WMMSE_100",
            "TopK Association + WMMSE@100": "WMMSE_100",
            "G-R-WMMSE@10": "G_R_WMMSE_10",
            "G-R-WMMSE@100": "G_R_WMMSE",
            "TopK Association + G-R-WMMSE@10": "G_R_WMMSE_10",
        }
        for name, expected in cases.items():
            with self.subTest(name=name):
                self.assertEqual(normalize_algorithm_name(name), expected)
        self.assertIn("G_R_WMMSE_10", FULL_ALGORITHM_ORDER)
        self.assertEqual(get_style("WMMSE@100")["label"], "WMMSE (100 iters)")
        self.assertEqual(get_style("G-R-WMMSE@10")["label"], "G-R-WMMSE (10 iters)")

    def test_historical_labels_do_not_imply_paper_provenance(self):
        for name, expected in (("AS-DUGNN", "ADAPTIVE_UNFOLDING"),
                               ("TopK Association + AS-DUGNN", "ADAPTIVE_UNFOLDING"),
                               ("TopK Association + Sparse Unfolding", "ADAPTIVE_UNFOLDING"),
                               ("SKA-DU", "SKA_DU"),
                               ("DUSGNN", "SERVING_ONLY_UNFOLDING"),
                               ("DenseDUGNN", "DENSE_UNFOLDING")):
            with self.subTest(name=name):
                self.assertEqual(normalize_algorithm_name(name), expected)
        self.assertNotEqual(normalize_algorithm_name("AS-DUGNN"), normalize_algorithm_name("SKA-DU"))

    def test_csv_historical_new_alias_collision_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.csv"
            # Distinct provenance survives; same-family aliases cannot silently collide.
            path.write_text("AS-DUGNN,SKA-DU,DUSGNN,DenseDUGNN\n1,2,3,4\n", encoding="utf-8")
            result = load_results_csv(path)
            self.assertEqual(list(result.columns), ["ADAPTIVE_UNFOLDING", "SKA_DU", "SERVING_ONLY_UNFOLDING", "DENSE_UNFOLDING"])
            self.assertEqual(result.iloc[0].tolist(), [1, 2, 3, 4])
            for old, new in (("AS-DUGNN", "ADAPTIVE_UNFOLDING"),
                             ("SKA-DU", "SKA_DU"),
                             ("DUSGNN", "SERVING_ONLY_UNFOLDING"),
                             ("DenseDUGNN", "DENSE_UNFOLDING")):
                with self.subTest(old=old), self.assertRaises(ValueError):
                    path.write_text(f"{old},{new}\n1,2\n", encoding="utf-8")
                    load_results_csv(path)

    def test_distinct_columns_survive_normalization(self):
        frame = pd.DataFrame({"WMMSE@5": [5], "WMMSE@100": [100],
                              "G-R-WMMSE@10": [10], "G-R-WMMSE@100": [100]})
        result = normalize_algorithm_columns(frame)
        self.assertTrue(result.columns.is_unique)
        self.assertEqual(result.iloc[0].tolist(), [5, 100, 10, 100])


if __name__ == "__main__":
    unittest.main()
