"""In-memory unit tests for the R3 per-user rate summaries."""

import unittest

import numpy as np
import pandas as pd

from cf_mimo.evaluation.r3_rates import (
    AUDIT_COLUMNS,
    K10_METHODS,
    K10_STATS_COLUMNS,
    K30_METHODS,
    K30_STATS_COLUMNS,
    N_SAMPLES,
    RAW_COLUMNS,
    REQUIRED_METHODS,
    WSR_ATOL,
    WSR_RTOL,
    summarize,
)


def _wsr(rates, alpha):
    """Reference WSR using the protocol's sum(alpha * rate)."""
    return {name: (alpha * rate).sum(axis=1) for name, rate in rates.items()}


def _base(k, seed=0):
    """Synthetic protocol-shaped rates, weights and an in-tolerance reference."""
    rng = np.random.default_rng(seed)
    methods = REQUIRED_METHODS[k]
    alpha = rng.uniform(0.25, 2.0, size=(N_SAMPLES, k))
    rates = {name: rng.uniform(0.0, 9.0, size=(N_SAMPLES, k)) for name in methods}
    return rates, alpha, _wsr(rates, alpha)


def _copy_rates(rates):
    return {name: value.copy() for name, value in rates.items()}


class ProtocolTests(unittest.TestCase):
    def test_required_methods_and_tolerance_are_fixed(self):
        self.assertEqual(
            K10_METHODS, ("WMMSE", "G-R-WMMSE", "SKA-DU", "DeepFP", "Bipartite-GAT")
        )
        self.assertEqual(K30_METHODS, ("WMMSE", "SKA-DU"))
        self.assertEqual(REQUIRED_METHODS[10], K10_METHODS)
        self.assertEqual(REQUIRED_METHODS[30], K30_METHODS)
        self.assertEqual(N_SAMPLES, 1000)
        self.assertEqual(WSR_ATOL, 0.01)
        self.assertEqual(WSR_RTOL, 0.0)


class ValidationTests(unittest.TestCase):
    def test_k_is_restricted_to_10_and_30(self):
        rates, alpha, reference = _base(10)
        for bad_k in (20, 5, 40, None, "10", True, 30.5):
            with self.subTest(k=bad_k), self.assertRaises(ValueError):
                summarize(rates, alpha, reference, bad_k)

    def test_methods_must_match_the_k_specific_protocol(self):
        rates, alpha, reference = _base(10)
        missing = _copy_rates(rates)
        del missing["DeepFP"]
        with self.assertRaises(ValueError):
            summarize(missing, alpha, reference, 10)
        extra = _copy_rates(rates)
        extra["MRT"] = extra["WMMSE"].copy()
        with self.assertRaises(ValueError):
            summarize(extra, alpha, reference, 10)
        # K=10 rates cannot stand in for K=30 (three extra algorithms).
        with self.assertRaises(ValueError):
            summarize(rates, alpha, reference, 30)
        rates30, alpha30, reference30 = _base(30)
        missing30 = _copy_rates(rates30)
        del missing30["SKA-DU"]
        with self.assertRaises(ValueError):
            summarize(missing30, alpha30, reference30, 30)

    def test_reference_keys_must_match_rates(self):
        rates, alpha, reference = _base(10)
        missing = dict(reference)
        del missing["DeepFP"]
        with self.assertRaises(ValueError):
            summarize(rates, alpha, missing, 10)
        extra = dict(reference)
        extra["MRT"] = reference["WMMSE"].copy()
        with self.assertRaises(ValueError):
            summarize(rates, alpha, extra, 10)

    def test_containers_must_be_mappings_with_string_keys(self):
        rates, alpha, reference = _base(10)
        with self.assertRaises(ValueError):
            summarize([rates[name] for name in K10_METHODS], alpha, reference, 10)
        with self.assertRaises(ValueError):
            summarize(rates, alpha, [reference[name] for name in K10_METHODS], 10)
        bad_rates = _copy_rates(rates)
        bad_rates[7] = bad_rates.pop("DeepFP")
        with self.assertRaises(ValueError):
            summarize(bad_rates, alpha, reference, 10)
        bad_reference = dict(reference)
        bad_reference[7] = bad_reference.pop("DeepFP")
        with self.assertRaises(ValueError):
            summarize(rates, alpha, bad_reference, 10)

    def test_rate_alpha_and_reference_shapes_are_checked(self):
        rates, alpha, reference = _base(10)
        for bad_rate in (
            np.zeros((N_SAMPLES - 1, 10)),
            np.zeros((N_SAMPLES, 9)),
            np.zeros(N_SAMPLES),
            np.zeros((N_SAMPLES, 10, 1)),
        ):
            broken = _copy_rates(rates)
            broken["SKA-DU"] = bad_rate
            with self.subTest(rate_shape=bad_rate.shape), self.assertRaises(ValueError):
                summarize(broken, alpha, reference, 10)
        for bad_alpha in (
            np.zeros((N_SAMPLES, 9)),
            np.zeros(N_SAMPLES),
            np.zeros((N_SAMPLES, 10, 1)),
        ):
            with self.subTest(alpha_shape=bad_alpha.shape), self.assertRaises(ValueError):
                summarize(rates, bad_alpha, reference, 10)
        for bad_reference in (np.zeros(N_SAMPLES - 1), np.zeros((N_SAMPLES, 1))):
            broken = dict(reference)
            broken["WMMSE"] = bad_reference
            with self.subTest(
                reference_shape=bad_reference.shape
            ), self.assertRaises(ValueError):
                summarize(rates, alpha, broken, 10)

    def test_non_finite_values_are_rejected(self):
        rates, alpha, reference = _base(10)
        for value in (np.nan, np.inf, -np.inf):
            broken = _copy_rates(rates)
            broken["WMMSE"][0, 0] = value
            with self.subTest(rate=value), self.assertRaises(ValueError):
                summarize(broken, alpha, reference, 10)
            broken_alpha = alpha.copy()
            broken_alpha[0, 0] = value
            with self.subTest(alpha=value), self.assertRaises(ValueError):
                summarize(rates, broken_alpha, reference, 10)
            broken_reference = dict(reference)
            broken_reference["WMMSE"] = reference["WMMSE"].copy()
            broken_reference["WMMSE"][0] = value
            with self.subTest(reference=value), self.assertRaises(ValueError):
                summarize(rates, alpha, broken_reference, 10)

    def test_negative_values_are_rejected(self):
        rates, alpha, reference = _base(10)
        broken = _copy_rates(rates)
        broken["WMMSE"][0, 0] = -0.1
        with self.assertRaises(ValueError):
            summarize(broken, alpha, reference, 10)
        broken_alpha = alpha.copy()
        broken_alpha[0, 0] = -0.1
        with self.assertRaises(ValueError):
            summarize(rates, broken_alpha, reference, 10)
        broken_reference = dict(reference)
        broken_reference["WMMSE"] = reference["WMMSE"].copy()
        broken_reference["WMMSE"][0] = -0.1
        with self.assertRaises(ValueError):
            summarize(rates, alpha, broken_reference, 10)

    def test_wsr_mismatch_is_rejected(self):
        rates, alpha, reference = _base(10)
        for delta in (0.0105, -0.0105, 0.02, -1.0):
            broken = dict(reference)
            broken["WMMSE"] = reference["WMMSE"].copy()
            broken["WMMSE"][0] += delta
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                summarize(rates, alpha, broken, 10)

    def test_inputs_are_not_mutated(self):
        rates, alpha, reference = _base(10)
        alpha_before = alpha.copy()
        rates_before = _copy_rates(rates)
        reference_before = {name: value.copy() for name, value in reference.items()}
        summarize(rates, alpha, reference, 10)
        np.testing.assert_array_equal(alpha, alpha_before)
        for name in K10_METHODS:
            np.testing.assert_array_equal(rates[name], rates_before[name])
            np.testing.assert_array_equal(reference[name], reference_before[name])


class SchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rates10, cls.alpha10, cls.reference10 = _base(10, seed=11)
        cls.raw10, cls.stats10, cls.audit10 = summarize(
            cls.rates10, cls.alpha10, cls.reference10, 10
        )
        cls.rates30, cls.alpha30, cls.reference30 = _base(30, seed=12)
        cls.raw30, cls.stats30, cls.audit30 = summarize(
            cls.rates30, cls.alpha30, cls.reference30, 30
        )

    def test_algorithm_order_follows_protocol_not_dict_order(self):
        rates, alpha, reference = _base(10, seed=13)
        shuffled = {name: rates[name] for name in reversed(K10_METHODS)}
        raw, stats, audit = summarize(shuffled, alpha, reference, 10)
        expected = list(K10_METHODS)
        self.assertEqual(raw["algorithm"].drop_duplicates().tolist(), expected)
        self.assertEqual(stats["algorithm"].tolist(), expected)
        self.assertEqual(audit["algorithm"].tolist(), expected)

    def test_outputs_are_dataframes_with_k(self):
        for k, frames in (
            (10, (self.raw10, self.stats10, self.audit10)),
            (30, (self.raw30, self.stats30, self.audit30)),
        ):
            for frame in frames:
                with self.subTest(k=k):
                    self.assertIsInstance(frame, pd.DataFrame)
                    self.assertIn("K", frame.columns)
                    self.assertTrue(frame["K"].eq(k).all())

    def test_raw_k10_layout(self):
        raw = self.raw10
        self.assertEqual(tuple(raw.columns), RAW_COLUMNS)
        self.assertEqual(len(raw), N_SAMPLES * 10 * len(K10_METHODS))
        self.assertEqual(raw["algorithm"].drop_duplicates().tolist(), list(K10_METHODS))
        np.testing.assert_array_equal(raw["map_idx"], raw["sample_id"] // 10)
        np.testing.assert_array_equal(raw["fade_idx"], raw["sample_id"] % 10)
        self.assertEqual((raw["sample_id"].min(), raw["sample_id"].max()), (0, 999))
        self.assertEqual((raw["user_id"].min(), raw["user_id"].max()), (0, 9))
        self.assertTrue(raw["quintile"].between(1, 5).all())
        expected_samples = np.repeat(np.arange(N_SAMPLES), 10)
        expected_users = np.tile(np.arange(10), N_SAMPLES)
        for name in K10_METHODS:
            block = raw[raw["algorithm"] == name]
            self.assertEqual(len(block), N_SAMPLES * 10)
            np.testing.assert_array_equal(block["sample_id"].to_numpy(), expected_samples)
            np.testing.assert_array_equal(block["user_id"].to_numpy(), expected_users)
            np.testing.assert_array_equal(
                block["alpha"].to_numpy(), self.alpha10.reshape(-1)
            )
            np.testing.assert_array_equal(
                block["rate"].to_numpy(), self.rates10[name].reshape(-1)
            )
        counts = raw.groupby(["algorithm", "sample_id"])["quintile"].value_counts()
        self.assertTrue((counts == 2).all())

    def test_raw_k30_layout(self):
        raw = self.raw30
        self.assertEqual(tuple(raw.columns), RAW_COLUMNS)
        self.assertEqual(len(raw), N_SAMPLES * 30 * len(K30_METHODS))
        self.assertEqual(raw["algorithm"].drop_duplicates().tolist(), list(K30_METHODS))
        self.assertEqual((raw["user_id"].min(), raw["user_id"].max()), (0, 29))
        expected_samples = np.repeat(np.arange(N_SAMPLES), 30)
        expected_users = np.tile(np.arange(30), N_SAMPLES)
        for name in K30_METHODS:
            block = raw[raw["algorithm"] == name]
            self.assertEqual(len(block), N_SAMPLES * 30)
            np.testing.assert_array_equal(block["sample_id"].to_numpy(), expected_samples)
            np.testing.assert_array_equal(block["user_id"].to_numpy(), expected_users)
            np.testing.assert_array_equal(
                block["rate"].to_numpy(), self.rates30[name].reshape(-1)
            )
        counts = raw.groupby(["algorithm", "sample_id"])["quintile"].value_counts()
        self.assertTrue((counts == 6).all())

    def test_k10_stats_layout_and_percentiles(self):
        stats = self.stats10
        self.assertEqual(tuple(stats.columns), K10_STATS_COLUMNS)
        self.assertEqual(len(stats), len(K10_METHODS))
        self.assertEqual(stats["algorithm"].tolist(), list(K10_METHODS))
        for row in stats.itertuples():
            values = self.rates10[row.algorithm].reshape(-1)
            expected = np.quantile(values, [0.05, 0.10, 0.50], method="linear")
            self.assertEqual(row.n, values.size)
            np.testing.assert_allclose(
                [row.p05, row.p10, row.p50], expected, rtol=0.0, atol=0.0
            )

    def test_k30_stats_layout_means_and_retention(self):
        stats = self.stats30
        self.assertEqual(tuple(stats.columns), K30_STATS_COLUMNS)
        self.assertEqual(stats["quintile"].tolist(), [1, 2, 3, 4, 5])
        self.assertTrue(stats["n"].eq(6000).all())
        order = np.argsort(self.alpha30, axis=1, kind="stable")
        quintile = np.argsort(order, axis=1) // 6 + 1
        for row in stats.itertuples():
            mask = quintile == row.quintile
            wmmse = self.rates30["WMMSE"][mask]
            ska = self.rates30["SKA-DU"][mask]
            self.assertAlmostEqual(row.wmmse_mean, wmmse.mean(), places=12)
            self.assertAlmostEqual(row.ska_mean, ska.mean(), places=12)
            self.assertAlmostEqual(
                row.retention_pct, 100.0 * ska.mean() / wmmse.mean(), places=12
            )

    def test_audit_layout_and_zero_error(self):
        for k, audit, methods in (
            (10, self.audit10, K10_METHODS),
            (30, self.audit30, K30_METHODS),
        ):
            self.assertEqual(tuple(audit.columns), AUDIT_COLUMNS)
            self.assertEqual(audit["algorithm"].tolist(), list(methods))
            np.testing.assert_allclose(audit["max_wsr_error"], 0.0, atol=1e-12)
            np.testing.assert_allclose(audit["mean_abs_wsr_error"], 0.0, atol=1e-12)


class QuintileTests(unittest.TestCase):
    def test_k10_quintiles_are_alpha_ascending_and_stable(self):
        pattern = np.array([4.0, 1.0, 1.0, 1.0, 2.0, 2.0, 5.0, 5.0, 6.0, 6.0])
        alpha = np.tile(pattern, (N_SAMPLES, 1))
        rates = {name: np.ones((N_SAMPLES, 10)) for name in K10_METHODS}
        reference = _wsr(rates, alpha)
        raw, _, _ = summarize(rates, alpha, reference, 10)
        block = raw[(raw["algorithm"] == "WMMSE") & (raw["sample_id"] == 0)]
        actual = dict(zip(block["user_id"].to_numpy(), block["quintile"].to_numpy()))
        # Stable ascending order: users 1,2,3 (alpha 1), 4,5 (2), 0 (4),
        # 6,7 (5), 8,9 (6); two users per quintile.
        expected = {1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 0: 3, 6: 4, 7: 4, 8: 5, 9: 5}
        self.assertEqual(actual, expected)
        np.testing.assert_array_equal(block["alpha"].to_numpy(), pattern)
        counts = raw.groupby(["algorithm", "sample_id"])["quintile"].value_counts()
        self.assertTrue((counts == 2).all())

    def test_k30_quintiles_hold_six_users_and_stats_have_6000_each(self):
        alpha = np.tile(np.arange(1.0, 31.0), (N_SAMPLES, 1))
        rates = {name: np.ones((N_SAMPLES, 30)) for name in K30_METHODS}
        reference = _wsr(rates, alpha)
        raw, stats, _ = summarize(rates, alpha, reference, 30)
        block = raw[(raw["algorithm"] == "WMMSE") & (raw["sample_id"] == 0)]
        actual = dict(zip(block["user_id"].to_numpy(), block["quintile"].to_numpy()))
        self.assertEqual(actual, {user: user // 6 + 1 for user in range(30)})
        counts = raw.groupby(["algorithm", "sample_id"])["quintile"].value_counts()
        self.assertTrue((counts == 6).all())
        self.assertTrue(stats["n"].eq(6000).all())


class StatisticsTests(unittest.TestCase):
    def test_k10_percentiles_are_linear_and_keep_zero_rates(self):
        alpha = np.tile(np.linspace(0.5, 1.5, 10), (N_SAMPLES, 1))
        rates = {name: np.zeros((N_SAMPLES, 10)) for name in K10_METHODS}
        rates["WMMSE"] = np.zeros((N_SAMPLES, 10))
        rates["WMMSE"][:, -1] = 1.0  # 9,000 exact zeros and 1,000 ones
        rates["DeepFP"] = np.arange(N_SAMPLES * 10, dtype=float).reshape(N_SAMPLES, 10)
        rates["SKA-DU"] = np.full((N_SAMPLES, 10), 4.0)
        reference = _wsr(rates, alpha)
        _, stats, _ = summarize(rates, alpha, reference, 10)
        table = stats.set_index("algorithm")
        self.assertEqual(table.loc["WMMSE", "n"], 10_000)
        self.assertEqual(
            [table.loc["WMMSE", column] for column in ("p05", "p10", "p50")],
            [0.0, 0.0, 0.0],
        )
        self.assertAlmostEqual(table.loc["DeepFP", "p05"], 499.95, places=9)
        self.assertAlmostEqual(table.loc["DeepFP", "p10"], 999.9, places=9)
        self.assertAlmostEqual(table.loc["DeepFP", "p50"], 4999.5, places=9)
        self.assertEqual(table.loc["SKA-DU", "p50"], 4.0)

    def test_k30_means_and_retention(self):
        alpha = np.tile(np.arange(1.0, 31.0), (N_SAMPLES, 1))
        users = np.arange(1.0, 31.0)
        wmmse = np.tile(users, (N_SAMPLES, 1))
        ska = 2.0 * wmmse
        rates = {"WMMSE": wmmse, "SKA-DU": ska}
        reference = _wsr(rates, alpha)
        _, stats, _ = summarize(rates, alpha, reference, 30)
        for row in stats.itertuples():
            expected_wmmse = 6.0 * row.quintile - 2.5
            self.assertEqual(row.n, 6000)
            self.assertAlmostEqual(row.wmmse_mean, expected_wmmse, places=12)
            self.assertAlmostEqual(row.ska_mean, 2.0 * expected_wmmse, places=12)
            self.assertAlmostEqual(row.retention_pct, 200.0, places=12)

    def test_k30_retention_is_a_ratio_of_means_not_mean_of_ratios(self):
        alpha = np.tile(np.arange(1.0, 31.0), (N_SAMPLES, 1))
        wmmse = np.full((N_SAMPLES, 30), 5.0)
        ska = np.full((N_SAMPLES, 30), 5.0)
        even = (np.arange(N_SAMPLES) % 2 == 0)[:, None]
        wmmse[:, :6] = np.where(even, 1.0, 9.0)
        ska[:, :6] = np.where(even, 9.0, 1.0)
        rates = {"WMMSE": wmmse, "SKA-DU": ska}
        reference = _wsr(rates, alpha)
        _, stats, _ = summarize(rates, alpha, reference, 30)
        first = stats[stats["quintile"] == 1].iloc[0]
        self.assertAlmostEqual(first["retention_pct"], 100.0, places=12)
        per_sample = ska[:, :6].mean(axis=1) / wmmse[:, :6].mean(axis=1)
        mean_of_ratios = 100.0 * per_sample.mean()
        self.assertAlmostEqual(mean_of_ratios, 100.0 * (9.0 + 1.0 / 9.0) / 2.0, places=9)
        self.assertNotAlmostEqual(first["retention_pct"], mean_of_ratios, places=3)


class AuditTests(unittest.TestCase):
    def test_audit_reports_absolute_errors_per_algorithm(self):
        rates, alpha, reference = _base(10, seed=5)
        perturbed = {name: value.copy() for name, value in reference.items()}
        perturbed["WMMSE"][3] += 0.008
        perturbed["DeepFP"][4] -= 0.006
        _, _, audit = summarize(rates, alpha, perturbed, 10)
        table = audit.set_index("algorithm")
        self.assertAlmostEqual(table.loc["WMMSE", "max_wsr_error"], 0.008, places=9)
        self.assertAlmostEqual(
            table.loc["WMMSE", "mean_abs_wsr_error"], 0.008 / N_SAMPLES, places=12
        )
        self.assertAlmostEqual(table.loc["DeepFP", "max_wsr_error"], 0.006, places=9)
        self.assertAlmostEqual(
            table.loc["DeepFP", "mean_abs_wsr_error"], 0.006 / N_SAMPLES, places=12
        )
        for name in ("G-R-WMMSE", "SKA-DU", "Bipartite-GAT"):
            self.assertAlmostEqual(table.loc[name, "max_wsr_error"], 0.0, places=12)

    def test_tolerance_is_absolute_with_zero_relative_term(self):
        rates, alpha, reference = _base(10, seed=6)
        wsr = (alpha * rates["WMMSE"]).sum(axis=1)
        self.assertGreater(wsr[0], 50.0)
        # atol=0.01 with a default rtol=1e-5 would accept this delta.
        self.assertTrue(np.isclose(wsr[0] + 0.0105, wsr[0], atol=0.01, rtol=1e-5))
        accepted = {name: value.copy() for name, value in reference.items()}
        accepted["WMMSE"][0] += 0.009
        _, _, audit = summarize(rates, alpha, accepted, 10)
        self.assertAlmostEqual(
            audit.set_index("algorithm").loc["WMMSE", "max_wsr_error"], 0.009, places=9
        )
        rejected = {name: value.copy() for name, value in reference.items()}
        rejected["WMMSE"][0] += 0.0105
        with self.assertRaises(ValueError):
            summarize(rates, alpha, rejected, 10)


if __name__ == "__main__":
    unittest.main()
