import unittest

import numpy as np
import pandas as pd

from scripts.evaluate.review_paired import interval, pairs


class ReviewPairedTest(unittest.TestCase):
    def setUp(self):
        ids = np.arange(20)
        self.left = pd.DataFrame(dict(sample_id=ids, map_idx=ids // 10,
                                      fade_idx=ids % 10, wsr=ids + 2.))
        self.right = self.left.assign(wsr=ids.astype(float))

    def test_pair_by_identity_and_constant_interval(self):
        data = pairs(self.left, self.right.iloc[::-1], 2)
        np.testing.assert_array_equal(data.delta, np.full(20, 2.))
        np.testing.assert_array_equal(interval(data.delta.to_numpy(), draws=1003), [2., 2.])

    def test_damaged_pairs_rejected(self):
        for broken in [self.right.iloc[:-1], self.right.assign(fade_idx=0),
                       self.right.assign(wsr=np.nan), pd.concat([self.right, self.right])]:
            with self.assertRaises((AssertionError, ValueError)):
                pairs(self.left, broken, 2)

    def test_cluster_interval_uses_map_means(self):
        data = pairs(self.left.assign(wsr=self.left.wsr + self.left.map_idx), self.right, 2)
        by_map = data.groupby("map_idx").delta.mean().to_numpy()
        np.testing.assert_array_equal(interval(by_map, draws=1000), [2., 3.])
