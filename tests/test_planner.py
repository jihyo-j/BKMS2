"""Checks for the statistics-based planner before it runs on real data."""
import math
import unittest

import numpy as np

from plan_before_search import (analyze, cdf_le, cdf_lt, estimate_price, estimate_category,
                                thresholds, route, q_error, clean)


class PlannerStatisticsTests(unittest.TestCase):
    def test_histogram_cdf_is_linear_inside_a_bucket(self):
        bounds = np.array([0., 10., 20., 40.])
        self.assertAlmostEqual(cdf_le(bounds, 5.), 1 / 6)
        self.assertAlmostEqual(cdf_le(bounds, 30.), (2 + .5) / 3)
        self.assertEqual(cdf_lt(bounds, -1.), 0.)
        self.assertEqual(cdf_le(bounds, 40.), 1.)

    def test_full_sample_estimates_a_uniform_range_closely(self):
        prices = np.random.default_rng(1).uniform(0, 100, 30000).astype('float32')
        stats = analyze(prices, [[] for _ in prices], 100, 0)
        actual = float(((prices >= 20) & (prices <= 30)).mean())
        self.assertLess(abs(estimate_price(stats, 20, 30) - actual), 0.005)

    def test_most_common_values_carry_tied_prices(self):
        rng = np.random.default_rng(2)
        prices = rng.uniform(1, 100, 20000).astype('float32')
        prices[:4000] = 19.99  # a fifth of the catalog shares one price
        stats = analyze(prices, [[] for _ in prices], 100, 0)
        self.assertIn(np.float32(19.99), stats['mcv_values'].astype('float32'))
        actual = float(((prices >= np.float32(19.99)) & (prices <= np.float32(19.99))).mean())
        self.assertAlmostEqual(estimate_price(stats, float(np.float32(19.99)), float(np.float32(19.99))), actual, places=2)

    def test_full_catalog_estimate_is_exactly_one(self):
        prices = np.random.default_rng(3).lognormal(3, 1, 5000).astype('float32')
        prices[:300] = 29.99
        stats = analyze(prices, [[] for _ in prices], 10, 4)
        self.assertEqual(clean(estimate_price(stats, float(prices.min()), float(prices.max()))), 1.0)

    def test_category_frequency_and_unknown_category(self):
        cats = [['A'] if i % 4 == 0 else ['B'] for i in range(4000)]
        stats = analyze(np.ones(4000, dtype='float32'), cats, 10, 0)
        self.assertAlmostEqual(estimate_category(stats, 'A'), .25, delta=.03)
        self.assertLessEqual(estimate_category(stats, 'missing'), .005)

    def test_margin_threshold_sits_in_the_gap(self):
        shares = {'wide': 1.0, 'half': 0.5, 'cat3': 0.2846, 'narrow': 0.01}
        frozen = {'planner': {'chosen': {'s_min': 0.5, 'routing': {
            'wide': 'hnsw_filtered', 'half': 'hnsw_filtered', 'cat3': 'exact_prefilter', 'narrow': 'exact_prefilter'}}}}
        t = thresholds(frozen, shares)
        self.assertAlmostEqual(t['margin'], math.sqrt(0.5 * 0.2846))
        self.assertAlmostEqual(t['q_error_tolerance'], math.sqrt(0.5 / 0.2846))
        for name, share in shares.items():  # same validation routing under both rules
            self.assertEqual(route(share, t['margin']), route(share, t['frozen']))
        self.assertEqual(route(0.4999, t['frozen']), 'exact_prefilter')  # the frozen rule sits on a data point
        self.assertEqual(route(0.4999, t['margin']), 'hnsw_filtered')

    def test_never_index_threshold(self):
        frozen = {'planner': {'chosen': {'s_min': None, 'routing': {'a': 'exact_prefilter'}}}}
        t = thresholds(frozen, {'a': 1.0})
        self.assertIsNone(t['margin'])
        self.assertEqual(route(1.0, t['margin']), 'exact_prefilter')

    def test_q_error_is_symmetric_and_finite_for_empty_sets(self):
        self.assertAlmostEqual(q_error(0.02, 0.01, 1000), 21 / 11)
        self.assertAlmostEqual(q_error(0.01, 0.02, 1000), 21 / 11)
        self.assertTrue(np.isfinite(q_error(0.01, 0.0, 1000)))


if __name__ == '__main__':
    unittest.main()