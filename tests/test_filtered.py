"""Checks for the filter-aware search before it runs on real data."""
import unittest

import faiss
import numpy as np

from benchmark_filtered import choose_planner
from search import bitmap_selector, search_parameters


class FilterAwareTests(unittest.TestCase):
    def setUp(self):
        faiss.omp_set_num_threads(1)
        rng = np.random.default_rng(7)
        self.x = rng.normal(size=(2000, 16)).astype('float32')
        self.q = rng.normal(size=(5, 16)).astype('float32')
        self.mask = rng.random(2000) < 0.05
        self.mask[[0, 7, 8, 1999]] = [True, False, True, True]  # bit order and the last byte
        scores = self.q @ self.x.T
        scores[:, ~self.mask] = -np.inf
        self.expected = np.argsort(-scores, axis=1)[:, :10]

    def test_bitmap_bit_order(self):
        selector, bits = bitmap_selector(self.mask)
        self.assertEqual([selector.is_member(i) for i in range(len(self.mask))], self.mask.tolist())

    def test_exact_selector_matches_numpy(self):
        index = faiss.IndexFlatIP(16)
        index.add(self.x)
        selector, bits = bitmap_selector(self.mask)
        _, ids = index.search(self.q, 10, params=search_parameters('exact_selector', 0, selector))
        np.testing.assert_array_equal(ids, self.expected)

    def test_ivf_selector_with_all_lists_is_exact(self):
        ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(16), 16, 16, faiss.METRIC_INNER_PRODUCT)
        ivf.train(self.x)
        ivf.add(self.x)
        selector, bits = bitmap_selector(self.mask)
        _, ids = ivf.search(self.q, 10, params=search_parameters('ivf_filtered', 16, selector))
        np.testing.assert_array_equal(ids, self.expected)

    def test_hnsw_selector_returns_only_eligible_items(self):
        hnsw = faiss.IndexHNSWFlat(16, 16, faiss.METRIC_INNER_PRODUCT)
        hnsw.add(self.x)
        selector, bits = bitmap_selector(self.mask)
        _, ids = hnsw.search(self.q, 10, params=search_parameters('hnsw_filtered', 256, selector))
        self.assertTrue(np.all(ids >= 0), 'filtered HNSW should fill k when enough items are eligible')
        self.assertTrue(self.mask[ids].all())
        recall = np.mean([len(np.intersect1d(a, b)) / 10 for a, b in zip(ids, self.expected)])
        self.assertGreater(recall, 0.8)

    def test_planner_prefers_exact_when_index_fails(self):
        descriptions = [{'name': 'wide', 'actual_fraction': 1.0}, {'name': 'narrow', 'actual_fraction': 0.01}]
        summaries = [{'filter': 'wide', 'method': 'exact_prefilter', 'latency_median_ms': 0.6},
                     {'filter': 'narrow', 'method': 'exact_prefilter', 'latency_median_ms': 0.1}]
        selections = [{'filter': 'wide', 'method': 'hnsw_filtered', 'validation_feasible': True,
                       'validation_latency_median_ms': 0.2},
                      {'filter': 'narrow', 'method': 'hnsw_filtered', 'validation_feasible': False,
                       'validation_latency_median_ms': 0.05}]
        chosen = choose_planner(summaries, descriptions, selections)['chosen']
        self.assertEqual(chosen['s_min'], 1.0)
        self.assertEqual(chosen['routing'], {'wide': 'hnsw_filtered', 'narrow': 'exact_prefilter'})


if __name__ == '__main__':
    unittest.main()