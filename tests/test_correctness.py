"""Checks that can catch invalid scientific comparisons before a real-data run."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import faiss
import numpy as np

from common import load_query_factors, recommendation_metrics
from search import filter_results
from train import bpr_epoch


class CorrectnessTests(unittest.TestCase):
    def test_streamed_query_factors_match_saved_rows(self):
        values = np.arange(100100, dtype='float32').reshape(20020, 5)
        users = np.array([1, 8191, 8192, 16385, 20019])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'factors.npz'
            for save in [np.savez, np.savez_compressed]:
                save(path, user_factors=values)
                with patch('common.model_path', return_value=path):
                    actual = load_query_factors(17, users)
                np.testing.assert_array_equal(actual, values[users])

    def test_bpr_update_matches_finite_difference(self):
        # With two items, the one possible negative is deterministic.
        u = np.array([[0.2, -0.3]], dtype='float32')
        v = np.array([[0.4, 0.1], [-0.2, 0.5]], dtype='float32')
        lr, reg = 1e-3, 0.02
        old_u, old_v = u.copy(), v.copy()

        def objective(a, b):
            score = np.dot(a[0], b[0] - b[1])
            return np.logaddexp(0., -score) + reg / 2 * ((a * a).sum() + (b * b).sum())

        eps = 1e-4
        gu, gv = np.zeros_like(u), np.zeros_like(v)
        for arr, grad in [(old_u, gu), (old_v, gv)]:
            for idx in np.ndindex(arr.shape):
                original = arr[idx]
                arr[idx] = original + eps
                high = objective(old_u, old_v)
                arr[idx] = original - eps
                low = objective(old_u, old_v)
                arr[idx] = original
                grad[idx] = (high - low) / (2 * eps)
        bpr_epoch(u, v, np.array([0], dtype='int32'), np.array([0], dtype='int32'),
                  np.array([0, 1], dtype='int32'), np.array([0], dtype='int32'), lr, reg, 17)
        np.testing.assert_allclose(u, old_u - lr * gu, atol=2e-6)
        np.testing.assert_allclose(v, old_v - lr * gv, atol=2e-6)
        self.assertLess(objective(u, v), objective(old_u, old_v))

    def test_filter_removes_missing_ineligible_and_seen_ids(self):
        ids = np.array([4, -1, 3, 2, 1, 0])
        mask = np.array([True, False, True, True, True])
        actual = filter_results(ids, mask, np.array([3]), 3)
        np.testing.assert_array_equal(actual, [4, 2, 0])

    def test_ndcg_denominator_and_empty_truth(self):
        self.assertIsNone(recommendation_metrics([1, 2], []))
        m = recommendation_metrics([8, 1], [1], 10)
        self.assertAlmostEqual(m['ndcg'], 1 / np.log2(3))
        self.assertEqual(m['recall'], 1.)

    def test_faiss_inner_product_and_full_probe_ivf(self):
        faiss.omp_set_num_threads(1)
        rng = np.random.default_rng(11)
        x = rng.normal(size=(1000, 16)).astype('float32')
        q = rng.normal(size=(7, 16)).astype('float32')
        exact = faiss.IndexFlatIP(16)
        exact.add(x)
        _, ids = exact.search(q, 10)
        expected = np.argsort(-(q @ x.T), axis=1)[:, :10]
        np.testing.assert_array_equal(ids, expected)
        ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(16), 16, 8, faiss.METRIC_INNER_PRODUCT)
        ivf.train(x)
        ivf.add(x)
        ivf.nprobe = 8
        _, approximate = ivf.search(q, 10)
        np.testing.assert_array_equal(ids, approximate)


if __name__ == '__main__':
    unittest.main()
