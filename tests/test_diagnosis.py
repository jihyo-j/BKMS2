"""Checks for the 1% diagnosis before it runs on real data."""
import unittest

import faiss
import numpy as np
from scipy.sparse import csr_matrix

from common import CONFIG
from diagnose_one_percent import level0_adjacency, restricted_graph, depth_rows


class DiagnosisTests(unittest.TestCase):
    def test_level0_lists_respect_the_hnsw_width(self):
        faiss.omp_set_num_threads(1)
        x = np.random.default_rng(3).normal(size=(3000, 8)).astype('float32')
        index = faiss.IndexHNSWFlat(8, 8, faiss.METRIC_INNER_PRODUCT)
        index.add(x)
        graph = level0_adjacency(index)
        degree = np.diff(graph.indptr)
        self.assertEqual(graph.shape, (3000, 3000))
        self.assertTrue(np.all(degree <= 16) and np.all(degree >= 1))  # level 0 holds 2M = 16 slots
        self.assertEqual(int(graph.diagonal().sum()), 0)
        self.assertEqual(restricted_graph(graph, np.ones(3000, dtype=bool))['components'], 1)

    def test_restricted_graph_counts_pieces(self):
        edges = [(0, 1), (1, 0), (2, 3), (4, 0)]
        rows, cols = zip(*edges)
        graph = csr_matrix((np.ones(len(edges), dtype='int8'), (rows, cols)), shape=(5, 5))
        out = restricted_graph(graph, np.array([True, True, True, False, False]))
        self.assertEqual(out['components'], 2)  # {0, 1} and {2}
        self.assertAlmostEqual(out['share_without_eligible_neighbor'], 1 / 3)
        self.assertAlmostEqual(out['largest_component_share'], 2 / 3)

    def test_depth_matches_brute_force(self):
        rng = np.random.default_rng(4)
        vectors = rng.normal(size=(500, 4)).astype('float32')
        query = rng.normal(size=(1, 4)).astype('float32')
        mask = rng.random(500) < 0.1
        seen = np.array([int(np.argmax(vectors @ query[0]))])
        row = depth_rows(0, vectors, query, [seen], [mask], [{'name': 'f', 'family': 'price',
                         'target_fraction': .1, 'actual_fraction': float(mask.mean())}], [7])[0]
        scores = vectors @ query[0]
        order = [i for i in np.argsort(-scores) if i not in set(seen)]
        eligible_positions = [p + 1 for p, i in enumerate(order) if mask[i]]
        self.assertEqual(row['depth_first'], eligible_positions[0])
        self.assertEqual(row['depth_tenth'], eligible_positions[CONFIG['k'] - 1])


if __name__ == '__main__':
    unittest.main()