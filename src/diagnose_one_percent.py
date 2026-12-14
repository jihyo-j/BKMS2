"""Why filtered HNSW misses at the 1% target: how deep the eligible top ten sit, and how much work finds them.

The filter-aware stage left one result open: filtered HNSW returns ten items at 1%, but recall
stays near 79%. This script measures three things on the test users without changing any frozen setting.

  depth   For every test user and filter, the rank of the eligible top ten in the user's global
          ranking (all unseen catalog items, exact scores). A search that never looks this deep
          cannot return them. If eligibility were unrelated to score, the tenth eligible item
          would sit near rank k / share; `inflation` is the measured depth over that value.
  work    Filtered HNSW for efSearch beyond the filter-aware grid, with recall, underfill, time
          and the number of distance computations (FAISS hnsw_stats.ndis) per query. The exact
          prefilter of the same run computes one distance per eligible item.
  graph   The level-0 HNSW graph restricted to eligible items: how many eligible neighbors an
          eligible item has, and how many pieces the restricted graph falls into. FAISS does
          not need this graph to be connected, because its filtered search also walks through
          ineligible items; the numbers show how a predicate-restricted walk (as in ACORN)
          would fare.

Run the benchmark and filtered stages first; this step loads the HNSW indexes they saved.
"""
import argparse

import faiss
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

from common import CONFIG, PROCESSED, RESULTS, load_config, read_json, write_csv, write_json
from search import (bitmap_selector, check_returned, exact_index, filter_results, load_item_vectors, load_queries,
                    load_saved_index, search_parameters, split_users, time_queries)

DIAG = load_config('diagnosis')


def level0_adjacency(index):
    """Directed level-0 neighbor lists of a FAISS HNSW index as a sparse matrix."""
    hnsw, n = index.hnsw, index.ntotal
    offsets = faiss.vector_to_array(hnsw.offsets).astype('int64')
    neighbors = faiss.vector_to_array(hnsw.neighbors)
    cum = faiss.vector_to_array(hnsw.cum_nneighbor_per_level).astype('int64')
    width = int(cum[1] - cum[0])
    slots = offsets[:n, None] + cum[0] + np.arange(width)[None, :]
    cols = neighbors[slots].ravel()
    rows = np.repeat(np.arange(n), width)
    keep = cols >= 0
    return csr_matrix((np.ones(int(keep.sum()), dtype='int8'), (rows[keep], cols[keep])), shape=(n, n))


def restricted_graph(adjacency, mask):
    eligible = np.flatnonzero(mask)
    sub = adjacency[eligible][:, eligible]
    out_degree = np.diff(sub.indptr)
    pieces, labels = connected_components(sub, directed=True, connection='weak')
    largest = np.bincount(labels).max() if len(labels) else 0
    return {'eligible_items': len(eligible),
            'mean_eligible_neighbors': float(out_degree.mean()),
            'share_without_eligible_neighbor': float(np.mean(out_degree == 0)),
            'components': int(pieces), 'largest_component_share': float(largest / max(1, len(eligible)))}


def depth_rows(seed, vectors, queries, seen_lists, masks, descriptions, users):
    k = CONFIG['k']
    rows = []
    for j, user in enumerate(users):
        scores = vectors @ queries[j]
        scores[seen_lists[j]] = -np.inf
        for mask, desc in zip(masks, descriptions):
            eligible = scores[mask]
            eligible = eligible[np.isfinite(eligible)]
            top = np.sort(np.partition(eligible, len(eligible) - k)[len(eligible) - k:])[::-1]
            rows.append({'seed': seed, 'filter': desc['name'], 'family': desc['family'],
                         'target_fraction': desc['target_fraction'], 'share': desc['actual_fraction'],
                         'user': int(user),
                         'depth_first': int(np.sum(scores > top[0])) + 1,
                         'depth_tenth': int(np.sum(scores > top[-1])) + 1,
                         'expected_depth_tenth': k / desc['actual_fraction']})
    return rows


def sweep_filter(seed, split, desc, mask, vectors, queries, users, seen_lists, hnsw, frozen_effort, rng):
    """Filtered HNSW at every efSearch of the sweep, next to the exact prefilter, on one filter."""
    eligible_ids = np.flatnonzero(mask)
    cached = exact_index(vectors, eligible_ids)
    selector, selector_bits = bitmap_selector(mask)
    efforts = sorted(set(DIAG['sweep_ef_search']) | {frozen_effort})
    settings = [{'method': 'exact_prefilter', 'effort': 0}] + [{'method': 'hnsw_filtered', 'effort': e} for e in efforts]
    params = {e: search_parameters('hnsw_filtered', e, selector) for e in efforts}
    stats = faiss.cvar.hnsw_stats

    def retrieve(setting, j):
        query = queries[j:j + 1]
        budget = min(len(eligible_ids), CONFIG['k'] + len(seen_lists[j]))
        if setting['method'] == 'exact_prefilter':
            _, ids = cached.search(query, budget)
            ids = eligible_ids[ids[0][ids[0] >= 0]]
        else:
            _, ids = hnsw.search(query, budget, params=params[setting['effort']])
            ids = ids[0]
        return filter_results(ids, mask, seen_lists[j], CONFIG['k'])

    reference = [retrieve(settings[0], j) for j in range(len(users))]
    summaries, raw = [], []
    for index in rng.permutation(len(settings)):
        setting = settings[index]
        predictions, timings = time_queries(retrieve, setting, len(users), rng)
        work = np.zeros(len(users))
        for j in range(len(users)):  # untimed pass that counts distance computations
            if setting['method'] == 'exact_prefilter':
                work[j] = len(eligible_ids)
            else:
                stats.reset()
                retrieve(setting, j)
                work[j] = stats.ndis
        is_frozen = setting['effort'] == frozen_effort
        rows = []
        for j, pred in enumerate(predictions):
            check_returned(pred, mask, seen_lists[j])
            rows.append({'seed': seed, 'split': split, 'filter': desc['name'], **setting,
                         'frozen_effort': is_frozen, 'user': int(users[j]), 'returned': len(pred),
                         'retrieval_recall': len(np.intersect1d(pred, reference[j])) / CONFIG['k'],
                         'latency_ms': float(np.median(timings[j])), 'distance_computations': float(work[j])})
        raw += rows
        latency = np.array([r['latency_ms'] for r in rows])
        summaries.append({'seed': seed, 'split': split, 'filter': desc['name'], 'family': desc['family'],
                          'target_fraction': desc['target_fraction'], 'actual_fraction': desc['actual_fraction'],
                          'eligible_items': len(eligible_ids), **setting, 'frozen_effort': is_frozen,
                          'queries': len(rows),
                          'recall_mean': float(np.mean([r['retrieval_recall'] for r in rows])),
                          'underfill_rate': float(np.mean([r['returned'] < CONFIG['k'] for r in rows])),
                          'latency_median_ms': float(np.median(latency)),
                          'latency_p95_ms': float(np.quantile(latency, 0.95)),
                          'distance_computations_median': float(np.median(work))})
    del selector, selector_bits, params
    return summaries, raw, len(settings)


def main(seed):
    faiss.omp_set_num_threads(CONFIG['search_threads'])
    limiter = threadpool_limits(limits=1)
    split = DIAG['split']
    uf, user_lookup = load_queries(seed, splits=(split,))
    vectors, reverse = load_item_vectors(seed)
    users, seen_lists, _ = split_users(split, reverse)
    queries = np.stack([uf[user_lookup[int(u)]] for u in users])
    masks = np.load(PROCESSED / 'filter_masks.npy')
    descriptions = read_json(PROCESSED / 'filters.json')
    hnsw = load_saved_index('hnsw', seed)
    if hnsw.ntotal != len(vectors):
        raise AssertionError('Saved index does not match the current catalog')
    frozen = read_json(RESULTS / f'filtered_frozen_selection_seed_{seed}.json')
    frozen_ef = {s['filter']: s['effort'] for s in frozen['selections'] if s['method'] == 'hnsw_filtered'}

    # 1. Depth of the eligible top ten in the global ranking.
    depth = depth_rows(seed, vectors, queries, seen_lists, masks, descriptions, users)
    write_csv(RESULTS / 'raw' / f'diagnosis_depth_seed_{seed}.csv.gz', depth)

    # 2. The level-0 graph restricted to each filter.
    adjacency = level0_adjacency(hnsw)
    graph = [{'seed': seed, 'filter': d['name'], 'family': d['family'], 'target_fraction': d['target_fraction'],
              'share': d['actual_fraction'], 'level0_mean_neighbors': float(np.diff(adjacency.indptr).mean()),
              **restricted_graph(adjacency, m)} for m, d in zip(masks, descriptions)]
    write_json(RESULTS / f'diagnosis_graph_seed_{seed}.json', graph)
    del adjacency

    # 3. Search work: filtered HNSW beyond the filter-aware grid, next to the exact prefilter.
    rng = np.random.default_rng(CONFIG['query_seed'] + seed + 200)
    summaries, raw = [], []
    for mask, desc in zip(masks, descriptions):
        if desc['family'] != 'price' or desc['target_fraction'] not in DIAG['sweep_target_fractions']:
            continue
        rows, records, n_settings = sweep_filter(seed, split, desc, mask, vectors, queries, users, seen_lists,
                                                 hnsw, frozen_ef[desc['name']], rng)
        summaries += rows
        raw += records
        print(f'Seed {seed}, {desc["name"]}: depth, graph and {n_settings} search settings measured', flush=True)
    write_csv(RESULTS / 'raw' / f'diagnosis_sweep_queries_seed_{seed}.csv.gz', raw)
    write_json(RESULTS / f'diagnosis_sweep_seed_{seed}.json', summaries)
    limiter.restore_original_limits()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    main(parser.parse_args().seed)
