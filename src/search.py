"""Search helpers shared by benchmark.py, benchmark_filtered.py and diagnose_one_percent.py."""
import gc
import time

import faiss
import numpy as np
from scipy.sparse import load_npz

from common import CONFIG, PROCESSED, RESULTS, load_query_factors, model_path, recommendation_metrics, row_items

RAW_FIELDS = ['returned', 'retrieval_recall', 'latency_ms', 'latency_pass_1_ms', 'latency_pass_2_ms',
              'latency_pass_3_ms', 'relevant_items', 'ndcg', 'hit', 'recommendation_recall']


# ----------------------------------------------------------------------------- inputs
def load_item_vectors(seed):
    """Catalog item vectors of one model, and the map from model item id to catalog position."""
    with np.load(model_path(seed)) as model:
        vf = model['item_factors']
    catalog = np.load(PROCESSED / 'catalog.npz')['item_ids']
    vectors = np.ascontiguousarray(vf[catalog])
    reverse = np.full(len(vf), -1, dtype='int32')
    reverse[catalog] = np.arange(len(catalog))
    del vf
    gc.collect()
    return vectors, reverse


def load_queries(seed, splits=('validation', 'test')):
    """Factors of every query user in `splits`, and the map from user id to row."""
    users = np.unique(np.concatenate([np.load(PROCESSED / f'{s}_query_users.npy') for s in splits]))
    return load_query_factors(seed, users), {int(u): j for j, u in enumerate(users)}


def split_users(split, reverse):
    """Query users of a split, their already-seen catalog items, and their unseen relevant items.

    Validation queries exclude what the user saw up to the train cutoff; test queries exclude
    everything up to the validation cutoff.
    """
    history = load_npz(PROCESSED / ('history_train.npz' if split == 'validation' else 'history_validation.npz'))
    truth = load_npz(PROCESSED / f'{split}.npz')
    users = np.load(PROCESSED / f'{split}_query_users.npy')
    seen_lists, truth_lists = [], []
    for user in users:
        seen = reverse[row_items(history, user)]
        seen_lists.append(np.sort(seen[seen >= 0]))
        relevant = reverse[row_items(truth, user)]
        truth_lists.append(np.setdiff1d(relevant[relevant >= 0], seen_lists[-1]))
    return users, seen_lists, truth_lists


def exact_index(vectors, ids=None):
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors if ids is None else np.ascontiguousarray(vectors[ids]))
    return index


# ----------------------------------------------------------------------------- filter-aware search
def bitmap_selector(mask):
    """FAISS reads bit (id % 8) of byte (id // 8). Keep the returned bytes alive while searching."""
    bits = np.ascontiguousarray(np.packbits(np.asarray(mask, dtype=bool), bitorder='little'))
    return faiss.IDSelectorBitmap(len(mask), faiss.swig_ptr(bits)), bits


def search_parameters(method, effort, selector):
    if method == 'hnsw_filtered':
        params = faiss.SearchParametersHNSW()
        params.efSearch = int(effort)
    elif method == 'ivf_filtered':
        params = faiss.SearchParametersIVF()
        params.nprobe = int(effort)
    else:
        params = faiss.SearchParameters()
    params.sel = selector
    return params


def load_saved_index(method, seed):
    path = RESULTS / 'indexes' / f'{method}_seed_{seed}.faiss'
    if not path.exists():
        raise FileNotFoundError(f'{path.name} is missing. Run the benchmark stage for seed {seed} first.')
    return faiss.deserialize_index(np.fromfile(path, dtype='uint8'))


# ----------------------------------------------------------------------------- measurement
def filter_results(ids, mask, seen, k):
    ids = ids[ids >= 0]
    ids = ids[mask[ids]]
    if len(seen):
        ids = ids[~np.isin(ids, seen)]
    return ids[:k]


def check_returned(pred, mask, seen):
    if np.any(~mask[pred]) or len(np.intersect1d(pred, seen)):
        raise AssertionError('Returned an ineligible or previously observed item')


def time_queries(retrieve, setting, n_users, rng):
    """Warm up, then time every query in `latency_repeats` passes of random order.

    Returns the last prediction per query and a (queries x passes) array of milliseconds.
    """
    timings = np.zeros((n_users, CONFIG['latency_repeats']))
    predictions = [None] * n_users
    for warmup in range(min(10, n_users)):
        retrieve(setting, warmup)
    for repeat in range(CONFIG['latency_repeats']):
        for j in rng.permutation(n_users):
            start = time.perf_counter_ns()
            ids = retrieve(setting, j)
            timings[j, repeat] = (time.perf_counter_ns() - start) / 1e6
            predictions[j] = ids
    return predictions, timings


def query_record(pred, reference, timing, truth, mask):
    """Per-query measurements: agreement with the exact top k, latency and recommendation quality."""
    relevant = truth[mask[truth]]
    quality = recommendation_metrics(pred, relevant) or {'ndcg': 0., 'hit': 0., 'recall': 0.}
    return {'returned': len(pred),
            'retrieval_recall': len(np.intersect1d(pred, reference)) / CONFIG['k'],
            'latency_ms': float(np.median(timing)),
            **{f'latency_pass_{r + 1}_ms': float(timing[r]) for r in range(CONFIG['latency_repeats'])},
            'relevant_items': len(relevant), 'ndcg': quality['ndcg'], 'hit': quality['hit'],
            'recommendation_recall': quality['recall']}


def summarize(rows, metadata):
    latency = np.array([x['latency_ms'] for x in rows])
    covered = [x for x in rows if x['relevant_items'] > 0]
    recall = np.array([x['retrieval_recall'] for x in rows])
    return {**metadata, 'queries': len(rows), 'recall_mean': float(recall.mean()),
            'recall_standard_error': float(recall.std(ddof=1) / np.sqrt(len(recall))),
            'latency_median_ms': float(np.median(latency)), 'latency_p95_ms': float(np.quantile(latency, 0.95)),
            'underfill_rate': float(np.mean([x['returned'] < CONFIG['k'] for x in rows])),
            'quality_covered_queries': len(covered), 'quality_coverage': len(covered) / len(rows),
            'ndcg_covered': float(np.mean([x['ndcg'] for x in covered])) if covered else None,
            'hit_rate_covered': float(np.mean([x['hit'] for x in covered])) if covered else None,
            'ndcg_all_queries_zero_if_no_positive': float(np.mean([x['ndcg'] for x in rows])),
            'returned_mean': float(np.mean([x['returned'] for x in rows]))}


def filter_metadata(seed, split, desc):
    return {'seed': seed, 'split': split, 'filter': desc['name'], 'family': desc['family'],
            'target_fraction': desc['target_fraction'], 'actual_fraction': desc['actual_fraction']}
