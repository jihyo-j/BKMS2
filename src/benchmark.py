"""Exact prefilter vs. post-filtered HNSW / IVF-Flat / exact candidate-limit search.

Every setting runs on the validation users first. The validation rule freezes one setting per
filter and method before the test users are measured. Raw per-query records go to
results/raw/queries_seed_<seed>.csv.gz and summaries to results/benchmark_seed_<seed>.json.
"""
import argparse
import csv
import gzip
import itertools
import platform
import sys
import time
from collections import Counter

import faiss
import numpy as np
import psutil
from threadpoolctl import threadpool_info, threadpool_limits

from common import (CONFIG, PROCESSED, RESULTS, SELECTION_RULE, config_path, digest, model_path, pick_setting,
                    read_json, write_json)
from search import (RAW_FIELDS, check_returned, exact_index, filter_metadata, filter_results, load_item_vectors,
                    load_queries, query_record, split_users, summarize, time_queries)

FIELDS = ['seed', 'split', 'filter', 'method', 'effort', 'multiplier', 'user'] + RAW_FIELDS
TUNED = ['hnsw', 'ivf', 'exact_postfilter']


def make_configs():
    settings = [{'method': 'exact_prefilter', 'effort': 0, 'multiplier': 0}]
    settings += [{'method': 'exact_postfilter', 'effort': 0, 'multiplier': m}
                 for m in CONFIG['candidate_multipliers']]
    for method, efforts in [('hnsw', CONFIG['hnsw_ef_search']), ('ivf', CONFIG['ivf_nprobe'])]:
        settings += [{'method': method, 'effort': effort, 'multiplier': m}
                     for effort, m in itertools.product(efforts, CONFIG['candidate_multipliers'])]
    return settings


def build_indexes(vectors, seed):
    """Full-catalog indexes; HNSW and IVF are saved for the filter-aware stage."""
    d = vectors.shape[1]
    indexes, stats = {}, []
    for method in ['exact', 'hnsw', 'ivf']:
        start = time.perf_counter()
        if method == 'exact':
            index = faiss.IndexFlatIP(d)
        elif method == 'hnsw':
            index = faiss.IndexHNSWFlat(d, CONFIG['hnsw_m'], faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = CONFIG['hnsw_ef_construction']
        else:
            index = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, CONFIG['ivf_nlist'], faiss.METRIC_INNER_PRODUCT)
            index.cp.seed = seed
            index.train(vectors)
        index.add(vectors)
        elapsed = time.perf_counter() - start
        serialized = faiss.serialize_index(index)
        stats.append({'seed': seed, 'method': method, 'build_seconds': elapsed,
                      'serialized_index_bytes': len(serialized), 'vectors': len(vectors), 'dimensions': d})
        if method != 'exact':
            folder = RESULTS / 'indexes'
            folder.mkdir(parents=True, exist_ok=True)
            serialized.tofile(folder / f'{method}_seed_{seed}.faiss')
        indexes[method] = index
    return indexes, stats


def select_settings(summaries, seed):
    selected = []
    for desc in read_json(PROCESSED / 'filters.json'):
        for method in TUNED:
            rows = [r for r in summaries if r['filter'] == desc['name'] and r['method'] == method]
            best, feasible = pick_setting(rows)
            selected.append({key: best[key] for key in ['seed', 'filter', 'method', 'effort', 'multiplier']}
                            | {'validation_feasible': feasible, 'validation_recall': best['recall_mean'],
                               'validation_underfill': best['underfill_rate']})
    write_json(RESULTS / f'frozen_selection_seed_{seed}.json',
               {'seed': seed, 'config_sha256': digest(config_path('experiment')),
                'model_sha256': digest(model_path(seed)), 'selection_split': 'validation',
                'rule': SELECTION_RULE, 'selections': selected})


def write_environment():
    write_json(RESULTS / 'environment.json',
               {'python': sys.version, 'platform': platform.platform(), 'processor': platform.processor(),
                'cpu_count_logical': psutil.cpu_count(), 'cpu_count_physical': psutil.cpu_count(logical=False),
                'ram_bytes': psutil.virtual_memory().total, 'faiss': faiss.__version__, 'numpy': np.__version__,
                'faiss_compile_options': faiss.get_compile_options(),
                'search_threads': CONFIG['search_threads'], 'threadpools': threadpool_info(),
                'timing_protocol': 'warm-cache single-query calls, 3 randomized passes; per-query median; timer '
                                   'covers search and candidate filtering. Cached metadata predicates, user factors '
                                   'and seen lists; network, embedding computation and index construction excluded.'})


def resume_state(seed, summary_file, raw_file):
    """Keep every complete (split, filter) case of an interrupted run and drop the partial one."""
    summaries = read_json(summary_file)
    counts = Counter((r['split'], r['filter']) for r in summaries)
    completed = {key for key, n in counts.items() if n == len(make_configs())}
    summaries = [r for r in summaries if (r['split'], r['filter']) in completed]
    temporary = raw_file.with_suffix('.resume.gz')
    with gzip.open(raw_file, 'rt', newline='', encoding='utf-8') as old, \
            gzip.open(temporary, 'wt', newline='', encoding='utf-8') as new:
        reader = csv.DictReader(old)
        writer = csv.DictWriter(new, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(row for row in reader if (row['split'], row['filter']) in completed)
    temporary.replace(raw_file)
    freeze = read_json(RESULTS / f'frozen_selection_seed_{seed}.json')
    assert freeze['model_sha256'] == digest(model_path(seed))
    assert freeze['config_sha256'] == digest(config_path('experiment'))
    print(f'Resuming seed {seed}: keeping {len(completed)} complete split/filter cases '
          'and the frozen validation choices.', flush=True)
    return summaries, completed


def verify_exact_reference(reference, vectors, eligible_ids, queries, seen_lists, count=3):
    """Independent NumPy scoring checks the FAISS exact baseline on the first real queries."""
    for j, ids in enumerate(reference[:count]):
        query = queries[j]
        scores = vectors[eligible_ids] @ query
        scores[np.isin(eligible_ids, seen_lists[j])] = -np.inf
        expected = eligible_ids[np.argsort(-scores)[:CONFIG['k']]]
        if set(ids) != set(expected):
            # Float32 near-ties are accepted only at the k-th boundary.
            actual_min = min(float(vectors[i] @ query) for i in ids)
            expected_min = min(float(vectors[i] @ query) for i in expected)
            if not np.isclose(actual_min, expected_min, atol=1e-5, rtol=1e-5):
                raise AssertionError('FAISS exact results disagree with independent NumPy reference')


def main(seed, resume=False):
    faiss.omp_set_num_threads(CONFIG['search_threads'])
    limiter = threadpool_limits(limits=1)
    uf, user_lookup = load_queries(seed)
    vectors, reverse = load_item_vectors(seed)
    masks = np.load(PROCESSED / 'filter_masks.npy')
    descriptions = read_json(PROCESSED / 'filters.json')
    indexes, build_stats = build_indexes(vectors, seed)
    write_json(RESULTS / f'index_build_seed_{seed}.json', build_stats)
    write_environment()

    summary_file = RESULTS / f'benchmark_seed_{seed}.json'
    raw_file = RESULTS / 'raw' / f'queries_seed_{seed}.csv.gz'
    summaries, completed = [], set()
    if resume and summary_file.exists():
        summaries, completed = resume_state(seed, summary_file, raw_file)
    raw_file.parent.mkdir(parents=True, exist_ok=True)

    with gzip.open(raw_file, 'at' if summaries else 'wt', newline='', encoding='utf-8') as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        if not summaries:
            writer.writeheader()
        for split in ['validation', 'test']:
            users, seen_lists, truth_lists = split_users(split, reverse)
            queries = np.stack([uf[user_lookup[int(u)]] for u in users])
            rng = np.random.default_rng(CONFIG['query_seed'] + seed + (0 if split == 'validation' else 10))
            for mask, desc in zip(masks, descriptions):
                if (split, desc['name']) in completed:
                    continue
                start = time.perf_counter()
                eligible_ids = np.flatnonzero(mask)
                exact = exact_index(vectors, eligible_ids)
                exact_build = time.perf_counter() - start
                exact_bytes = len(faiss.serialize_index(exact))

                def retrieve(setting, j):
                    query, seen = queries[j:j + 1], seen_lists[j]
                    if setting['method'] == 'exact_prefilter':
                        _, ids = exact.search(query, min(len(eligible_ids), CONFIG['k'] + len(seen)))
                        ids = eligible_ids[ids[0][ids[0] >= 0]]
                    else:
                        method = setting['method']
                        index = indexes['exact' if method == 'exact_postfilter' else method]
                        if method == 'hnsw':
                            index.hnsw.efSearch = setting['effort']
                        elif method == 'ivf':
                            index.nprobe = setting['effort']
                        _, ids = index.search(query, min(len(vectors), CONFIG['k'] * setting['multiplier']))
                        ids = ids[0]
                    return filter_results(ids, mask, seen, CONFIG['k'])

                reference = [retrieve({'method': 'exact_prefilter'}, j) for j in range(len(users))]
                if any(len(ids) != CONFIG['k'] for ids in reference):
                    raise AssertionError('Filter has insufficient eligible unseen items for a query')
                verify_exact_reference(reference, vectors, eligible_ids, queries, seen_lists)

                settings = make_configs()
                # Randomize setting order so one method does not always receive the same thermal state.
                for index in rng.permutation(len(settings)):
                    setting = settings[index]
                    predictions, timings = time_queries(retrieve, setting, len(users), rng)
                    rows = []
                    for j, pred in enumerate(predictions):
                        check_returned(pred, mask, seen_lists[j])
                        row = {'seed': seed, 'split': split, 'filter': desc['name'], **setting, 'user': int(users[j]),
                               **query_record(pred, reference[j], timings[j], truth_lists[j], mask)}
                        writer.writerow(row)
                        rows.append(row)
                    summaries.append(summarize(rows, {**filter_metadata(seed, split, desc),
                                                      'exact_cached_filter_build_seconds': exact_build,
                                                      'exact_cached_filter_index_bytes': exact_bytes, **setting}))
                print(f'Seed {seed}, {split}, {desc["name"]}: {len(users)} queries x {len(settings)} settings',
                      flush=True)
                write_json(summary_file, summaries)
            if split == 'validation' and not all(('validation', d['name']) in completed for d in descriptions):
                select_settings([r for r in summaries if r['split'] == 'validation'], seed)
                print(f'Seed {seed}: selection frozen before test evaluation.', flush=True)
    limiter.restore_original_limits()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--resume', action='store_true', help='continue an interrupted run of this seed')
    args = parser.parse_args()
    main(args.seed, args.resume)
