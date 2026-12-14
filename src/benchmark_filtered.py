"""Filter-aware search: the price or category predicate is checked inside the FAISS search.

benchmark.py filters before the search (exact prefilter) or after it (HNSW, IVF-Flat and the
exact candidate-limit control). This script adds the third order, where the search sees the filter.

  exact_selector  exhaustive IndexFlatIP over the whole catalog with an IDSelectorBitmap.
                  Exact like the prefilter, but no per-filter index has to be prepared.
  hnsw_filtered   the saved HNSW graph. Items that fail the filter are skipped as results
                  but still traversed, so the search continues until it finds eligible items.
  ivf_filtered    the saved IVF-Flat index. Probed lists skip items that fail the filter.
  planner         a selectivity rule chosen on validation: filtered HNSW when the eligible
                  share is at least s_min, exact prefilter below it.

Run benchmark.py for the same seed first. Models, filters, query users, the exact reference,
the timing protocol and the validation selection rule are the same as in benchmark.py.
"""
import argparse
import csv
import gzip

import faiss
import numpy as np
from threadpoolctl import threadpool_limits

from common import (CONFIG, PROCESSED, RESULTS, SELECTION_RULE, config_path, digest, load_config, model_path,
                    pick_setting, read_json, write_json)
from search import (RAW_FIELDS, bitmap_selector, check_returned, exact_index, filter_metadata, filter_results,
                    load_item_vectors, load_queries, load_saved_index, query_record, search_parameters,
                    split_users, summarize, time_queries)

FILTERED = load_config('filtered')
TUNED = ['hnsw_filtered', 'ivf_filtered']
FIELDS = ['seed', 'split', 'filter', 'method', 'effort', 'user'] + RAW_FIELDS


def make_configs():
    settings = [{'method': 'exact_prefilter', 'effort': 0}, {'method': 'exact_selector', 'effort': 0}]
    settings += [{'method': 'hnsw_filtered', 'effort': e} for e in FILTERED['filtered_hnsw_ef_search']]
    settings += [{'method': 'ivf_filtered', 'effort': p} for p in FILTERED['filtered_ivf_nprobe']]
    return settings


def choose_planner(summaries, descriptions, selections):
    """Choose s_min on validation: filtered HNSW at or above it, exact prefilter below it.

    A threshold is feasible when every filter routed to filtered HNSW met both targets with its
    frozen setting. Among feasible thresholds we take the lowest mean of per-filter medians.
    Ties go to the higher threshold, because erring toward the exact plan only costs time.
    """
    chosen = {s['filter']: s for s in selections if s['method'] == 'hnsw_filtered'}
    exact = {r['filter']: r for r in summaries if r['method'] == 'exact_prefilter'}
    thresholds = sorted({d['actual_fraction'] for d in descriptions}) + [None]  # None: never use the index
    options = []
    for threshold in thresholds:
        feasible, latency, routing = True, [], {}
        for d in descriptions:
            use_index = threshold is not None and d['actual_fraction'] >= threshold
            routing[d['name']] = 'hnsw_filtered' if use_index else 'exact_prefilter'
            if use_index:
                feasible &= chosen[d['name']]['validation_feasible']
                latency.append(chosen[d['name']]['validation_latency_median_ms'])
            else:
                latency.append(exact[d['name']]['latency_median_ms'])
        options.append({'s_min': threshold, 'feasible': bool(feasible),
                        'validation_mean_median_ms': float(np.mean(latency)), 'routing': routing})
    best = min((o for o in options if o['feasible']),
               key=lambda o: (o['validation_mean_median_ms'], -(o['s_min'] if o['s_min'] is not None else 2.0)))
    return {'chosen': best, 'options': options}


def select_settings(summaries, descriptions, seed):
    selections = []
    for desc in descriptions:
        for method in TUNED:
            best, feasible = pick_setting([r for r in summaries if r['filter'] == desc['name'] and r['method'] == method])
            selections.append({'seed': seed, 'filter': desc['name'], 'method': method, 'effort': best['effort'],
                               'validation_feasible': feasible, 'validation_recall': best['recall_mean'],
                               'validation_underfill': best['underfill_rate'],
                               'validation_latency_median_ms': best['latency_median_ms']})
    planner = choose_planner(summaries, descriptions, selections)
    write_json(RESULTS / f'filtered_frozen_selection_seed_{seed}.json',
               {'seed': seed, 'config_sha256': digest(config_path('experiment')),
                'filtered_config_sha256': digest(config_path('filtered')),
                'model_sha256': digest(model_path(seed)), 'selection_split': 'validation',
                'rule': SELECTION_RULE, 'selections': selections, 'planner': planner})
    return selections, planner


def planner_rows(summaries, selections, planner, descriptions):
    """The planner runs no search of its own: each test filter reuses the frozen row of its route."""
    frozen = {(s['filter'], s['method']): s['effort'] for s in selections}
    rows = []
    for desc in descriptions:
        method = planner['chosen']['routing'][desc['name']]
        effort = frozen.get((desc['name'], method), 0)
        source = next(r for r in summaries if r['split'] == 'test' and r['filter'] == desc['name']
                      and r['method'] == method and r['effort'] == effort)
        rows.append({**source, 'method': 'planner', 'planner_route': method, 'planner_s_min': planner['chosen']['s_min']})
    return rows


def main(seed):
    faiss.omp_set_num_threads(CONFIG['search_threads'])
    limiter = threadpool_limits(limits=1)
    uf, user_lookup = load_queries(seed)
    vectors, reverse = load_item_vectors(seed)
    masks = np.load(PROCESSED / 'filter_masks.npy')
    descriptions = read_json(PROCESSED / 'filters.json')
    indexes = {'exact_selector': exact_index(vectors),
               'hnsw_filtered': load_saved_index('hnsw', seed),
               'ivf_filtered': load_saved_index('ivf', seed)}
    if any(index.ntotal != len(vectors) for index in indexes.values()):
        raise AssertionError('Saved index does not match the current catalog')

    summaries, selections, planner = [], None, None
    raw_file = RESULTS / 'raw' / f'filtered_queries_seed_{seed}.csv.gz'
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(raw_file, 'wt', newline='', encoding='utf-8') as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        for split in ['validation', 'test']:
            users, seen_lists, truth_lists = split_users(split, reverse)
            queries = np.stack([uf[user_lookup[int(u)]] for u in users])
            rng = np.random.default_rng(CONFIG['query_seed'] + seed + (100 if split == 'validation' else 110))
            for mask, desc in zip(masks, descriptions):
                eligible_ids = np.flatnonzero(mask)
                cached = exact_index(vectors, eligible_ids)
                selector, selector_bits = bitmap_selector(mask)
                settings = make_configs()
                params = {(s['method'], s['effort']): search_parameters(s['method'], s['effort'], selector)
                          for s in settings if s['method'] != 'exact_prefilter'}

                def retrieve(setting, j):
                    query, seen = queries[j:j + 1], seen_lists[j]
                    budget = min(len(eligible_ids), CONFIG['k'] + len(seen))
                    if setting['method'] == 'exact_prefilter':
                        _, ids = cached.search(query, budget)
                        ids = eligible_ids[ids[0][ids[0] >= 0]]
                    else:
                        key = (setting['method'], setting['effort'])
                        _, ids = indexes[setting['method']].search(query, budget, params=params[key])
                        ids = ids[0]
                    return filter_results(ids, mask, seen, CONFIG['k'])

                reference = [retrieve({'method': 'exact_prefilter', 'effort': 0}, j) for j in range(len(users))]
                if any(len(ids) != CONFIG['k'] for ids in reference):
                    raise AssertionError('Filter has insufficient eligible unseen items for a query')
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
                    summaries.append(summarize(rows, {**filter_metadata(seed, split, desc), **setting}))
                del selector, selector_bits, params
                print(f'Seed {seed}, {split}, {desc["name"]}: {len(users)} queries x {len(settings)} '
                      'filter-aware settings', flush=True)
            if split == 'validation':
                selections, planner = select_settings(summaries, descriptions, seed)
                print(f'Seed {seed}: filter-aware settings and planner threshold s_min = '
                      f'{planner["chosen"]["s_min"]} frozen before test evaluation.', flush=True)

    summaries += planner_rows(summaries, selections, planner, descriptions)
    write_json(RESULTS / f'filtered_benchmark_seed_{seed}.json', summaries)
    limiter.restore_original_limits()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    main(parser.parse_args().seed)
