"""Choose the plan before the search: estimate the eligible share from catalog statistics.

The planner of benchmark_filtered.py counts the items that pass the filter, which means it evaluates the
predicate on every catalog item before it decides. A database query planner decides from
statistics gathered ahead of time instead. This script builds those statistics the way
PostgreSQL ANALYZE does and lets the same planner route on the estimate.

  statistics   a row sample of 300 x target rows; for price, up to `target` most common values
               (MCV) and an equi-depth histogram with `target` buckets over the other values;
               for the category lists, the share of sampled rows that contain each category.
  estimators   count             exact share, the benchmark_filtered.py planner (scans every item)
               stats_t{t}        MCV + histogram for price, element frequency for categories
               histogram_only_t{t}  the same histogram without the MCV list (ablation)
               sample_t{t}       the share of the sampled rows that pass the predicate
  thresholds   frozen   the s_min frozen on validation by benchmark_filtered.py
               margin   the geometric midpoint between the largest share routed to the exact
                        plan and the smallest share routed to filtered HNSW on validation.
                        Both give the same validation routing; the midpoint tolerates the
                        largest multiplicative estimation error.

No search is run here. Each routed filter reuses the frozen test row of the method it routes to,
exactly like the benchmark_filtered.py planner, so any difference comes only from the routing decision.
Run the benchmark and filtered stages first.
"""
import argparse
import json
import math
import time
from collections import Counter

import numpy as np

from common import CONFIG, PROCESSED, RAW, RESULTS, load_config, meets_targets, read_json, write_csv, write_json

PLAN = load_config('planner')
METHODS = ['exact_prefilter', 'hnsw_filtered']


# ----------------------------------------------------------------------------- statistics
def cdf_le(bounds, x):
    """Histogram share of values <= x, linear inside a bucket (PostgreSQL ineq_histogram_selectivity)."""
    if bounds is None:
        return 0.0
    buckets = len(bounds) - 1
    i = int(np.searchsorted(bounds, x, side='right')) - 1
    if i < 0:
        return 0.0
    if i >= buckets:
        return 1.0
    return (i + (x - bounds[i]) / (bounds[i + 1] - bounds[i])) / buckets


def cdf_lt(bounds, x):
    """Histogram share of values < x."""
    if bounds is None:
        return 0.0
    buckets = len(bounds) - 1
    i = int(np.searchsorted(bounds, x, side='left')) - 1
    if i < 0:
        return 0.0
    if i >= buckets:
        return 1.0
    return (i + (x - bounds[i]) / (bounds[i + 1] - bounds[i])) / buckets


def equi_depth_bounds(values, buckets):
    values = np.sort(np.asarray(values, dtype='float64'))
    if len(values) < 2:
        return None
    positions = np.round(np.linspace(0, len(values) - 1, buckets + 1)).astype(int)
    return values[positions]


def analyze(prices, categories, target, seed, use_mcv=True):
    """Statistics of one ANALYZE run. `prices` and `categories` are aligned with the catalog."""
    n = min(len(prices), PLAN['rows_per_target'] * target)
    rows = np.sort(np.random.default_rng(seed).choice(len(prices), n, replace=False))
    sample = prices[rows].astype('float64')
    values, counts = np.unique(sample, return_counts=True)
    mcv_values, mcv_freqs = np.empty(0), np.empty(0)
    if use_mcv:
        minimum = max(PLAN['mcv_min_count'], PLAN['mcv_ratio_to_average'] * n / len(values))
        order = np.argsort(-counts, kind='stable')[:target]
        keep = order[counts[order] >= minimum]
        mcv_values, mcv_freqs = values[keep], counts[keep] / n
    rest = sample[~np.isin(sample, mcv_values)]
    element_counts = Counter(c for r in rows for c in set(categories[r]))
    common = [(c, k) for c, k in element_counts.most_common(PLAN['mcelem_per_target'] * target) if k >= 2]
    elements = {c: k / n for c, k in common}
    return {'target': target, 'seed': seed, 'rows': rows, 'sample_prices': sample,
            'mcv_values': mcv_values, 'mcv_freqs': mcv_freqs,
            'bounds': equi_depth_bounds(rest, target), 'rest_share': 1.0 - float(mcv_freqs.sum()),
            'elements': elements, 'min_element_freq': min(elements.values()) if elements else 0.0}


def estimate_price(stats, lo, hi):
    inside = (stats['mcv_values'] >= lo) & (stats['mcv_values'] <= hi)
    histogram = max(0.0, cdf_le(stats['bounds'], hi) - cdf_lt(stats['bounds'], lo))
    return float(stats['mcv_freqs'][inside].sum() + stats['rest_share'] * histogram)


def estimate_category(stats, category):
    if category in stats['elements']:
        return stats['elements'][category]
    return min(PLAN['default_contain_selectivity'], stats['min_element_freq'] / 2)


def clean(share):
    # Snap only float noise at the ends: a + (1 - a) can land a hair below 1.0. Any other
    # rounding would move an exact share off a threshold that equals it.
    share = float(np.clip(share, 0.0, 1.0))
    return 1.0 if share > 1.0 - 1e-12 else 0.0 if share < 1e-12 else share


# ----------------------------------------------------------------------------- predicates
def load_catalog():
    catalog = np.load(PROCESSED / 'catalog.npz')
    items = np.load(PROCESSED / 'item_ids.npy')
    lookup = {v: i for i, v in enumerate(items)}
    position = np.full(len(items), -1, dtype='int64')
    position[catalog['item_ids']] = np.arange(len(catalog['item_ids']))
    categories = [[] for _ in catalog['item_ids']]
    with (RAW / 'metadata.jsonl').open('r', encoding='utf-8') as source:
        for line in source:  # same parsing as prepare.py
            product = json.loads(line)
            idx = lookup.get(product.get('parent_asin'))
            if idx is not None and position[idx] >= 0:
                categories[position[idx]] = [str(x) for x in product.get('categories', [])]
    return catalog['prices'].astype('float32'), categories


def predicates(descriptions):
    """The 13 benchmark filters plus restrictive price windows AND each category (estimation only)."""
    out = []
    for d in descriptions:
        if d['family'] == 'price':
            out.append({'name': d['name'], 'kind': 'price', 'benchmark': True,
                        'lo': d['lower_usd'], 'hi': d['upper_usd'], 'category': None})
        else:
            out.append({'name': d['name'], 'kind': 'category', 'benchmark': True,
                        'lo': None, 'hi': None, 'category': d['category']})
    windows = [p for p in out if p['kind'] == 'price']
    cats = [p for p in out if p['kind'] == 'category']
    targets = {d['name']: d['target_fraction'] for d in descriptions}
    for w in windows:
        if targets[w['name']] in PLAN['conjunction_price_targets']:
            for c in cats:
                out.append({'name': f"{w['name']}+{c['name']}", 'kind': 'conjunction', 'benchmark': False,
                            'lo': w['lo'], 'hi': w['hi'], 'category': c['category']})
    return out


def exact_mask(p, prices, categories):
    mask = np.ones(len(prices), dtype=bool)
    if p['lo'] is not None:
        mask &= (prices >= p['lo']) & (prices <= p['hi'])
    if p['category'] is not None:
        mask &= np.array([p['category'] in c for c in categories])
    return mask


def estimate(p, estimator, stats, mask):
    if estimator == 'count':
        return float(mask.mean())  # identical to actual_fraction in filters.json
    if estimator.startswith('sample'):
        return clean(mask[stats['rows']].mean())  # joint predicate on the sampled rows
    share = 1.0
    if p['lo'] is not None:
        share *= estimate_price(stats, p['lo'], p['hi'])
    if p['category'] is not None:
        share *= estimate_category(stats, p['category'])  # independence for conjunctions
    return clean(share)


def q_error(estimated, actual, n):
    # Item counts with +1 smoothing, so an empty conjunction still has a finite error.
    a, b = estimated * n + 1, actual * n + 1
    return float(max(a / b, b / a))


# ----------------------------------------------------------------------------- planner
def thresholds(frozen, shares):
    chosen = frozen['planner']['chosen']
    routing = chosen['routing']
    lower = max((shares[f] for f, m in routing.items() if m == 'exact_prefilter'), default=None)
    upper = min((shares[f] for f, m in routing.items() if m == 'hnsw_filtered'), default=None)
    if lower is not None and upper is not None:
        margin, tolerance = math.sqrt(lower * upper), math.sqrt(upper / lower)
    else:
        margin, tolerance = chosen['s_min'], None
    return {'frozen': chosen['s_min'], 'margin': margin, 'gap_lower': lower, 'gap_upper': upper,
            'q_error_tolerance': tolerance}


def route(share, threshold):
    return 'hnsw_filtered' if threshold is not None and share >= threshold else 'exact_prefilter'


def test_rows(seed):
    measured = read_json(RESULTS / f'filtered_benchmark_seed_{seed}.json')
    frozen = read_json(RESULTS / f'filtered_frozen_selection_seed_{seed}.json')
    effort = {s['filter']: s['effort'] for s in frozen['selections'] if s['method'] == 'hnsw_filtered'}
    rows = {}
    for r in measured:
        if r['split'] != 'test':
            continue
        if r['method'] == 'exact_prefilter' or (r['method'] == 'hnsw_filtered' and r['effort'] == effort[r['filter']]):
            rows[(r['filter'], r['method'])] = r
    return frozen, rows


# ----------------------------------------------------------------------------- timing
def per_call_us(fn):
    fn()
    samples = []
    for _ in range(PLAN['timing_repeats']):
        start = time.perf_counter_ns()
        for _ in range(PLAN['timing_calls']):
            fn()
        samples.append((time.perf_counter_ns() - start) / PLAN['timing_calls'] / 1e3)
    return float(np.median(samples))


def planning_time(prices, windows, stats):
    rows = []
    for factor in PLAN['timing_scale_factors']:
        column = np.tile(prices, factor)  # a larger column only to show how a scan grows
        ordered = np.sort(column)
        for p in windows:
            lo, hi = p['lo'], p['hi']
            # NumPy 2 compares a float32 column with a Python float in float32, as prepare.py did.
            # Passing float32 bounds to searchsorted keeps that meaning and avoids a full-column cast.
            lo32, hi32 = np.float32(lo), np.float32(hi)
            costs = {'scan_count': lambda: ((column >= lo) & (column <= hi)).mean(),
                     'sorted_index_count': lambda: (np.searchsorted(ordered, hi32, 'right')
                                                    - np.searchsorted(ordered, lo32, 'left')) / len(ordered),
                     'statistics_estimate': lambda: estimate_price(stats, lo, hi)}
            if costs['scan_count']() != costs['sorted_index_count']():
                raise AssertionError(f"Sorted-index count differs from the scan: {p['name']}")
            for method, fn in costs.items():
                rows.append({'filter': p['name'], 'rows': len(column), 'scale_factor': factor,
                             'method': method, 'microseconds_per_call': per_call_us(fn)})
        del column, ordered
    return rows


def main(seeds):
    descriptions = read_json(PROCESSED / 'filters.json')
    masks = np.load(PROCESSED / 'filter_masks.npy')
    prices, categories = load_catalog()
    n = len(prices)
    preds = predicates(descriptions)
    exact = {p['name']: exact_mask(p, prices, categories) for p in preds}
    for d, mask in zip(descriptions, masks):  # our parsing must reproduce prepare.py
        if not np.array_equal(exact[d['name']], mask):
            raise AssertionError(f"Reconstructed predicate differs from filter_masks.npy: {d['name']}")
    shares = {d['name']: d['actual_fraction'] for d in descriptions}

    estimators = ['count'] + [f'{kind}_t{t}' for t in PLAN['statistics_targets']
                              for kind in ['stats', 'histogram_only', 'sample']]
    statistics = {}
    for t in PLAN['statistics_targets']:
        for s in PLAN['analyze_seeds']:
            statistics[(t, s, True)] = analyze(prices, categories, t, s, use_mcv=True)
            statistics[(t, s, False)] = analyze(prices, categories, t, s, use_mcv=False)

    estimate_rows = []
    for est in estimators:
        target = None if est == 'count' else int(est.rsplit('_t', 1)[1])
        for s in PLAN['analyze_seeds']:
            stats = None if est == 'count' else statistics[(target, s, not est.startswith('histogram_only'))]
            for p in preds:
                share = estimate(p, est, stats, exact[p['name']])
                actual = float(exact[p['name']].mean())
                estimate_rows.append({'estimator': est, 'analyze_seed': s, 'filter': p['name'], 'kind': p['kind'],
                                      'benchmark_filter': p['benchmark'], 'actual_share': actual,
                                      'actual_items': int(exact[p['name']].sum()), 'estimated_share': share,
                                      'q_error': q_error(share, actual, n),
                                      'mcv_entries': 0 if stats is None else len(stats['mcv_values'])})
    write_csv(RESULTS / 'selectivity_estimates.csv', estimate_rows)

    planner_rows, threshold_rows = [], []
    lookup = {(r['estimator'], r['analyze_seed'], r['filter']): r for r in estimate_rows}
    for seed in seeds:
        frozen, rows = test_rows(seed)
        limits = thresholds(frozen, shares)
        threshold_rows.append({'seed': seed, **limits})
        for rule in ['frozen', 'margin']:
            for est in estimators:
                for s in PLAN['analyze_seeds']:
                    for d in descriptions:
                        e = lookup[(est, s, d['name'])]
                        chosen = route(e['estimated_share'], limits[rule])
                        oracle = route(shares[d['name']], limits['frozen'])
                        r = rows[(d['name'], chosen)]
                        planner_rows.append({
                            'seed': seed, 'rule': rule, 'threshold': limits[rule], 'estimator': est,
                            'analyze_seed': s, 'filter': d['name'], 'family': d['family'],
                            'target_fraction': d['target_fraction'], 'actual_share': shares[d['name']],
                            'estimated_share': e['estimated_share'], 'route': chosen, 'count_route': oracle,
                            'same_route_as_count': chosen == oracle, 'recall_mean': r['recall_mean'],
                            'underfill_rate': r['underfill_rate'], 'latency_median_ms': r['latency_median_ms'],
                            'latency_p95_ms': r['latency_p95_ms'],
                            'passes': meets_targets(r)})
    write_csv(RESULTS / 'estimated_planner_test.csv', planner_rows)
    write_json(RESULTS / 'planner_thresholds.json', threshold_rows)

    windows = [p for p in preds if p['kind'] == 'price']
    timing = planning_time(prices, windows, statistics[(max(PLAN['statistics_targets']), PLAN['analyze_seeds'][0], True)])
    write_csv(RESULTS / 'planning_time.csv', timing)
    print(f'{len(estimate_rows)} estimates, {len(planner_rows)} routed test rows, {len(timing)} timings written.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', default=CONFIG['training_seeds'])
    main(parser.parse_args().seeds)