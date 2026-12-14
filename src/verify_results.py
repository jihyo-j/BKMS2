"""Re-derive the benchmark summaries and validation choices from the raw per-query records."""
import argparse
import csv
import gzip
import math

import numpy as np

from common import CONFIG, PROCESSED, RESULTS, config_path, digest, model_path, pick_setting, read_json, write_json

CHECKS = ['no duplicate query/setting records', 'expected query cohorts', 'metric ranges',
          'all exact recalls equal 1', 'raw latency medians and p95 agree with summaries',
          'summary recalls and underfill agree with raw records',
          'validation selection reproduced without test data', 'model and config hashes unchanged']


def read_groups(seed, positions):
    """Stream the raw records of one seed into per-(split, filter, setting) accumulators."""
    groups, total = {}, 0
    with gzip.open(RESULTS / 'raw' / f'queries_seed_{seed}.csv.gz', 'rt', newline='', encoding='utf-8') as source:
        for row in csv.DictReader(source):
            split = row['split']
            user_pos = positions[split][int(row['user'])]
            key = (split, row['filter'], row['method'], int(row['effort']), int(row['multiplier']))
            if key not in groups:
                n = len(positions[split])
                groups[key] = {'seen': np.zeros(n, dtype=bool), 'times': np.empty(n),
                               'recall_sum': 0., 'underfill': 0, 'count': 0}
            group = groups[key]
            assert not group['seen'][user_pos], 'Duplicate query/setting record'
            group['seen'][user_pos] = True
            metrics = {c: float(row[c]) for c in ['retrieval_recall', 'ndcg', 'hit', 'recommendation_recall']}
            assert all(0 <= v <= 1 for v in metrics.values())
            returned = int(row['returned'])
            assert 0 <= returned <= CONFIG['k']
            latency = float(row['latency_ms'])
            assert latency > 0
            passes = sorted(float(row[f'latency_pass_{i}_ms']) for i in [1, 2, 3])
            assert math.isclose(latency, passes[1], rel_tol=1e-10, abs_tol=1e-12)
            if row['method'] == 'exact_prefilter':
                assert metrics['retrieval_recall'] == 1
            group['times'][user_pos] = latency
            group['recall_sum'] += metrics['retrieval_recall']
            group['underfill'] += returned < CONFIG['k']
            group['count'] += 1
            total += 1
    return groups, total


def main(seeds=None):
    seeds = seeds or CONFIG['training_seeds']
    positions = {split: {int(u): j for j, u in enumerate(np.load(PROCESSED / f'{split}_query_users.npy'))}
                 for split in ['validation', 'test']}
    total_rows = 0
    for seed in seeds:
        groups, rows = read_groups(seed, positions)
        total_rows += rows
        summary = read_json(RESULTS / f'benchmark_seed_{seed}.json')
        assert len(groups) == len(summary)
        for row in summary:
            group = groups[tuple(row[k] for k in ['split', 'filter', 'method', 'effort', 'multiplier'])]
            n = len(positions[row['split']])
            assert group['count'] == n and group['seen'].all()
            assert math.isclose(row['recall_mean'], group['recall_sum'] / n, abs_tol=1e-12)
            assert math.isclose(row['underfill_rate'], group['underfill'] / n, abs_tol=1e-12)
            assert math.isclose(row['latency_median_ms'], float(np.median(group['times'])), rel_tol=1e-9)
            assert math.isclose(row['latency_p95_ms'], float(np.quantile(group['times'], .95)), rel_tol=1e-9)
        freeze = read_json(RESULTS / f'frozen_selection_seed_{seed}.json')
        assert freeze['model_sha256'] == digest(model_path(seed))
        assert freeze['config_sha256'] == digest(config_path('experiment'))
        for chosen in freeze['selections']:
            candidates = [r for r in summary if r['split'] == 'validation'
                          and r['filter'] == chosen['filter'] and r['method'] == chosen['method']]
            best, feasible = pick_setting(candidates)
            assert (chosen['effort'], chosen['multiplier']) == (best['effort'], best['multiplier'])
            assert chosen['validation_feasible'] == feasible
        print(f'Seed {seed}: raw records, timing summaries, hashes and validation selections verified.', flush=True)
    name = 'verification.json' if set(seeds) == set(CONFIG['training_seeds']) else 'verification_partial.json'
    write_json(RESULTS / name, {'status': 'passed', 'seeds': seeds, 'raw_query_rows': total_rows, 'checks': CHECKS})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+')
    main(parser.parse_args().seeds)
