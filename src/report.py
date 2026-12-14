"""Summary tables (CSV) and figures (PNG) for the report, plus a small zip of everything shareable.

Each part needs its stage to have run: `main` after benchmark, `filtered` after filtered, `planner`
after planner and `diagnosis` after diagnose. Parts whose inputs are missing are skipped.
"""
import argparse
import zipfile

import matplotlib
import numpy as np
import pandas as pd

from common import CONFIG, CONFIGS, PROCESSED, RESULTS, ROOT, meets_targets, read_json

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)

FIGURES = RESULTS / 'figures'
METHOD_ORDER = ['exact_prefilter', 'exact_selector', 'hnsw_postfilter', 'hnsw_filtered',
                'ivf_postfilter', 'ivf_filtered', 'planner']


def show(title, frame):
    print(f'\n## {title}\n{frame.round(4).to_string(index=False) if isinstance(frame, pd.DataFrame) else frame}',
          flush=True)


def save_figure(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=200)
    plt.close(fig)
    print(f'Saved {FIGURES / name}', flush=True)


def outcome_table(frame, keys):
    """Mean of each test measurement per key and method; `pass` counts cells meeting both targets."""
    out = frame.groupby(keys + ['method'], as_index=False).agg(
        median_ms=('latency_median_ms', 'mean'), p95_ms=('latency_p95_ms', 'mean'),
        recall_at_10=('recall_mean', 'mean'), underfill=('underfill_rate', 'mean'),
        passed=('passes', 'sum'), cells=('passes', 'size'))
    out['pass'] = out['passed'].astype(int).astype(str) + '/' + out['cells'].astype(str)
    out['method'] = pd.Categorical(out['method'], METHOD_ORDER, ordered=True)
    return out.drop(columns=['passed', 'cells']).sort_values(keys + ['method'], ascending=[False] * len(keys) + [True])


# ----------------------------------------------------------------------------- stage: benchmark
def main_benchmark(seeds):
    """Test rows of the exact prefilter and of every setting frozen on validation."""
    rows = []
    for seed in seeds:
        frozen = read_json(RESULTS / f'frozen_selection_seed_{seed}.json')
        chosen = {(r['filter'], r['method'], r['effort'], r['multiplier']) for r in frozen['selections']}
        for row in read_json(RESULTS / f'benchmark_seed_{seed}.json'):
            key = (row['filter'], row['method'], row['effort'], row['multiplier'])
            if row['split'] == 'test' and (row['method'] == 'exact_prefilter' or key in chosen):
                rows.append(row)
    selected = pd.DataFrame(rows)
    selected.to_csv(RESULTS / 'selected_test.csv', index=False)
    summary = (selected[selected['family'] == 'price']
               .groupby(['target_fraction', 'method'], as_index=False)
               .agg(median_ms=('latency_median_ms', 'mean'), p95_ms=('latency_p95_ms', 'mean'),
                    recall_at_10=('recall_mean', 'mean'), underfill=('underfill_rate', 'mean'))
               .sort_values(['target_fraction', 'method'], ascending=[False, True]))
    summary.to_csv(RESULTS / 'summary_by_fraction.csv', index=False)
    show('Prefilter vs. post-filter search, test users, price windows', summary)


# ----------------------------------------------------------------------------- stage: filtered
def filter_aware(seeds):
    rows, thresholds = [], {}
    for seed in seeds:
        frozen = read_json(RESULTS / f'filtered_frozen_selection_seed_{seed}.json')
        thresholds[seed] = frozen['planner']['chosen']['s_min']
        chosen = {(s['filter'], s['method'], s['effort']) for s in frozen['selections']}
        for row in read_json(RESULTS / f'filtered_benchmark_seed_{seed}.json'):
            if row['split'] == 'test' and (row['method'] in ('exact_prefilter', 'exact_selector', 'planner')
                                           or (row['filter'], row['method'], row['effort']) in chosen):
                rows.append(row)
    aware = pd.DataFrame(rows)

    # Post-filter HNSW and IVF from the first benchmark, renamed so the two plans sit side by side.
    first = pd.read_csv(RESULTS / 'selected_test.csv')
    post = first[first['method'].isin(['hnsw', 'ivf'])].assign(method=lambda d: d['method'] + '_postfilter')
    combined = pd.concat([aware, post], ignore_index=True)
    combined['passes'] = combined.apply(meets_targets, axis=1)
    combined.to_csv(RESULTS / 'filter_aware_selected_test.csv', index=False)

    price = outcome_table(combined[combined['family'] == 'price'], ['target_fraction'])
    category = outcome_table(combined[combined['family'] == 'category'], ['filter'])
    price.to_csv(RESULTS / 'filter_aware_summary_by_fraction.csv', index=False)
    category.to_csv(RESULTS / 'filter_aware_summary_by_category.csv', index=False)
    show('Planner threshold s_min by seed (None = always exact prefilter)', thresholds)
    show('Filter-aware search, test users, price windows', price)
    show('Filter-aware search, test users, category filters', category)

    # Timing drift: the exact prefilter was timed in both runs on the same machine.
    drift = (aware.query("method == 'exact_prefilter'").set_index(['seed', 'filter'])['latency_median_ms']
             / first.query("method == 'exact_prefilter'").set_index(['seed', 'filter'])['latency_median_ms'])
    show('Exact prefilter median, filter-aware run / first run (1.00 = no drift)', f'{drift.median():.2f}')

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for method in ['exact_prefilter', 'exact_selector', 'hnsw_postfilter', 'hnsw_filtered', 'ivf_filtered']:
        part = price[price['method'] == method].sort_values('target_fraction')
        axes[0].plot(part['target_fraction'] * 100, part['median_ms'], marker='o', label=method)
        axes[1].plot(part['target_fraction'] * 100, part['recall_at_10'] * 100, marker='o', label=method)
    for ax in axes:
        ax.set_xscale('log')
        ax.set_xticks([1, 10, 50, 100], ['1%', '10%', '50%', '100%'])
        ax.set_xlabel('Target eligible share')
    axes[0].set(yscale='log', ylabel='Median query time (ms)')
    axes[1].set_ylabel('Retrieval recall@10 (%)')
    axes[1].axhline(95, color='gray', linestyle='--', linewidth=1)
    axes[1].legend(fontsize=8)
    save_figure(fig, 'filter_aware.png')


# ----------------------------------------------------------------------------- stage: planner
def planner_outcome(group):
    by_sample = group.groupby('analyze_seed')
    return pd.Series({
        'same_route_as_count': group['same_route_as_count'].mean(),
        'cells_passed_worst_sample': int(by_sample['passes'].sum().min()),
        'cells': int(by_sample.size().iloc[0]),
        'mean_cell_median_ms': by_sample['latency_median_ms'].mean().mean(),
        'worst_sample_mean_ms': by_sample['latency_median_ms'].mean().max()})


def estimated_planner():
    estimates = pd.read_csv(RESULTS / 'selectivity_estimates.csv')
    routed = pd.read_csv(RESULTS / 'estimated_planner_test.csv')
    limits = pd.DataFrame(read_json(RESULTS / 'planner_thresholds.json'))
    timing = pd.read_csv(RESULTS / 'planning_time.csv')
    show('Thresholds frozen on validation (frozen = filter-aware s_min, margin = midpoint of the gap)', limits)

    # q-error = max(estimate / actual, actual / estimate) in item counts; 1 = exact.
    error = (estimates[estimates['estimator'] != 'count'].groupby(['kind', 'estimator'])['q_error']
             .agg(median='median', p90=lambda s: s.quantile(0.9), max='max').reset_index())
    error.to_csv(RESULTS / 'estimation_error_summary.csv', index=False)
    show('Selectivity estimation error (q-error)', error)

    bench = estimates[estimates['benchmark_filter'] & estimates['estimator'].isin(['count', 'stats_t100', 'stats_t10'])]
    per_filter = bench.groupby(['filter', 'estimator'])['estimated_share'].agg(['mean', 'min', 'max']).unstack('estimator')
    print('\n## Estimated share per benchmark filter (range over the ANALYZE samples)\n'
          + per_filter.round(4).to_string(), flush=True)

    summary = routed.groupby(['rule', 'estimator']).apply(planner_outcome, include_groups=False).reset_index()
    summary.to_csv(RESULTS / 'estimated_planner_summary.csv', index=False)
    show('Planner outcome on the test users', summary)

    flips = (routed[~routed['same_route_as_count']]
             .groupby(['rule', 'estimator', 'filter', 'route'], as_index=False)
             .agg(times=('seed', 'size'), actual_share=('actual_share', 'first'),
                  estimate_mean=('estimated_share', 'mean'), median_ms=('latency_median_ms', 'mean'),
                  passes=('passes', 'mean')))
    flips.to_csv(RESULTS / 'estimated_planner_flips.csv', index=False)
    show('Routes that differ from the exact count (times = model seeds x ANALYZE samples)',
         flips if len(flips) else 'none')

    cost = timing.groupby(['rows', 'method'], as_index=False)['microseconds_per_call'].median()
    cost.to_csv(RESULTS / 'planning_time_summary.csv', index=False)
    print('\n## Microseconds to get the eligible share\n'
          + cost.pivot(index='rows', columns='method', values='microseconds_per_call').round(2).to_string(), flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    colors = {'price': '#1f6f5c', 'category': '#c0641e', 'conjunction': '#5b5fc7'}
    for name, marker in [('stats_t100', 'o'), ('stats_t10', 'x')]:
        part = (estimates[estimates['estimator'] == name]
                .groupby(['filter', 'kind'], as_index=False)[['actual_share', 'estimated_share']].mean())
        for kind, color in colors.items():
            sub = part[part['kind'] == kind]
            axes[0].scatter(sub['actual_share'] * 100, sub['estimated_share'] * 100, marker=marker, s=24,
                            color=color, label=f'{kind}, {name}')
    lims = [0.05, 120]
    axes[0].plot(lims, lims, color='gray', linewidth=1)
    for value, style in [(limits['frozen'].dropna().median(), '--'), (limits['margin'].dropna().median(), ':')]:
        axes[0].axhline(value * 100, color='black', linestyle=style, linewidth=1)
    axes[0].set(xscale='log', yscale='log', xlim=lims, ylim=lims, xlabel='Actual eligible share (%)',
                ylabel='Estimated share (%)', title='Estimate vs actual (dashed s_min, dotted margin)')
    axes[0].legend(fontsize=6)
    for method in ['scan_count', 'sorted_index_count', 'statistics_estimate']:
        part = cost[cost['method'] == method]
        axes[1].plot(part['rows'], part['microseconds_per_call'], marker='o', label=method)
    axes[1].set(xscale='log', yscale='log', xlabel='Rows in the price column', ylabel='Microseconds per decision',
                title='Cost of the share before routing')
    axes[1].legend(fontsize=8)
    save_figure(fig, 'estimated_planner.png')


# ----------------------------------------------------------------------------- stage: diagnose
def diagnosis(seeds):
    depth = pd.concat([pd.read_csv(RESULTS / 'raw' / f'diagnosis_depth_seed_{s}.csv.gz') for s in seeds])
    graph = pd.concat([pd.DataFrame(read_json(RESULTS / f'diagnosis_graph_seed_{s}.json')) for s in seeds])
    sweep = pd.concat([pd.DataFrame(read_json(RESULTS / f'diagnosis_sweep_seed_{s}.json')) for s in seeds])
    queries = pd.concat([pd.read_csv(RESULTS / 'raw' / f'diagnosis_sweep_queries_seed_{s}.csv.gz') for s in seeds])

    depth['inflation'] = depth['depth_tenth'] / depth['expected_depth_tenth']
    depth_summary = depth.groupby('filter', as_index=False).agg(
        share=('share', 'first'), depth_first_median=('depth_first', 'median'),
        depth_tenth_median=('depth_tenth', 'median'), depth_tenth_p90=('depth_tenth', lambda s: s.quantile(0.9)),
        expected_depth_tenth=('expected_depth_tenth', 'first'), inflation_median=('inflation', 'median'))
    graph_summary = graph.groupby('filter', as_index=False)[
        ['eligible_items', 'mean_eligible_neighbors', 'share_without_eligible_neighbor', 'components',
         'largest_component_share', 'level0_mean_neighbors']].mean()
    depth_summary = depth_summary.merge(graph_summary, on='filter').sort_values('share', ascending=False)
    depth_summary.to_csv(RESULTS / 'diagnosis_depth_summary.csv', index=False)
    show('Depth of the eligible top ten and the restricted HNSW graph', depth_summary)

    sweep['passes'] = sweep.apply(meets_targets, axis=1)
    sweep['work_per_eligible_item'] = sweep['distance_computations_median'] / sweep['eligible_items']
    work = sweep.groupby(['method', 'effort'], as_index=False).agg(
        recall_at_10=('recall_mean', 'mean'), underfill=('underfill_rate', 'mean'),
        median_ms=('latency_median_ms', 'mean'), p95_ms=('latency_p95_ms', 'mean'),
        distance_computations=('distance_computations_median', 'mean'),
        work_per_eligible_item=('work_per_eligible_item', 'mean'),
        passed=('passes', 'sum'), cells=('passes', 'size'))
    work.to_csv(RESULTS / 'diagnosis_sweep_summary.csv', index=False)
    show('Search work at the 1% windows', work)

    frozen = queries[(queries['method'] == 'hnsw_filtered') & queries['frozen_effort']]
    joined = frozen.merge(depth[['seed', 'filter', 'user', 'depth_tenth']], on=['seed', 'filter', 'user'])
    joined['depth_band'] = pd.qcut(joined['depth_tenth'], 3, labels=['shallow third', 'middle third', 'deep third'])
    by_depth = joined.groupby('depth_band', observed=True, as_index=False).agg(
        queries=('user', 'size'), depth_min=('depth_tenth', 'min'), depth_max=('depth_tenth', 'max'),
        recall_at_10=('retrieval_recall', 'mean'))
    by_depth.to_csv(RESULTS / 'diagnosis_recall_by_depth.csv', index=False)
    show('Recall at the frozen efSearch by depth of the tenth eligible item', by_depth)
    correlation = np.corrcoef(joined['retrieval_recall'], np.log(joined['depth_tenth']))[0, 1]
    show('Correlation of per-query recall with log depth', f'{correlation:.3f}')

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    hnsw = work[work['method'] == 'hnsw_filtered']
    axes[0].plot(hnsw['distance_computations'], hnsw['recall_at_10'] * 100, marker='o', label='filtered HNSW')
    for x, y, ef in zip(hnsw['distance_computations'], hnsw['recall_at_10'] * 100, hnsw['effort']):
        axes[0].annotate(f'ef {ef}', (x, y), fontsize=7, xytext=(3, -9), textcoords='offset points')
    exact = work[work['method'] == 'exact_prefilter']
    axes[0].scatter(exact['distance_computations'], exact['recall_at_10'] * 100, marker='s', color='black',
                    zorder=3, label='exact prefilter')
    axes[0].axhline(95, color='gray', linestyle='--', linewidth=1)
    axes[0].set(xscale='log', xlabel='Distance computations per query (median)', ylabel='Recall@10 (%)',
                title='1% windows: work needed for recall')
    axes[0].legend(fontsize=8)
    axes[1].bar(by_depth['depth_band'].astype(str), by_depth['recall_at_10'] * 100, color='#2f6f62')
    axes[1].axhline(95, color='gray', linestyle='--', linewidth=1)
    axes[1].set(ylabel='Recall@10 at frozen efSearch (%)', title='Recall by depth of the tenth eligible item')
    save_figure(fig, 'one_percent_diagnosis.png')


# ----------------------------------------------------------------------------- bundle
def bundle():
    """Summaries, tables and figures without models, indexes or raw query logs."""
    path = RESULTS / 'results_for_report.zip'
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(RESULTS.rglob('*')):
            if (file.is_file() and file.suffix in {'.csv', '.json', '.png'}
                    and not {'models', 'indexes', 'raw'} & set(file.relative_to(RESULTS).parts)):
                archive.write(file, file.relative_to(ROOT))
        archive.write(PROCESSED / 'filters.json', 'data/processed/filters.json')
        for config in sorted(CONFIGS.glob('*.json')):
            archive.write(config, config.relative_to(ROOT))
    print(f'\n{path} ({path.stat().st_size / 1e6:.1f} MB)', flush=True)


def main(seeds):
    parts = [('benchmark', main_benchmark, [f'benchmark_seed_{s}.json' for s in seeds]),
             ('filtered', filter_aware, [f'filtered_benchmark_seed_{s}.json' for s in seeds]),
             ('planner', lambda _: estimated_planner(), ['estimated_planner_test.csv']),
             ('diagnose', diagnosis, [f'diagnosis_sweep_seed_{s}.json' for s in seeds])]
    for stage, part, inputs in parts:
        if all((RESULTS / name).exists() for name in inputs):
            part(seeds)
        else:
            print(f'\nSkipping the {stage} report: run the {stage} stage first.', flush=True)
    bundle()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', default=CONFIG['training_seeds'])
    main(parser.parse_args().seeds)
