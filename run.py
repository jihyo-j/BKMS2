#!/usr/bin/env python3
"""Run the experiment end to end, or one stage at a time.

    python run.py all                  # every stage below, in order
    python run.py train benchmark      # chosen stages, in the order given
    python run.py all --seeds 17       # one model seed instead of the three in configs/experiment.json

Each script runs in its own process, so memory is released between seeds.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_SEEDS = json.loads((ROOT / 'configs' / 'experiment.json').read_text())['training_seeds']


def python(*args):
    env = dict(os.environ)
    deps = ROOT / '.deps'  # Colab installs the pinned packages here, apart from its own (see the notebook)
    if deps.is_dir():
        env['PYTHONPATH'] = os.pathsep.join(filter(None, [str(deps), env.get('PYTHONPATH')]))
    print(f'\n$ python {" ".join(args)}', flush=True)
    subprocess.run([sys.executable, '-u', *args], cwd=ROOT, env=env, check=True)


def per_seed(script, seeds, *extra):
    for seed in seeds:
        python(f'src/{script}', '--seed', str(seed), *extra)


def seed_args(seeds):
    return ['--seeds', *map(str, seeds)]


STAGES = {
    'test': ('unit tests on synthetic data', lambda seeds: python('-m', 'unittest', '-v')),
    'data': ('download, verify and split the reviews', lambda seeds: (python('src/download.py'),
                                                                       python('src/prepare.py'))),
    'train': ('BPR model per seed', lambda seeds: per_seed('train.py', seeds)),
    'benchmark': ('prefilter vs. post-filter search, then verification',
                  lambda seeds: (per_seed('benchmark.py', seeds),
                                 python('src/verify_results.py', *seed_args(seeds)))),
    'filtered': ('filter-aware search and the selectivity planner',
                 lambda seeds: per_seed('benchmark_filtered.py', seeds)),
    'planner': ('choose the plan from catalog statistics',
                lambda seeds: python('src/plan_before_search.py', *seed_args(seeds))),
    'diagnose': ('why recall stays low at 1%', lambda seeds: per_seed('diagnose_one_percent.py', seeds)),
    'report': ('tables, figures and results_for_report.zip',
               lambda seeds: python('src/report.py', *seed_args(seeds))),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog='stages:\n' + '\n'.join(f'  {k:<10} {v[0]}' for k, v in STAGES.items()))
    parser.add_argument('stages', nargs='+', choices=['all', *STAGES], metavar='stage')
    parser.add_argument('--seeds', type=int, nargs='+', default=DEFAULT_SEEDS)
    args = parser.parse_args()
    stages = list(STAGES) if 'all' in args.stages else args.stages
    for name in stages:
        start = time.perf_counter()
        print(f'\n===== {name}: {STAGES[name][0]} =====', flush=True)
        STAGES[name][1](args.seeds)
        print(f'===== {name} done in {(time.perf_counter() - start) / 60:.1f} min =====', flush=True)


if __name__ == '__main__':
    main()
