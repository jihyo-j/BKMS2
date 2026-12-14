"""Shared paths, configuration, file helpers, ranking metrics and the validation selection rule."""
import csv
import gzip
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / 'configs'
RAW = ROOT / 'data' / 'raw'
PROCESSED = ROOT / 'data' / 'processed'
RESULTS = ROOT / 'results'


def config_path(name):
    return CONFIGS / f'{name}.json'


def load_config(name):
    return json.loads(config_path(name).read_text())


CONFIG = load_config('experiment')


# ----------------------------------------------------------------------------- files
def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=True), encoding='utf-8')


def read_json(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    """Write dict rows as CSV; a .gz suffix compresses the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'wt', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while block := f.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


# ----------------------------------------------------------------------------- interactions
def csr_from_pairs(users, items, shape):
    matrix = csr_matrix((np.ones(len(users), dtype=np.int8), (users, items)), shape=shape)
    matrix.sum_duplicates()
    matrix.data[:] = 1
    matrix.sort_indices()
    return matrix


def row_items(matrix, user):
    return matrix.indices[matrix.indptr[user]:matrix.indptr[user + 1]]


def recommendation_metrics(predictions, relevant, k=10):
    relevant = set(map(int, relevant))
    if not relevant:
        return None
    hits = np.array([int(i) in relevant for i in predictions[:k]], dtype=float)
    dcg = float(np.sum(hits / np.log2(np.arange(len(hits)) + 2)))
    ideal = float(np.sum(1 / np.log2(np.arange(min(k, len(relevant))) + 2)))
    return {'ndcg': dcg / ideal, 'hit': float(hits.sum() > 0), 'recall': float(hits.sum() / len(relevant))}


# ----------------------------------------------------------------------------- models
def model_path(seed):
    return RESULTS / 'models' / f'bpr_seed_{seed}.npz'


def load_query_factors(seed, users):
    """Read only the requested user rows; never allocate the entire (~440 MB) user matrix."""
    users = np.asarray(users, dtype='int64')
    if len(users) == 0 or np.any(users[1:] <= users[:-1]):
        raise ValueError('Query users must be nonempty, unique and sorted')
    with zipfile.ZipFile(model_path(seed)) as archive, archive.open('user_factors.npy') as source:
        version = np.lib.format.read_magic(source)
        header_reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                         else np.lib.format.read_array_header_2_0)
        shape, fortran, dtype = header_reader(source)
        if fortran or len(shape) != 2 or users[-1] >= shape[0]:
            raise ValueError('Unsupported factor storage or invalid query user')
        result = np.empty((len(users), shape[1]), dtype=dtype)
        row_bytes = shape[1] * dtype.itemsize
        for start in range(0, shape[0], 8192):
            end = min(shape[0], start + 8192)
            block = source.read((end - start) * row_bytes)
            left, right = np.searchsorted(users, [start, end])
            if left != right:
                values = np.frombuffer(block, dtype=dtype).reshape(end - start, shape[1])
                result[left:right] = values[users[left:right] - start]
        return np.ascontiguousarray(result)


# ----------------------------------------------------------------------------- selection rule
SELECTION_RULE = ('fastest median satisfying recall >= .95 and underfill <= .05; '
                  'otherwise highest recall, labeled infeasible')


def meets_targets(row):
    return (row['recall_mean'] >= CONFIG['selection_recall_target']
            and row['underfill_rate'] <= CONFIG['selection_underfill_maximum'])


def pick_setting(rows):
    """The validation rule: return (chosen summary row, whether it met both targets)."""
    feasible = [r for r in rows if meets_targets(r)]
    if feasible:
        return min(feasible, key=lambda r: (r['latency_median_ms'], r['effort'], r.get('multiplier', 0))), True
    return min(rows, key=lambda r: (-r['recall_mean'], r['underfill_rate'], r['latency_median_ms'])), False
