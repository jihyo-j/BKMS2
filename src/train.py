"""Single-thread, reproducible BPR matrix factorization with validation checkpoint selection."""
import argparse
import time

import faiss
import numpy as np
from numba import njit
from scipy.sparse import load_npz

from common import (CONFIG, PROCESSED, RESULTS, config_path, digest, model_path, recommendation_metrics,
                    row_items, write_json)


@njit(cache=True)
def bpr_epoch(user_factors, item_factors, pair_users, pair_items, indptr, indices, lr, reg, seed):
    np.random.seed(seed)
    correct = 0
    samples = len(pair_users)
    for _ in range(samples):
        pos = np.random.randint(samples)
        u, i = pair_users[pos], pair_items[pos]
        j = np.random.randint(len(item_factors))
        # Reject observed training positives; never inspect validation/test positives.
        while True:
            a, b = indptr[u], indptr[u + 1]
            loc = np.searchsorted(indices[a:b], j)
            if loc == b - a or indices[a + loc] != j:
                break
            j = np.random.randint(len(item_factors))
        score = 0.0
        for d in range(user_factors.shape[1]):
            score += user_factors[u, d] * (item_factors[i, d] - item_factors[j, d])
        correct += score > 0
        gradient = 1.0 / (1.0 + np.exp(min(50.0, max(-50.0, score))))
        for d in range(user_factors.shape[1]):
            pu, qi, qj = user_factors[u, d], item_factors[i, d], item_factors[j, d]
            user_factors[u, d] += lr * (gradient * (qi - qj) - reg * pu)
            item_factors[i, d] += lr * (gradient * pu - reg * qi)
            item_factors[j, d] += lr * (-gradient * pu - reg * qj)
    return correct / samples


def choose_queries(split, n):
    """Sample query users with >= 3 training positives and >= 1 warm, price-known positive in `split`."""
    train = load_npz(PROCESSED / 'train.npz')
    truth = load_npz(PROCESSED / f'{split}.npz')
    catalog = np.load(PROCESSED / 'catalog.npz')['item_ids']
    active = np.diff(train.indptr) >= 3
    has_truth = np.asarray(truth[:, catalog].getnnz(axis=1)).ravel() > 0
    candidates = np.flatnonzero(active & has_truth)
    sampling_seed = CONFIG['query_seed'] + (0 if split == 'validation' else 1)
    rng = np.random.default_rng(sampling_seed)
    chosen = np.sort(rng.choice(candidates, size=min(n, len(candidates)), replace=False)).astype('int32')
    np.save(PROCESSED / f'{split}_query_users.npy', chosen)
    write_json(RESULTS / f'{split}_query_cohort.json',
               {'split': split, 'eligible_users': len(candidates), 'sampled_users': len(chosen),
                'rule': 'at least 3 training positives and at least 1 warm, price-known positive in this split',
                'sampling_seed': sampling_seed})
    return chosen


def evaluate(user_factors, item_factors, users, catalog, history, truth):
    """Exact top-k over the price catalog, excluding seen items."""
    index = faiss.IndexFlatIP(item_factors.shape[1])
    index.add(np.ascontiguousarray(item_factors[catalog]))
    metrics = []
    for user in users:
        seen = row_items(history, user)
        _, ids = index.search(user_factors[user:user + 1], min(len(catalog), CONFIG['k'] + len(seen)))
        candidates = catalog[ids[0][ids[0] >= 0]]
        pred = candidates[~np.isin(candidates, seen)][:CONFIG['k']]
        relevant = np.setdiff1d(np.intersect1d(row_items(truth, user), catalog), seen)
        result = recommendation_metrics(pred, relevant)
        if result:
            metrics.append(result)
    return {key: float(np.mean([r[key] for r in metrics])) for key in ['ndcg', 'hit', 'recall']}


def warm_up_jit(seed):
    """Compile on disposable data so compilation is excluded from recorded training time."""
    bpr_epoch(np.zeros((1, 2), dtype='float32'), np.zeros((2, 2), dtype='float32'),
              np.array([0], dtype='int32'), np.array([0], dtype='int32'),
              np.array([0, 1], dtype='int32'), np.array([0], dtype='int32'), 0.01, 0.01, seed)


def main(seed):
    faiss.omp_set_num_threads(1)
    train = load_npz(PROCESSED / 'train.npz')
    pairs = np.load(PROCESSED / 'train_pairs.npz')
    history = load_npz(PROCESSED / 'history_train.npz')
    truth = load_npz(PROCESSED / 'validation.npz')
    catalog = np.load(PROCESSED / 'catalog.npz')['item_ids']
    users = choose_queries('validation', CONFIG['validation_queries'])
    choose_queries('test', CONFIG['test_queries'])

    rng = np.random.default_rng(seed)
    uf = rng.standard_normal((train.shape[0], CONFIG['factors']), dtype=np.float32) * np.float32(0.05)
    vf = rng.standard_normal((train.shape[1], CONFIG['factors']), dtype=np.float32) * np.float32(0.05)
    warm_up_jit(seed)

    epochs, best_score, best_epoch, total_training = [], -1, None, 0.0
    config_hash = digest(config_path('experiment'))
    input_hash = digest(PROCESSED / 'train.npz')
    model_path(seed).parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, CONFIG['epochs'] + 1):
        start = time.perf_counter()
        accuracy = bpr_epoch(uf, vf, pairs['users'], pairs['items'], train.indptr, train.indices,
                             CONFIG['learning_rate'], CONFIG['regularization'], seed * 1000 + epoch)
        elapsed = time.perf_counter() - start
        total_training += elapsed
        entry = {'epoch': epoch, 'seconds': elapsed, 'training_pair_accuracy': accuracy}
        message = f'Seed {seed}, epoch {epoch}: {elapsed:.2f}s, pair accuracy {accuracy:.4f}'
        if epoch % CONFIG['validation_every'] == 0:
            val = evaluate(uf, vf, users, catalog, history, truth)
            entry.update({f'validation_{k}': v for k, v in val.items()})
            if val['ndcg'] > best_score:
                best_score, best_epoch = val['ndcg'], epoch
                np.savez(model_path(seed), user_factors=uf, item_factors=vf)
            message += f', validation NDCG {val["ndcg"]:.5f}'
        print(message, flush=True)
        epochs.append(entry)
        write_json(RESULTS / f'training_seed_{seed}.json',
                   {'seed': seed, 'selected_epoch': best_epoch, 'validation_ndcg': best_score,
                    'config_sha256': config_hash, 'training_input_sha256': input_hash,
                    'total_training_seconds': total_training, 'epochs': epochs,
                    'model_sha256': digest(model_path(seed)) if model_path(seed).exists() else None})
    if not np.isfinite(uf).all() or not np.isfinite(vf).all():
        raise ValueError('Non-finite factors')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    main(parser.parse_args().seed)
