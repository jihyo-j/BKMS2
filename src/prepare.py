"""Audit the raw data, build chronological warm-start splits, the price catalog and the filters."""
import json
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.sparse import save_npz

from common import CONFIG, PROCESSED, RAW, RESULTS, csr_from_pairs, write_json


def utc(ms):
    return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc).isoformat()


def read_metadata(items):
    """Crawl-time price and category list of every training item (NaN / [] when unknown)."""
    price = np.full(len(items), np.nan, dtype='float32')
    categories = [[] for _ in items]
    lookup = {v: i for i, v in enumerate(items)}
    records = matches = 0
    with (RAW / 'metadata.jsonl').open('r', encoding='utf-8') as source:
        for line in source:
            product = json.loads(line)
            records += 1
            idx = lookup.get(product.get('parent_asin'))
            if idx is None:
                continue
            matches += 1
            try:
                value = float(product.get('price'))
                if np.isfinite(value) and value > 0:
                    price[idx] = value
            except (ValueError, TypeError):
                pass
            categories[idx] = [str(x) for x in product.get('categories', [])]
    return price, categories, records, matches


def price_filters(prices):
    """Price windows with real dollar bounds, fixed for all models and both splits."""
    masks, descriptions = [], []
    for fraction in CONFIG['target_fractions']:
        for anchor in ([0.5] if fraction == 1 else [0.1, 0.5, 0.9]):
            if fraction == 1:
                mask = np.ones(len(prices), dtype=bool)
                lo, hi = float(prices.min()), float(prices.max())
            else:
                start = float(np.clip(anchor - fraction / 2, 0, 1 - fraction))
                lo, hi = map(float, np.quantile(prices, [start, start + fraction]))
                mask = (prices >= lo) & (prices <= hi)
            masks.append(mask)
            descriptions.append({'name': f'price_{fraction:g}_anchor_{anchor:g}', 'family': 'price',
                                 'target_fraction': fraction, 'anchor': anchor, 'lower_usd': lo, 'upper_usd': hi,
                                 'eligible_items': int(mask.sum()), 'actual_fraction': float(mask.mean())})
    return masks, descriptions


def category_filters(catalog, categories, limit=3):
    """The most common real taxonomy predicates covering 0.5%-60% of the catalog (distinct masks only)."""
    counts = Counter(c for idx in catalog for c in set(categories[idx]))
    eligible = sorted(((c, n) for c, n in counts.items() if 0.005 <= n / len(catalog) <= 0.6),
                      key=lambda v: (-v[1], v[0]))
    masks, descriptions, seen = [], [], set()
    for category, _ in eligible:
        mask = np.array([category in categories[i] for i in catalog])
        if mask.tobytes() in seen:
            continue
        seen.add(mask.tobytes())
        masks.append(mask)
        descriptions.append({'name': f'category_{len(seen)}', 'family': 'category', 'category': category,
                             'target_fraction': None, 'eligible_items': int(mask.sum()),
                             'actual_fraction': float(mask.mean())})
        if len(seen) >= limit:
            break
    return masks, descriptions


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    print('Reading ratings...', flush=True)
    df = pd.read_csv(RAW / 'ratings.csv', dtype={'rating': 'float32', 'timestamp': 'int64'})
    original_rows = len(df)
    df = df.dropna(subset=['user_id', 'parent_asin', 'timestamp', 'rating'])
    # Keep the earliest observation of a pair: no future duplicate can move a pair into training.
    df = df.sort_values('timestamp', kind='stable').drop_duplicates(['user_id', 'parent_asin'], keep='first')
    train_cut = int(df.timestamp.quantile(CONFIG['train_fraction']))
    valid_cut = int(df.timestamp.quantile(CONFIG['train_fraction'] + CONFIG['validation_fraction']))
    before_train = df.timestamp <= train_cut
    before_valid = df.timestamp <= valid_cut
    positive = df.rating >= CONFIG['positive_rating_minimum']
    train_df = df[before_train & positive]
    users = pd.Index(sorted(train_df.user_id.unique()))
    items = pd.Index(sorted(train_df.parent_asin.unique()))
    shape = (len(users), len(items))
    print(f'Training positives: {len(train_df):,}; users {len(users):,}; items {len(items):,}', flush=True)

    user_idx = users.get_indexer(df.user_id).astype('int32')
    item_idx = items.get_indexer(df.parent_asin).astype('int32')
    warm = (user_idx >= 0) & (item_idx >= 0)
    splits = {'train': before_train & positive,
              'history_train': before_train, 'history_validation': before_valid,
              'validation': ~before_train & before_valid & positive,
              'test': ~before_valid & positive}
    for name, mask in splits.items():
        take = np.asarray(mask) & warm
        save_npz(PROCESSED / f'{name}.npz', csr_from_pairs(user_idx[take], item_idx[take], shape))
    train_mask = np.asarray(splits['train'])
    np.savez_compressed(PROCESSED / 'train_pairs.npz', users=user_idx[train_mask], items=item_idx[train_mask])
    np.save(PROCESSED / 'item_ids.npy', items.to_numpy(dtype='U10'))

    print('Auditing product metadata...', flush=True)
    price, categories, metadata_records, metadata_matches = read_metadata(items)
    catalog = np.flatnonzero(np.isfinite(price)).astype('int32')
    np.savez_compressed(PROCESSED / 'catalog.npz', item_ids=catalog, prices=price[catalog])
    price_masks, price_desc = price_filters(price[catalog])
    category_masks, category_desc = category_filters(catalog, categories)
    np.save(PROCESSED / 'filter_masks.npy', np.array(price_masks + category_masks))
    write_json(PROCESSED / 'filters.json', price_desc + category_desc)

    audit = {'dataset': CONFIG['dataset'], 'downloaded_rows': original_rows,
             'deduplicated_rows': len(df), 'duplicate_or_invalid_rows_removed': original_rows - len(df),
             'raw_users': int(df.user_id.nunique()), 'raw_items': int(df.parent_asin.nunique()),
             'train_cutoff_utc': utc(train_cut), 'validation_cutoff_utc': utc(valid_cut),
             'timestamp_min_utc': utc(df.timestamp.min()), 'timestamp_max_utc': utc(df.timestamp.max()),
             'training_users': len(users), 'training_items': len(items), 'training_positives': len(train_df),
             'metadata_records': metadata_records, 'training_items_with_metadata': metadata_matches,
             'price_known_catalog_items': len(catalog), 'price_coverage_of_training_items': len(catalog) / len(items),
             'taxonomy_known_catalog_items': sum(bool(categories[i]) for i in catalog),
             'positive_definition': 'rating >= 4; all observed ratings excluded from later recommendations',
             'split_definition': 'global 80/10/10 timestamp quantiles; timestamp ties stay together',
             'metadata_caveat': 'Crawl-time prices and categories form an offline static workload; not historical prices.'}
    for name in ['validation', 'test']:
        take = np.asarray(splits[name])
        audit[f'{name}_positive_rows'] = int(take.sum())
        audit[f'{name}_cold_user_rows'] = int((take & (user_idx < 0)).sum())
        audit[f'{name}_cold_item_rows'] = int((take & (item_idx < 0)).sum())
        audit[f'{name}_warm_rows'] = int((take & warm).sum())
        audit[f'{name}_warm_price_catalog_rows'] = int((take & warm & np.isin(item_idx, catalog)).sum())
    write_json(RESULTS / 'data_audit.json', audit)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == '__main__':
    main()
