"""Prepare reproducible US Task-1 data without altering official test candidates."""
import argparse
from collections import Counter
import pandas as pd
from .common import FIELDS, GAINS, clean, path, product_text, query_key, sha256, slices, stable_hash, write_json

def assign_splits(df, seed=42, valid_fraction=.1):
    df = df.copy()
    df['query_key'] = df['query'].map(query_key)
    test_keys = set(df.loc[df['split'].eq('test'), 'query_key'])
    # If two IDs have the same normalized query, hold them together.
    excluded = df['split'].eq('train') & df['query_key'].isin(test_keys)
    quarantined = df[excluded].copy()
    df = df[~excluded].copy()
    keys = sorted(set(df.loc[df['split'].eq('train'), 'query_key']),
                  key=lambda x: stable_hash(f'{seed}:{x}'))
    n_valid = max(1, round(len(keys) * valid_fraction)) if len(keys) > 1 else 0
    valid = set(keys[:n_valid])
    df.loc[df['split'].eq('train') & df['query_key'].isin(valid), 'split'] = 'valid'
    df['fold'] = df['query_key'].map(lambda k: int(stable_hash(f'fold:{seed}:{k}')[:8], 16) % 2)
    return df, quarantined

def prepare(raw='data/raw', output='data/processed', seed=42):
    raw, output = path(raw), path(output)
    output.mkdir(parents=True, exist_ok=True)
    examples = pd.read_parquet(raw / 'shopping_queries_dataset_examples.parquet')
    df = examples[(examples.product_locale == 'us') & (examples.small_version == 1)].copy()
    assert set(df.esci_label) <= set(GAINS)
    assert set(df.split) <= {'train', 'test'}
    products = pd.read_parquet(raw / 'shopping_queries_dataset_products.parquet',
                              filters=[('product_locale', '==', 'us')])
    keys = ['product_locale', 'product_id']
    if products.duplicated(keys).any():
        raise ValueError('Duplicate product metadata keys: resolve explicitly before joining')
    df = df.merge(products, on=keys, how='left', validate='many_to_one', indicator=True)
    missing_metadata = int(df['_merge'].ne('both').sum())
    df = df.drop(columns='_merge')
    for field in ['query'] + FIELDS:
        df[field] = df[field].map(clean) if field in df else ''
    for field in ['example_id', 'query_id', 'product_id']:
        df[field] = df[field].astype(str)
    if df.example_id.duplicated().any():
        raise ValueError('Duplicate example IDs')
    dup_pairs = int(df.duplicated(['query_id', 'product_id']).sum())
    if dup_pairs:
        raise ValueError(f'{dup_pairs} duplicate query-product pairs; inspect before proceeding')
    df['gain'] = df.esci_label.map(GAINS)
    df['product_text'] = df.apply(product_text, axis=1)
    df['slices'] = df['query'].map(lambda q: '|'.join(slices(q)))
    df, quarantine = assign_splits(df, seed)
    quarantine.to_parquet(output / 'quarantined_train.parquet', index=False)
    stats = {'seed': seed, 'locale': 'us', 'task': 'small_version=1',
             'missing_metadata_rows': missing_metadata, 'quarantined_train_rows': len(quarantine),
             'gains': GAINS, 'split_policy': 'official test untouched; normalized-query grouped validation; overlap train quarantined',
             'input_sha256': {p.name: sha256(p) for p in raw.glob('*.parquet')}, 'splits': {}}
    for split in ['train', 'valid', 'test']:
        part = df[df.split.eq(split)].sort_values(['query_id', 'product_id']).reset_index(drop=True)
        part.to_parquet(output / f'{split}.parquet', index=False)
        stats['splits'][split] = {'rows': len(part), 'queries': part.query_id.nunique(),
            'normalized_queries': part.query_key.nunique(), 'products': part.product_id.nunique(),
            'labels': {str(k): int(v) for k, v in part.esci_label.value_counts().items()},
            'empty_title': int(part.product_title.eq('').sum()),
            'zero_gain_queries': int(part.groupby('query_id').gain.max().eq(0).sum()),
            'slice_queries': dict(Counter(t for value in part.drop_duplicates('query_id').slices
                                         for t in value.split('|') if t)),
            'sha256': sha256(output / f'{split}.parquet')}
    sets = {s: set(df.loc[df.split.eq(s), 'query_key']) for s in ['train','valid','test']}
    assert not (sets['train'] & sets['valid'] or sets['train'] & sets['test'] or sets['valid'] & sets['test'])
    # Stable query membership is suitable for external baseline comparison.
    df[['query_id','query_key','split','fold']].drop_duplicates().to_parquet(output / 'query_manifest.parquet', index=False)
    write_json(output / 'manifest.json', stats)
    write_json('reports/data_audit.json', stats)
    # Only development queries go into the human inspection file.
    dev = df[df.split.eq('valid')]
    qids = sorted(dev.query_id.unique(), key=lambda x: stable_hash(f'audit:{x}'))[:50]
    dev[dev.query_id.isin(qids)][['example_id','query_id','query','product_title','product_brand','esci_label','slices']].to_csv(
        output / 'audit_valid_50_queries.csv', index=False, encoding='utf-8-sig')
    print(stats, flush=True)
    return stats

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default='data/raw')
    ap.add_argument('--output', default='data/processed')
    args = ap.parse_args()
    prepare(args.raw, args.output)
