"""Prepare a blinded, matched audit of the hard-pair score margins."""
import json
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from esci.common import path, sha256, stable_hash, write_json


def main():
    train_file = path('data/processed/train.parquet')
    pairs_file = path('data/teacher/hard/hard_pairs.parquet')
    train = pd.read_parquet(train_file, columns=['example_id', 'query_id', 'query', 'fold', 'esci_label', 'product_text'])
    train = train.set_index('example_id')
    pairs = pd.read_parquet(pairs_file)
    positive = train.loc[pairs.positive_id].reset_index(drop=True)
    negative = train.loc[pairs.negative_id].reset_index(drop=True)
    if not (positive.query_id.eq(pairs.query_id).all() and negative.query_id.eq(pairs.query_id).all()):
        raise ValueError('Hard pair candidates must belong to the same training query')
    pairs['fold'] = positive.fold
    pairs['labels'] = positive.esci_label + '>' + negative.esci_label

    seen_queries = set()
    audit_rows, private_rows = [], []
    for fold, count in [(0, 3), (1, 2)]:
        for high, low in combinations('ESCI', 2):
            label_pair = f'{high}>{low}'
            subset = pairs[pairs.fold.eq(fold) & pairs.labels.eq(label_pair)]
            bounds = subset.inversion.quantile([.45, .55, .90])
            buckets = {
                'upper': subset[subset.inversion.ge(bounds.loc[.90])],
                'middle': subset[subset.inversion.between(bounds.loc[.45], bounds.loc[.55])],
            }
            for bucket, candidates in buckets.items():
                candidates = candidates.assign(order=[stable_hash(f'audit-v1:{p}:{n}')
                                                     for p, n in zip(candidates.positive_id, candidates.negative_id)])
                selected = candidates.sort_values('order')
                selected = selected[~selected.query_id.isin(seen_queries)].drop_duplicates('query_id').head(count)
                if len(selected) != count:
                    raise ValueError(f'Not enough distinct queries for {fold}/{label_pair}/{bucket}')
                for pair in selected.itertuples():
                    seen_queries.add(pair.query_id)
                    audit_id = stable_hash(f'audit:{pair.positive_id}:{pair.negative_id}')[:16]
                    first, second = pair.positive_id, pair.negative_id
                    if int(stable_hash(f'display:{audit_id}')[:2], 16) % 2:
                        first, second = second, first
                    audit_rows.append({'audit_id': audit_id, 'query': train.at[first, 'query'],
                                       'A': train.at[first, 'product_text'], 'B': train.at[second, 'product_text']})
                    private_rows.append({'audit_id': audit_id, 'query_id': pair.query_id, 'fold': fold,
                                         'label_pair': label_pair, 'bucket': bucket, 'margin': pair.inversion,
                                         'preferred_by_original_label': 'A' if first == pair.positive_id else 'B',
                                         'example_id_A': first, 'example_id_B': second})

    target = path('results/audits/hard_pairs_v1')
    target.mkdir(parents=True, exist_ok=True)
    deck = target/'blinded_pairs.jsonl'
    audit_rows.sort(key=lambda row: stable_hash(f'deck:{row["audit_id"]}'))
    deck.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in audit_rows), encoding='utf-8')
    write_json(target/'review_key.json', {'train_sha256': sha256(train_file), 'hard_pairs_sha256': sha256(pairs_file),
                                          'blinded_pairs_sha256': sha256(deck), 'records': private_rows})
    print(f'Prepared {len(audit_rows)} blinded pairs from {len(seen_queries)} distinct training queries.')


if __name__ == '__main__':
    main()
