"""Mine only cross-fitted TRAIN predictions; never use validation/test mistakes as training samples."""
import argparse
import json
import numpy as np
import pandas as pd
from .common import path, read_json, sha256, stable_hash, write_json

def mine(prediction_paths, output, budget=10000, selection='hard'):
    frame = pd.read_parquet(path('data/processed/train.parquet'))
    digest = sha256(path('data/processed/train.parquet'))
    all_predictions = []
    folds = set()
    for value in prediction_paths:
        p = path(value)
        meta = read_json(p.with_suffix('.json'))
        if meta['split'] != 'train' or meta.get('fold') not in [0,1] or meta['data_sha256'] != digest:
            raise ValueError('Mining requires verified OOF TRAIN predictions')
        if meta.get('max_queries') is not None:
            raise ValueError('Partial smoke predictions cannot be used for final mining')
        fold = meta['fold']
        if fold in folds:
            raise ValueError('Duplicate OOF fold')
        folds.add(fold)
        preds = pd.read_parquet(p)
        if set(preds.example_id) != set(frame.loc[frame.fold.eq(fold), 'example_id']):
            raise ValueError('OOF fold has incomplete or incorrect candidate coverage')
        all_predictions.append(preds)
    if folds != {0,1}:
        raise ValueError('Both OOF folds are required')
    scores = pd.concat(all_predictions)
    joined = frame.merge(scores, on='example_id', validate='one_to_one')
    if not np.isfinite(joined.score).all():
        raise ValueError('Non-finite scores')
    pairs, severity = [], {}
    for qid, group in joined.groupby('query_id', sort=False):
        items = list(group.itertuples())
        wrong = []
        for positive in items:
            for negative in items:
                if positive.gain > negative.gain:
                    inversion = negative.score - positive.score
                    if inversion >= 0:
                        wrong.append((inversion, positive.example_id, negative.example_id))
        for delta, pos, neg in sorted(wrong, reverse=True)[:2]:
            pairs.append({'query_id': qid, 'positive_id': pos, 'negative_id': neg, 'inversion': float(delta)})
            severity[pos] = max(severity.get(pos, -1), float(delta))
            severity[neg] = max(severity.get(neg, -1), float(delta))
    output = path(output); output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pairs, columns=['query_id','positive_id','negative_id','inversion']).to_parquet(output / 'hard_pairs.parquet', index=False)
    random_order = sorted(frame.example_id, key=lambda x: stable_hash(f'annotation42:{x}'))
    if selection == 'hard':
        hard_ids = sorted(severity, key=lambda x: (-severity[x], x))[:int(budget * .8)]
        hard_set = set(hard_ids)
        picked = hard_ids + [x for x in random_order if x not in hard_set][:max(0,budget-len(hard_ids))]
    else:
        picked = random_order[:budget]
    selected = frame.set_index('example_id').loc[picked].reset_index()
    # Intentionally withhold ESCI gold labels from the teacher input.
    payload = selected[['example_id','query','product_text']].to_dict('records')
    with (output / 'teacher_requests.jsonl').open('w', encoding='utf-8') as f:
        for record in payload:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    write_json(output / 'manifest.json', {'selection': selection, 'budget': budget, 'actual_rows': len(payload),
               'hard_pairs': len(pairs), 'train_sha256': digest,
               'predictions': {str(p): sha256(p) for p in prediction_paths},
               'requests_sha256': sha256(output / 'teacher_requests.jsonl')})
    print(f'Exported {len(payload)} teacher requests and {len(pairs)} hard pairs to {output}', flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--predictions', nargs=2, required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--budget', type=int, default=10000)
    ap.add_argument('--selection', choices=['hard','random'], default='hard')
    args = ap.parse_args()
    mine(args.predictions, args.output, args.budget, args.selection)
