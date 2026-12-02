"""Linear ESCI gain, query macro-average; all-zero IDCG queries score zero."""
import argparse
import numpy as np
import pandas as pd
from .common import path, write_json

def ndcg(gains, scores, ids, k):
    gains, scores = np.asarray(gains, float), np.asarray(scores, float)
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite predictions')
    order = np.lexsort((np.asarray(ids, str), -scores))[:k]
    ideal = np.sort(gains)[::-1][:k]
    discounts = np.log2(np.arange(len(order)) + 2)
    idcg = np.sum(ideal / discounts)
    return float(np.sum(gains[order] / discounts) / idcg) if idcg > 0 else 0.0

def evaluate(frame, predictions):
    if frame.example_id.duplicated().any() or predictions.example_id.duplicated().any():
        raise ValueError('Duplicate example IDs')
    if set(frame.example_id) != set(predictions.example_id):
        raise ValueError('Prediction IDs do not exactly cover evaluation candidates')
    joined = frame.merge(predictions[['example_id','score']], on='example_id', validate='one_to_one')
    rows = []
    for qid, g in joined.groupby('query_id', sort=False):
        rows.append({'query_id': str(qid), 'slices': g.slices.iloc[0] if 'slices' in g else '',
                     'zero_idcg': bool(g.gain.max() == 0),
                     **{f'ndcg@{k}': ndcg(g.gain, g.score, g.product_id, k) for k in [5,10]}})
    per_query = pd.DataFrame(rows)
    summary = {'queries': len(per_query), 'rows': len(joined),
               'zero_idcg_queries': int(per_query.zero_idcg.sum()),
               'zero_idcg_policy': 'include_as_zero', 'gain_transform': 'linear (not 2**gain-1)',
               'tie_break': 'product_id ascending',
               **{f'ndcg@{k}': float(per_query[f'ndcg@{k}'].mean()) for k in [5,10]}, 'slices': {}}
    for name in ['model_number_query','specification_query','accessory_query']:
        subset = per_query[per_query.slices.str.split('|').map(lambda x: name in x)]
        summary['slices'][name] = {'queries': len(subset), 'ndcg@10': float(subset['ndcg@10'].mean()) if len(subset) else None}
    return summary, per_query

def paired_bootstrap(a, b, seed=42, repeats=2000):
    if a.query_id.duplicated().any() or b.query_id.duplicated().any() or set(a.query_id) != set(b.query_id):
        raise ValueError('Bootstrap requires exactly matching unique queries')
    merged = a.merge(b, on='query_id', suffixes=('_a','_b'), validate='one_to_one')
    delta = (merged['ndcg@10_b'] - merged['ndcg@10_a']).to_numpy()
    if not len(delta):
        raise ValueError('No queries')
    rng = np.random.default_rng(seed)
    values = [float(rng.choice(delta, len(delta), replace=True).mean()) for _ in range(repeats)]
    return {'delta_b_minus_a': float(delta.mean()), 'ci95': np.quantile(values,[.025,.975]).tolist(),
            'queries': len(delta), 'repeats': repeats, 'seed': seed}

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    ap.add_argument('--output', default='reports/comparison.json')
    args = ap.parse_args()
    write_json(args.output, paired_bootstrap(pd.read_parquet(path(args.a)), pd.read_parquet(path(args.b))))
