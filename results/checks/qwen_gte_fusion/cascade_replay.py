"""Replay GTE CE@256 -> Qwen cascade from saved scores. CPU only, no inference."""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts'))
from historical_scorecard import COL, metrics

ROOT = Path(__file__).resolve().parents[3]
v = pd.read_parquet(ROOT / 'data/processed/valid.parquet')
g = pd.read_parquet(ROOT / 'results/runs/listwise/gte_ce/valid_predictions.parquet').set_index('example_id').loc[v.example_id].score.to_numpy()
q = pd.concat([pd.read_parquet(p) for p in sorted((ROOT / 'data/qwen4b_scores/valid').glob('*.parquet'))]).set_index('example_id').loc[v.example_id].score.to_numpy()


def z(x):
    return (x - x.mean()) / x.std() if x.std() > 1e-8 else np.zeros_like(x)


def per_query(fn):
    out = np.zeros(len(v))
    for _, idx in v.groupby('query_id').indices.items():
        out[idx] = fn(idx)
    return out


def cascade(i, k):
    gi, qi = g[i], q[i]
    o = np.argsort(-gi, kind='stable')
    head, tail = o[:min(k, len(i))], o[min(k, len(i)):]
    s = np.empty(len(i))
    s[head] = .5 * z(gi[head]) + .5 * z(qi[head])
    if len(tail):
        s[tail] = -10 + (gi[tail] - gi[tail].max())
    return s


def score(pred):
    m = metrics(v[COL], v[['example_id']].assign(score=pred))
    return {k: m[k] for k in ['exp5', 'exp10', 'exact1', 'irrelevant1', 'recall']}


out = {'queries': int(v.query_id.nunique()), 'weight_qwen': 0.5, 'gte': score(g), 'qwen': score(q),
       'fusion_full': score(per_query(lambda i: .5 * z(g[i]) + .5 * z(q[i]))), 'cascade': {}}
base, full = out['gte']['exp10'], out['fusion_full']['exp10']
for k in (3, 5, 10):
    m = score(per_query(lambda i, k=k: cascade(i, k)))
    out['cascade'][f'top{k}'] = dict(m, qwen_scored=int(v.query_id.nunique() * k), gain_kept=(m['exp10'] - base) / (full - base))
path = Path(__file__).with_name('cascade_replay_computed.json')
path.write_text(json.dumps(out, indent=2), encoding='utf-8')
print(json.dumps(out, indent=2))
