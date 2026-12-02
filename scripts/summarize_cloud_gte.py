"""Summarize the same candidates under the project's two ESCI gain conventions."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from esci.common import path, read_json, sha256, write_json
from esci.metrics import evaluate, paired_bootstrap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['smoke', 'valid', 'test'])
    mode = parser.parse_args().mode
    split = 'test' if mode == 'test' else 'valid'
    limit = 2 if mode == 'smoke' else None
    source = path(f'data/processed/{split}.parquet')
    out = path(f'runs/cloud_gte/{mode}')
    digest = sha256(source)
    frame = pd.read_parquet(source, columns=['example_id', 'query_id', 'product_id', 'gain', 'slices'])
    if limit:
        frame = frame[frame.query_id.isin(sorted(frame.query_id.unique())[:limit])]
    report = {'mode': mode, 'split': split, 'queries': int(frame.query_id.nunique()),
              'rows': len(frame), 'data_sha256': digest, 'precision': 'bf16',
              'max_length': 256, 'batch_size': 16, 'metrics': {}}
    variants = {'base': 'models/gte-reranker-modernbert-base', 'tuned': 'runs/v2_gte_ordinary_seed42/best'}
    predictions = {}
    for arm, model_dir in variants.items():
        metadata = read_json(out / arm / 'predictions.json')
        expected = {'model': model_dir, 'split': split, 'data_sha256': digest, 'max_queries': limit,
                    'precision': 'bf16', 'max_length': 256, 'queries': report['queries'], 'rows': len(frame)}
        if any(metadata.get(k) != v for k, v in expected.items()):
            raise ValueError(f'{arm}: scoring metadata differs from the selected run')
        predictions[arm] = pd.read_parquet(out / arm / 'predictions.parquet', columns=['example_id', 'score'])
    for transform in ('linear', '2**gain-1'):
        data = frame if transform == 'linear' else frame.assign(gain=np.exp2(frame.gain) - 1)
        scores, groups = {}, {}
        for arm, preds in predictions.items():
            summary, groups[arm] = evaluate(data, preds)
            scores[arm] = {k: summary[k] for k in ('ndcg@5', 'ndcg@10', 'slices')}
        if mode != 'smoke':
            scores['tuned_minus_base'] = paired_bootstrap(groups['base'], groups['tuned'])
        report['metrics'][transform] = scores
        print(transform, {arm: round(scores[arm]['ndcg@10'], 6) for arm in variants})
    write_json(out / 'report.json', report)


if __name__ == '__main__':
    main()
