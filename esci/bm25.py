"""BM25 over provided candidates; vocabulary/IDF fitted to TRAIN products only."""
import argparse
import math
import re
from collections import Counter
import pandas as pd
from .common import path, sha256, write_json
from .metrics import evaluate

def terms(text):
    return re.findall(r'[a-z0-9]+', text.lower())

def run(data_dir='data/processed', split='valid', output='runs/bm25_valid', allow_test=False):
    if split == 'test' and not allow_test:
        raise ValueError('Test is locked')
    output = path(output); output.mkdir(parents=True, exist_ok=True)
    train = pd.read_parquet(path(data_dir) / 'train.parquet')
    corpus = train.drop_duplicates('product_id').product_text
    df = Counter(); lengths = []
    for text in corpus:
        tokens = terms(text); df.update(set(tokens)); lengths.append(len(tokens))
    n, avgdl = len(lengths), max(sum(lengths) / len(lengths), 1)
    frame = pd.read_parquet(path(data_dir) / f'{split}.parquet')
    cache = {}
    scores = []
    for row in frame.itertuples():
        if row.product_id not in cache:
            tokenized = terms(row.product_text)
            cache[row.product_id] = Counter(tokenized), len(tokenized)
        tf, dl = cache[row.product_id]
        score = 0.
        for term in set(terms(row.query)):
            freq = tf[term]
            idf = math.log1p((n - df[term] + .5) / (df[term] + .5))
            score += idf * freq * 2.2 / (freq + 1.2 * (.25 + .75 * dl / avgdl))
        scores.append(score)
    predictions = pd.DataFrame({'example_id': frame.example_id, 'score': scores})
    predictions.to_parquet(output / 'predictions.parquet', index=False)
    summary, per_query = evaluate(frame, predictions)
    summary.update({'method': 'BM25', 'idf_corpus': 'unique TRAIN products only', 'split': split,
                    'data_sha256': sha256(path(data_dir) / f'{split}.parquet')})
    per_query.to_parquet(output / 'per_query.parquet', index=False)
    write_json(output / 'metrics.json', summary)
    print(summary, flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='data/processed')
    ap.add_argument('--split', default='valid', choices=['valid','test'])
    ap.add_argument('--allow-test', action='store_true')
    ap.add_argument('--output', default='runs/bm25_valid')
    args = ap.parse_args()
    run(args.data_dir, args.split, args.output, args.allow_test)
