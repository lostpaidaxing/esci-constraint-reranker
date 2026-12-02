"""Query-grouped LambdaMART corrections to out-of-fold MiniLM scores."""
import argparse
import re

import lightgbm as lgb
import numpy as np
import pandas as pd

from .bm25 import terms
from .common import path, read_json, sha256, write_json
from .metrics import evaluate, paired_bootstrap


MEASURE = re.compile(r'(?<![\w.])(\d+(?:\.\d+)?)\s*[- ]?\s*(packs?|counts?|oz|ml|gb|tb|mm|cm|inch(?:es)?|volts?)\b', re.I)
UNITS = {'packs': 'pack', 'counts': 'count', 'inches': 'inch', 'volts': 'volt'}
LEXICAL = ['title_coverage', 'query_phrase_in_title', 'brand_in_query', 'title_length']
CONSTRAINT = ['model_terms', 'model_coverage', 'measures', 'measure_exact', 'measure_other_value']


def measures(text):
    return {(float(n), UNITS.get(u, u)) for n, u in MEASURE.findall(text.lower())}


def features(frame, scores):
    scores = np.asarray(scores, dtype=float)
    if len(scores) != len(frame) or not np.isfinite(scores).all():
        raise ValueError('Expected one finite neural score per candidate')
    rows = []
    for row in frame.itertuples():
        q, t = terms(row.query), terms(row.product_title or '')
        qset, tset = set(q), set(t)
        brand = terms(row.product_brand or '')
        models = {w for w in qset if any(c.isdigit() for c in w) and any(c.isalpha() for c in w)
                  and not MEASURE.fullmatch(w)}
        want, found = measures(row.query), measures(row.product_title or '')
        found_units = {unit for _, unit in found}
        qnorm, tnorm = ' ' + ' '.join(q) + ' ', ' ' + ' '.join(t) + ' '
        rows.append((len(qset & tset) / max(len(qset), 1), bool(q) and qnorm in tnorm,
                     bool(brand) and (' ' + ' '.join(brand) + ' ') in qnorm, len(t),
                     len(models), len(models & tset) / max(len(models), 1),
                     len(want), len(want & found), sum(u in found_units for _, u in want - found)))
    x = pd.DataFrame(rows, columns=LEXICAL + CONSTRAINT, dtype=float)
    x['neural_score'] = scores
    x['neural_percentile'] = x.neural_score.groupby(frame.query_id.to_numpy()).rank(pct=True)
    return x


def load_split(split):
    source = path(f'data/processed/{split}.parquet')
    frame = pd.read_parquet(source, columns=['example_id', 'query_id', 'product_id', 'query',
                            'product_title', 'product_brand', 'gain', 'fold', 'slices'])
    frame[['product_title', 'product_brand']] = frame[['product_title', 'product_brand']].fillna('')
    if split == 'train':
        parts = []
        digest = sha256(source)
        for fold in (0, 1):
            prefix = f'runs/oof_{fold}_predictions'
            scores = pd.read_parquet(path(prefix + '.parquet'))
            meta = read_json(prefix + '.json')
            held = frame.loc[frame.fold == fold]
            provenance = read_json(f'runs/oof_exclude_{fold}_seed42/provenance.json')
            if (meta['fold'] != fold or meta['data_sha256'] != digest or
                    provenance['exclude_fold'] != fold or provenance['train_sha256'] != digest or
                    set(provenance['training_query_ids']) & set(held.query_id) or
                    set(scores.example_id) != set(held.example_id)):
                raise ValueError(f'Invalid OOF inputs for fold {fold}')
            parts.append(scores)
        scores = pd.concat(parts)
    else:
        scores = pd.read_parquet(path('runs/e0_3060_seed42_v2/valid_predictions.parquet'))
    if set(frame.example_id) != set(scores.example_id):
        raise ValueError('Score coverage mismatch')
    return frame.merge(scores[['example_id','score']], on='example_id', validate='one_to_one').sort_values(
        ['query_id','product_id']).reset_index(drop=True)


def corrected_scores(model, x):
    # LightGBM does not serialize Dataset.init_score into its model.
    return x.neural_score.to_numpy() + model.predict(x[model.feature_name()], num_threads=4)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', default='runs/fusion_v1')
    args = ap.parse_args()
    out = path(args.output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Choose a new output directory')
    out.mkdir(parents=True, exist_ok=True)
    train, valid = load_split('train'), load_split('valid')
    if set(train.query_id) & set(valid.query_id):
        raise ValueError('Overlapping queries')
    x, v = features(train, train.score), features(valid, valid.score)
    judgments = valid.drop(columns='score')
    baseline, previous = evaluate(judgments, valid[['example_id','score']])
    base_queries = previous
    summary = {'baseline': baseline, 'models': {}}
    params = dict(objective='lambdarank', label_gain=[0,1,10,100], lambdarank_truncation_level=10,
                  learning_rate=0.04, num_leaves=15, min_data_in_leaf=200, num_threads=4,
                  deterministic=True, force_col_wise=True, verbosity=-1, seed=42)
    sets = {'neural_only': ['neural_score','neural_percentile'],
            'lexical': ['neural_score','neural_percentile'] + LEXICAL,
            'constraints': list(x.columns)}
    labels = train.gain.map({0:0, .01:1, .1:2, 1:3})
    for name, cols in sets.items():
        ds = lgb.Dataset(x[cols], label=labels, group=train.groupby('query_id',sort=False).size().to_numpy(),
                         init_score=x.neural_score.to_numpy())
        model = lgb.train(params, ds, num_boost_round=100)
        model.save_model(str(out/f'{name}.txt'))
        preds = pd.DataFrame({'example_id': valid.example_id,
                              'score': corrected_scores(lgb.Booster(model_file=str(out/f'{name}.txt')), v)})
        metrics, queries = evaluate(judgments, preds)
        preds.to_parquet(out/f'{name}_predictions.parquet', index=False)
        queries.to_parquet(out/f'{name}_per_query.parquet', index=False)
        summary['models'][name] = dict(metrics=metrics, vs_e0=paired_bootstrap(base_queries,queries),
                                        vs_previous=paired_bootstrap(previous,queries))
        previous = queries
        print(name, metrics['ndcg@10'], flush=True)
    write_json(out/'report.json', dict(**summary, params=params, rounds=100, train_rows=len(train),
                                       train_queries=train.query_id.nunique(), features=sets))


if __name__ == '__main__':
    main()
