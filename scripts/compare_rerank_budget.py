"""Compare full reranking with reranking just the MiniLM shortlist, on validation."""
import sys
import time
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from esci.common import path, write_json
from esci.metrics import evaluate, paired_bootstrap
from esci.model import Ranker, load_tokenizer
from esci.train import predict


RUNS = {'mini': 'e0_3060_seed42_v2', 'gte': 'v2_gte_ordinary_seed42'}
MODES = ['mini', 'top5', 'top10', 'gte']


def quality(frame):
    joined = frame
    for name, run in RUNS.items():
        p = pd.read_parquet(path(f'runs/{run}/valid_predictions.parquet'), columns=['example_id', 'score'])
        if set(p.example_id) != set(frame.example_id) or not np.isfinite(p.score).all():
            raise ValueError(f'Invalid predictions for {name}')
        joined = joined.merge(p.rename(columns={'score': name}), on='example_id', validate='one_to_one')
    order = joined.sort_values(['query_id','mini','product_id'], ascending=[True,False,True]).copy()
    order['position'] = order.groupby('query_id').cumcount()
    summaries, queries = {}, {}
    for mode in MODES:
        if mode.startswith('top'):
            k = int(mode[3:])
            mask = order.position < k
            # Scores from different models have different scales. Sort the head and keep the tail in order.
            ranking = order.assign(head=mask, local=np.where(mask,order.gte,-order.position)).sort_values(
                ['query_id','head','local','product_id'], ascending=[True,False,False,True])
            preds = ranking[['example_id']].assign(score=-ranking.groupby('query_id').cumcount())
        else:
            preds = joined[['example_id',mode]].rename(columns={mode:'score'})
        summaries[mode], queries[mode] = evaluate(frame,preds)
    for mode in MODES:
        summaries[mode]['vs_full_gte'] = paired_bootstrap(queries['gte'], queries[mode])
    return summaries


def latency(frame):
    device = torch.device('cuda')
    torch.set_num_threads(4)
    models = {}
    for name, run in RUNS.items():
        folder = path(f'runs/{run}/best')
        models[name] = Ranker(folder).to(device), load_tokenizer(folder)
    def rank(model, rows):
        m,t = models[model]
        pred = predict(m,t,rows,32,256,device,'fp16' if model == 'mini' else 'bf16')
        return rows.assign(score=pred.score.to_numpy()).sort_values(['score','product_id'], ascending=[False,True])
    def request(mode, rows):
        if mode in models:
            return rank(mode,rows)
        first = rank('mini',rows)
        k = int(mode[3:])
        return pd.concat([rank('gte',first.iloc[:k]), first.iloc[k:]])
    groups = (g.iloc[:20] for _,g in frame.groupby('query_id',sort=True) if len(g)>=20)
    batches = list(islice(groups,100))
    durations = {mode: [] for mode in MODES}
    for _ in range(3):
        for mode in MODES:
            request(mode,batches[0])
    for idx,rows in enumerate(batches):
        start = idx % len(MODES)
        for mode in MODES[start:] + MODES[:start]:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            request(mode,rows)
            torch.cuda.synchronize()
            durations[mode].append((time.perf_counter()-t0)*1000)
    return {mode:dict(p50_ms=float(np.median(ms)),p95_ms=float(np.quantile(ms,.95)),requests=len(ms))
            for mode,ms in durations.items()}


if __name__ == '__main__':
    frame = pd.read_parquet(path('data/processed/valid.parquet'),columns=[
        'query_id','example_id','query','product_id','product_text','slices','gain'])
    scores = quality(frame)
    print({k:v['ndcg@10'] for k,v in scores.items()},flush=True)
    times = latency(frame)
    write_json('reports/rerank_budget_valid.json',dict(quality=scores,latency=times,
               gpu=torch.cuda.get_device_name(), candidates_per_timed_request=20,
               note='Validation prediction replay for quality. Warm sequential real inference for latency.'))
    print(times,flush=True)
