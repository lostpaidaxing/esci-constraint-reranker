"""Freeze shared RankNet draws, old hard-pair IDs, audit references and timing requests."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from esci.common import path, sha256, write_json
from esci.evidence_rank import ATTR


def main():
    full = path('data/es_round1')
    evidence = path('data/es_evidence')
    dest = path('data/ranknet_evidence')
    dest.mkdir(exist_ok=True)
    train = pd.read_parquet(full/'train_meta.parquet')
    valid = pd.read_parquet(full/'valid_meta.parquet')
    train_index = pd.Index(train.example_id)
    if not train_index.is_unique or not valid.example_id.is_unique:
        raise ValueError('Duplicate candidate IDs')
    def locate(ids):
        ix = train_index.get_indexer(ids)
        if (ix < 0).any():
            raise ValueError('Unmapped training candidate')
        return ix
    plan = pd.read_parquet(full/'legacy.parquet')
    groups = train.groupby('query_id').indices
    rng = np.random.default_rng(42)
    cal = rng.choice(sorted(groups), 512, replace=False)
    calibration = np.concatenate([groups[q] for q in cal])
    old = pd.read_parquet(path('runs/v2_gte_self/pool/hard_pairs.parquet'))
    old['pos'], old['neg'] = locate(old.positive_id), locate(old.negative_id)
    es = pd.read_parquet(evidence/'train_meta.parquet')
    aux_rows = locate(es.example_id)
    pairs = pd.read_parquet(evidence/'pairs.parquet')
    for c in ('pos','neg'):
        pairs[c] = aux_rows[pairs[c]]
    union = np.unique(np.r_[plan.pos,plan.neg,old.pos,old.neg,pairs.pos,pairs.neg,calibration])
    ix = np.full(len(train),-1,dtype=np.int32)
    ix[union] = np.arange(len(union))
    for table in (plan,old,pairs):
        for c in ('pos','neg'):
            table[c] = ix[table[c].to_numpy()]
            assert table[c].min() >= 0
    meta = train.iloc[union][['example_id','query_id','product_id','esci_label']].copy()
    meta['calibration'] = meta.query_id.isin(cal)
    labels = np.full((len(train),4),-1,dtype=np.int8)
    labels[aux_rows] = es[ATTR].to_numpy()
    meta[ATTR] = labels[union]
    y = train.iloc[union].gain.to_numpy()
    q = meta.query_id.to_numpy()
    for d in (plan,old,pairs):
        assert (q[d.pos]==q[d.neg]).all() and (y[d.pos]>y[d.neg]).all()
    # DataLoader consumes the same shuffle generator across the two complete historical epochs.
    generator = torch.Generator().manual_seed(42)
    epochs = []
    for _,epoch in plan.groupby('epoch',sort=True):
        batches = DataLoader(range(len(epoch)),batch_size=64,shuffle=True,generator=generator)
        epochs.append(epoch.iloc[torch.cat(list(batches)).numpy()])
    plan = pd.concat(epochs,ignore_index=True)
    seen = pd.MultiIndex.from_frame(plan[['pos','neg']])
    old['drawn'] = pd.MultiIndex.from_frame(old[['pos','neg']]).isin(seen)
    for name,frame in [('plan',plan),('pool',old),('pairs',pairs),('train_meta',meta)]:
        frame.to_parquet(dest/f'{name}.parquet',index=False)
    np.save(dest/'train_tokens.npy',np.load(full/'train_tokens.npy',mmap_mode='r')[union])
    np.save(dest/'pair_active.npy',np.load(evidence/'train_active.npy')[
        pd.Index(es.example_id).get_indexer(meta.example_id.to_numpy()[pairs.pos])])
    # The same query applies to both products in each evidence pair.
    archived = pd.read_parquet(path('runs/v2_gte_self/hard50/valid_predictions.parquet'))
    ordinary = pd.read_parquet(path('runs/v2_gte_ordinary_seed42/valid_predictions.parquet'))
    for col,d in [('old50',archived),('ordinary256',ordinary)]:
        valid[col] = valid.example_id.map(d.set_index('example_id').score)
        assert np.isfinite(valid[col]).all()
    prev = pd.read_parquet(evidence/'valid_meta.parquet',columns=['example_id'])
    assert prev.example_id.equals(valid.example_id)
    valid.to_parquet(dest/'valid_meta.parquet',index=False)
    raw = pd.read_parquet(path('data/processed/valid.parquet'),columns=['query_id','example_id','product_id','query','product_text'])
    groups = [g for _,g in raw.groupby('query_id',sort=True) if len(g)>=20]
    timed = [groups[i].iloc[:20] for i in np.random.default_rng(42).permutation(len(groups))[:110]]
    pd.concat(timed).to_parquet(dest/'latency_requests.parquet',index=False)
    model = path('models/gte-reranker-modernbert-base')
    write_json(dest/'manifest.json',dict(seed=42,queries=int(train.query_id.nunique()),rows=len(train),
        cached_rows=len(meta),train_pairs=len(plan),drawn_old_pairs=int(old.drawn.sum()),pool=len(old),
        epoch_draws=plan.groupby('epoch').size().tolist(),hard_draws=plan.groupby('epoch').hard.sum().astype(int).tolist(),
        evidence_pairs=len(pairs),validation_rows=len(valid),base_sha256=sha256(model/'model.safetensors'),
        train_source=sha256(path('data/processed/train.parquet')),valid_source=sha256(path('data/processed/valid.parquet'))))

if __name__=='__main__':
    main()
