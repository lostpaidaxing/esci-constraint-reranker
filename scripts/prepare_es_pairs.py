"""Freeze fold-safe mining, both epochs of draws and exposure diagnostics."""
from collections import Counter
import numpy as np
import pandas as pd
from esci.common import path, read_json, sha256, write_json


def read_oof(frame, pattern, digest):
    parts = []
    for fold in (0, 1):
        source = path(pattern.format(fold))
        meta = read_json(source.with_suffix('.json'))
        part = pd.read_parquet(source).set_index('example_id', verify_integrity=True)
        expected = frame.loc[frame.fold.eq(fold), 'example_id']
        if (meta['split'] != 'train' or meta['fold'] != fold or meta['data_sha256'] != digest
                or meta['max_queries'] is not None or set(part.index) != set(expected)):
            raise ValueError(f'Invalid OOF metadata or coverage: {source}')
        parts.append(part.score)
    scores = frame.example_id.map(pd.concat(parts))
    if not np.isfinite(scores).all():
        raise ValueError('Invalid OOF score')
    return scores


def prepare():
    source = path('data/processed/train.parquet')
    digest = sha256(source)
    cols = ['example_id', 'product_id', 'query_id', 'fold', 'gain', 'esci_label']
    f = pd.read_parquet(source, columns=cols).reset_index(drop=True)
    if f.example_id.duplicated().any() or f.groupby('query_id').fold.nunique().max() != 1:
        raise ValueError('Invalid split')
    for name, pattern in [('gte', 'runs/v2_gte_self/fold_{}_predictions.parquet'),
                          ('mini', 'runs/oof_{}_predictions.parquet')]:
        f[name] = read_oof(f, pattern, digest)
        order = f.sort_values(['query_id', name, 'product_id'], ascending=[True, False, True])
        f[name+'_rank'] = order.groupby('query_id').cumcount()+1
    size = f.groupby('query_id').example_id.transform('size')
    low = (f.esci_label.eq('E') & f.gte_rank.gt((size+1)//2) & f.mini_rank.gt((size+1)//2)).to_numpy()
    high = (f.esci_label.eq('S') & f.gte_rank.le(3) & f.mini_rank.le(3)).to_numpy()
    index = pd.Series(f.index.to_numpy(), index=f.example_id)
    orig = pd.read_parquet(path('runs/v2_gte_self/pool/hard_pairs.parquet'))
    orig['pos'] = orig.positive_id.map(index)
    orig['neg'] = orig.negative_id.map(index)
    legacy = {q:list(zip(g.pos, g.neg)) for q,g in orig.groupby('query_id')}
    gain, label, score, ids = [f[c].to_numpy() for c in ['gain', 'esci_label', 'gte', 'example_id']]
    out = path('data/es_round1')
    out.mkdir(exist_ok=True)
    pools, removed, new_types, old_types = [], 0, Counter(), Counter()
    records = {arm:[] for arm in ['ordinary','legacy','joint']}
    exposure = {arm:[Counter(),Counter()] for arm in records}
    repeats = {arm:[0,0] for arm in records}
    group_count = 0
    for q, g in f.groupby('query_id', sort=True):
        rows = g.index.to_numpy()
        if g.gain.nunique() < 2:
            continue
        a,b = np.where(gain[rows,None] > gain[rows][None,:])
        p,n = rows[a],rows[b]
        wrong = score[n]>=score[p]
        flagged = low[p] & high[n]
        removed += int((wrong & flagged).sum())
        select = wrong & ~flagged
        pos,neg = p[select],n[select]
        pool = sorted(zip((score[neg]-score[pos]).tolist(), ids[pos], ids[neg], pos, neg), reverse=True)[:4]
        hard = [(i,j) for _,__,___,i,j in pool]
        for i,j in hard:
            new_types[label[i]+label[j]] += 1
            pools.append((q,ids[i],ids[j]))
        old = legacy.get(q, [])
        for i,j in old:
            old_types[label[i]+label[j]] += 1
        perm = np.random.default_rng(42 + group_count).permutation(len(hard))
        usable = list(zip(p[~flagged], n[~flagged]))
        if not usable:
            raise ValueError(f'Every ordinal pair is masked at {q}')
        for epoch in (0,1):
            for arm in records:
                drawn, seen = set(), set()
                for slot in range(4):
                    rng = np.random.default_rng(42 + epoch*10000019 + 4*group_count+slot)
                    is_hard = False
                    if arm == 'legacy' and old and rng.random()<.5:
                        i,j = old[int(rng.integers(len(old)))]
                        is_hard = True
                    elif arm == 'joint' and slot < min(2,len(hard)):
                        i,j = hard[perm[(2*epoch+slot)%len(hard)]]
                        is_hard = True
                    else:
                        for _ in range(32):
                            i = int(rng.choice(rows))
                            j = int(rng.choice(rows[gain[rows]!=gain[i]]))
                            if gain[i]<gain[j]:
                                i,j = j,i
                            if arm!='joint' or (not (low[i] and high[j]) and (i,j) not in seen):
                                break
                        else:
                            i,j = next((pair for pair in usable if pair not in seen), usable[0])
                    repeats[arm][epoch] += int((i,j) in seen)
                    seen.add((i,j))
                    if is_hard:
                        counts = exposure[arm][epoch]
                        counts['hard_draws'] += 1
                        counts['repeat_hard_draws'] += int((i,j) in drawn)
                        drawn.add((i,j))
                    records[arm].append((epoch,i,j,is_hard))
        group_count += 1
    for arm,data in records.items():
        pd.DataFrame(data, columns=['epoch','pos','neg','hard']).to_parquet(out/f'{arm}.parquet', index=False)
    pool = pd.DataFrame(pools, columns=['query_id','positive_id','negative_id'])
    pool.to_parquet(out/'joint_pool.parquet',index=False)
    report = dict(train_sha256=digest, rows=len(f), queries=f.query_id.nunique(), eligible_queries=group_count,
                  flagged_E=int(low.sum()), flagged_S=int(high.sum()), masked_gte_inversions=removed,
                  old_pool=dict(old_types), new_pool=dict(new_types), new_pool_queries=int(pool.query_id.nunique()),
                  old_pool_queries=len(legacy), new_queries_with_four=int(pool.groupby('query_id').size().eq(4).sum()),
                  exposure=exposure, all_branch_repeat_draws=repeats)
    write_json(path('results/reports/es_round1_sampling.json'),report)
    print(report,flush=True)


if __name__ == '__main__':
    prepare()
