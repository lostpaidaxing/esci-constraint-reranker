"""Prepare the two ordinary (zero mined-pair sampling) RankNet epochs."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from esci.common import path

def main():
    full=path('data/es_round1')
    dest=path('data/ranknet_evidence')
    p=pd.read_parquet(full/'ordinary.parquet')
    assert not p.hard.any()
    pool=pd.read_parquet(dest/'pool.parquet')
    meta=pd.read_parquet(full/'train_meta.parquet',columns=['example_id'])
    index=pd.Index(meta.example_id)
    keys=pd.MultiIndex.from_arrays([index.get_indexer(pool.positive_id),index.get_indexer(pool.negative_id)])
    np.save(dest/'ordinary_pool_seen.npy',keys.isin(pd.MultiIndex.from_frame(p[['pos','neg']])))
    used=np.unique(p[['pos','neg']].to_numpy())
    for k in ['pos','neg']:
        p[k]=np.searchsorted(used,p[k])
    gen=torch.Generator().manual_seed(42)
    rows=[]
    for _,e in p.groupby('epoch',sort=True):
        batches=DataLoader(range(len(e)),batch_size=64,shuffle=True,generator=gen)
        rows.append(e.iloc[torch.cat(list(batches)).numpy()])
    pd.concat(rows,ignore_index=True).to_parquet(dest/'ordinary_plan.parquet',index=False)
    np.savez_compressed(dest/'ordinary_tokens.npz',tokens=np.load(full/'train_tokens.npy',mmap_mode='r')[used])
if __name__=='__main__':
    main()
