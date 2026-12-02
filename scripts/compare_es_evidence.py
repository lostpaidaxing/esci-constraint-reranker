"""Fixed-query paired comparisons, including full first-position label transitions."""
import numpy as np
import pandas as pd
from esci.common import path,write_json
from esci.evidence_rank import transitions


def per_query(frame,pred):
    d=frame.merge(pred[['example_id','score']],on='example_id',validate='one_to_one')
    if len(d)!=len(frame) or not np.isfinite(d.score).all(): raise ValueError('Invalid coverage')
    d=d.sort_values(['query_id','score','product_id'],ascending=[True,False,True])
    q=d.query_id
    pos=d.groupby('query_id').cumcount()+1
    disc=(pos<=10)/np.log2(1+pos)
    ideal=np.exp2(d.sort_values(['query_id','gain'],ascending=[True,False]).gain.to_numpy())-1
    denom=(disc*ideal).groupby(q).sum()
    ndcg=(disc*(np.exp2(d.gain)-1)).groupby(q).sum().div(denom.where(denom>0)).fillna(0)
    return ndcg,d.groupby('query_id').esci_label.first()


def diff(frame,baseline,new):
    a,b=per_query(frame,baseline)
    x,y=per_query(frame,new)
    d=(x-a).to_numpy()
    rng=np.random.default_rng(42)
    samples=[rng.choice(d,len(d)).mean() for _ in range(2000)]
    return dict(exp10_delta=float(d.mean()),ci95=np.quantile(samples,[.025,.975]).tolist(),**transitions(b,y,frame))


def run():
    root=path('results/runs/es_evidence')
    v=pd.read_parquet(path('data/es_evidence/valid_meta.parquet'))
    a=v[['example_id','anchor']].rename(columns={'anchor':'score'})
    fits={name:pd.read_parquet(root/name/'valid_predictions.parquet') for name in ('joint','control')}
    write_json(root/'comparison.json',dict(joint_vs_anchor=diff(v,a,fits['joint']),
               control_vs_anchor=diff(v,a,fits['control']),joint_vs_control=diff(v,fits['control'],fits['joint'])))

if __name__=='__main__':
    run()
