"""Paired before/after accuracy on frozen training and held-out query-product pairs."""
import numpy as np
import pandas as pd


def correct(meta, scores, pairs):
    pos, neg = pairs.pos.to_numpy(), pairs.neg.to_numpy()
    pids = meta.product_id.to_numpy()
    delta = np.asarray(scores)[pos] - np.asarray(scores)[neg]
    if not np.isfinite(delta).all():
        raise ValueError('Missing audit scores')
    return (delta>0) | ((delta==0) & (pids[pos]<pids[neg]))


def fixed_valid_pairs(meta,initial):
    chunks=[]
    gains=meta.gain.to_numpy()
    labels=meta.esci_label.to_numpy()
    for q,indices in meta.groupby('query_id').indices.items():
        a,b=np.where(gains[indices,None]>gains[indices][None,:])
        p,n=indices[a],indices[b]
        chunks.append(pd.DataFrame(dict(query_id=q,pos=p,neg=n,es=(labels[p]=='E')&(labels[n]=='S'))))
    d=pd.concat(chunks,ignore_index=True)
    d['positive_id']=meta.example_id.to_numpy()[d.pos]
    d['negative_id']=meta.example_id.to_numpy()[d.neg]
    d['was_correct']=correct(meta,initial,d)
    d['old50_correct']=correct(meta,meta.old50,d)
    d['ordinary_correct']=correct(meta,meta.ordinary256,d)
    return d


def audit(meta,pairs,scores,training=False):
    before=pairs.was_correct.to_numpy()
    after=correct(meta,scores,pairs)
    subsets={'all': np.ones(len(pairs),bool),'initial_misses':~before,'initial_correct':before}
    if training:
        subsets['seen_during_training']=pairs.drawn.to_numpy()
    else:
        subsets['ordinary_ranknet_misses']=~pairs.ordinary_correct.to_numpy()
        if 'current_ranknet_correct' in pairs:
            subsets['current_ranknet_misses']=~pairs.current_ranknet_correct.to_numpy()
            subsets['current_ranknet_correct']=pairs.current_ranknet_correct.to_numpy()
        subsets['old50_misses']=~pairs.old50_correct.to_numpy()
        subsets['both_missed']=subsets['old50_misses'] & ~before
    report={}
    for key,subset in subsets.items():
        for suffix,mask in [('',subset),('_ES',subset & pairs.es.to_numpy())]:
            b,a=before[mask],after[mask]
            queries=pairs.query_id.to_numpy()[mask]
            means=pd.Series(a.astype(float)).groupby(queries).mean()
            report[key+suffix]=dict(pairs=len(a),queries=len(means),before_correct=int(b.sum()),
                after_correct=int(a.sum()),corrected=int((~b&a).sum()),newly_wrong=int((b&~a).sum()),
                before_accuracy=float(b.mean()) if len(b) else None,after_accuracy=float(a.mean()) if len(a) else None,
                query_macro_after=float(means.mean()) if len(a) else None)
    return report
