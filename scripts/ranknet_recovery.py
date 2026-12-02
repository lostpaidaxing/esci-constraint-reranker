"""Count repairs and regressions against each named RankNet reference on identical pairs."""
import numpy as np
import pandas as pd
from esci.ranknet_audit import correct


def recovery(pairs,prior_ok,now_ok):
    prior=np.asarray(prior_ok,bool)
    now=np.asarray(now_ok,bool)
    out={}
    for name,mask in [('all',np.ones(len(pairs),bool)),('ES',pairs.es.to_numpy())]:
        old,new=prior[mask],now[mask]
        fixed=int((~old&new).sum())
        damaged=int((old&~new).sum())
        misses=int((~old).sum())
        hits=int(old.sum())
        q=pairs.query_id.to_numpy()[mask][~old]
        per=pd.Series(new[~old].astype(float)).groupby(q).mean()
        out[name]=dict(wrong_before=misses,fixed=fixed,repair_rate=fixed/misses if misses else None,
            correct_before=hits,newly_wrong=damaged,damage_rate=damaged/hits if hits else None,
            net_correct_pairs=fixed-damaged,queries_with_misses=len(per),
            query_macro_repair_rate=float(per.mean()) if len(per) else None)
    return out


def compare_references(meta,pairs,predictions):
    models={arm:correct(meta,pred.score,pairs) for arm,pred in predictions.items()}
    refs={'historical_ordinary_ranknet':pairs.ordinary_correct,'historical_hard50_ranknet':pairs.old50_correct,
          'current_ordinary_ranknet':models['ranknet'],'initial_gte':pairs.was_correct}
    return {label:{arm:recovery(pairs,ok,after) for arm,after in models.items()} for label,ok in refs.items()}
