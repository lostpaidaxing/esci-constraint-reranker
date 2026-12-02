"""Final-step matched hard-sampling comparisons and single-card serving latency."""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from esci.common import path, write_json
from esci import ranknet_evidence as run
from esci.model import tokenize, load_tokenizer
from esci.ranknet_audit import correct
from scripts.ranknet_recovery import recovery
from scripts.compare_es_evidence import diff
from scripts.historical_scorecard import metrics
from scripts.es_applicability import active


@torch.inference_mode()
def main():
    v=pd.read_parquet(run.DATA/'valid_meta.parquet')
    pairs=pd.read_parquet(run.RESULT/'reference/valid_audit_pairs.parquet')
    requests=pd.read_parquet(run.DATA/'latency_requests.parquet')
    tok=load_tokenizer(run.base_dir())
    models={}
    values={}
    quality={}
    curves={}
    for length in (256,512):
        for arm in ('ranknet_hard50','joint'):
            key=f'{arm}_{length}'
            root=path(f'results/runs/ranknet50_evidence_{length}')
            model=run.model_for(arm).eval()
            if length==256 and arm=='ranknet_hard50':
                checkpoint=path('models/historical_hard50_last.safetensors')
                weights=load_file(str(checkpoint))
                model.load_state_dict({k.removeprefix('encoder.'):w for k,w in weights.items() if k.startswith('encoder.')})
                tokens=np.load(run.ES/'valid_tokens.npy',mmap_mode='r')
                assert run.LENGTH==256
                scores=run.predict(model,tokens)[:,0].numpy()
                margin=0.
                curves[key]={f.stem:json.loads(f.read_text())['ndcg@10'] for f in path('data/historical_hard50_curve').glob('*.json')}
            else:
                state=torch.load(path(f'models/trained/ranknet50_evidence_{length}/{arm}/final.pt'),map_location='cpu',weights_only=True)
                model.load_state_dict(state['model'])
                margin=state['margin']
                del state
                p=pd.read_parquet(root/arm/'step_2350/predictions.parquet').set_index('example_id',verify_integrity=True)
                scores=p.loc[v.example_id,'score'].to_numpy()
                curves[key]={f.parent.name:json.loads(f.read_text())['system']['linear10'] for f in (root/arm).glob('step_*/metrics.json')}
            models[key]=(model,margin,length,arm)
            values[key]=pd.DataFrame(dict(example_id=v.example_id,score=scores))
            quality[key]=metrics(v,values[key])
    comparisons={}
    for length in (256,512):
        a,b=(values[f'{arm}_{length}'] for arm in ('ranknet_hard50','joint'))
        comparisons[str(length)]=dict(ranking=diff(v,a,b),pair_repairs=recovery(pairs,correct(v,a.score,pairs),correct(v,b.score,pairs)))
    elapsed={k:[] for k in models}
    for i,(_,g) in enumerate(requests.groupby('query_id',sort=False)):
        keys=list(models)
        for k in keys[i%4:]+keys[:i%4]:
            m,margin,length,arm=models[k]
            query=g['query'].iloc[0]
            texts=g.product_text.tolist()
            ids=g.product_id.to_numpy()
            torch.cuda.synchronize()
            start=time.perf_counter()
            inp=tokenize(tok,[query]*len(g),texts,length,'cuda')
            out=run.forward(m,inp['input_ids']).cpu()
            order,_,_=run.order_candidates(out,ids,active(query) if arm=='joint' else None,margin)
            ids[order].tolist()
            torch.cuda.synchronize()
            if i>=10: elapsed[k].append(1000*(time.perf_counter()-start))
    dest=path('results/runs/hard50_matrix')
    dest.mkdir(parents=True,exist_ok=True)
    for k,p in values.items(): p.to_parquet(dest/f'{k}.parquet',index=False)
    write_json(dest/'comparison.json',dict(steps=2350,seed=42,quality=quality,by_length=comparisons,
        linear_ndcg10_trajectories=curves,latency_ms={k:dict(zip(['p50','p95','p99'],np.percentile(x,[50,95,99]).tolist())) for k,x in elapsed.items()}))

if __name__=='__main__': main()
