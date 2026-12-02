"""Paired serialized raw-text requests, both final models on the same physical GPU."""
import time
import numpy as np
import pandas as pd
import torch
from esci.common import write_json, sha256
from pathlib import Path
from transformers import AutoModelForSequenceClassification
from esci.model import load_tokenizer, tokenize
from esci.ranknet_evidence import ARMS, DATA, RESULT, WEIGHTS, LENGTH, base_dir, forward, model_for, order_candidates
from scripts.es_applicability import active


@torch.inference_mode()
def benchmark():
    tokenizer=load_tokenizer(base_dir())
    models={'initial':model_for('ranknet').eval()}
    margins={'initial':0.}
    for arm in ARMS:
        model=model_for(arm)
        state=torch.load(WEIGHTS/arm/'final.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(state['model'])
        models[arm]=model.eval()
        margins[arm]=state['margin']
        del state
    historical={'ordinary256':('/data/esci/models/gte-tuned','059c0fbfbd4a2f8ee139b7e0d37ce4f423a7e0a26ec8b1fd7fda72a9e9f961cf'),
                'old50':('/data/esci/models/gte-self-hard50','56ef6bc21394a0d99c688a475f065c5e7493f969af5bfcf75d79b9956a0fbb1d')}
    for name,(folder,expected) in historical.items():
        if name=='old50' and sha256(Path(folder)/'model.safetensors')!=expected:
            from safetensors.torch import load_file
            from esci.common import path
            archive=path('models/historical_hard50_last.safetensors')
            if sha256(archive)!='9295f10e3c3ff16ebb5de31e649c5981a8f5c94923689826480b9696291ae367':
                raise ValueError('Final hard50 checkpoint mismatch')
            model=model_for('ranknet')
            model.load_state_dict({k.removeprefix('encoder.'):v for k,v in load_file(str(archive)).items() if k.startswith('encoder.')})
            models['old50_final']=model.eval()
            margins['old50_final']=0.
            continue
        if sha256(Path(folder)/'model.safetensors')!=expected:
            raise ValueError(f'Historical checkpoint mismatch: {name}')
        models[name]=AutoModelForSequenceClassification.from_pretrained(folder,attn_implementation='sdpa').cuda().eval()
        margins[name]=0.
    requests=pd.read_parquet(DATA/'latency_requests.parquet')
    groups=[(str(q),str(g['query'].iloc[0]),g.product_text.tolist(),g.product_id.to_numpy())
            for q,g in requests.groupby('query_id',sort=False)]
    if len(groups)!=110 or any(len(g[2])!=20 for g in groups):
        raise ValueError('Latency benchmark requires 10 warmup and 100 timed requests of 20 candidates')
    records=[]
    for i,(qid,query,products,ids) in enumerate(groups):
        order_of_models=tuple(models)
        rotate=i%len(order_of_models)
        for arm in order_of_models[rotate:]+order_of_models[:rotate]:
            torch.cuda.synchronize()
            t=time.perf_counter()
            tokens=tokenize(tokenizer,[query]*len(products),products,256 if arm in historical or arm=='old50_final' else LENGTH,'cuda')
            values=forward(models[arm],tokens['input_ids']).cpu()
            features=active(query) if arm=='joint' else None
            order,gate,swapped=order_candidates(values,ids,features,margins[arm])
            result_ids=ids[order].tolist()
            torch.cuda.synchronize()
            elapsed=1000*(time.perf_counter()-t)
            if i>=10:
                records.append(dict(arm=arm,query_id=qid,ms=elapsed,gate=gate,swapped=swapped,first=result_ids[0]))
    frame=pd.DataFrame(records)
    frame.to_parquet(RESULT/'latency_requests.parquet',index=False)
    summary={}
    for arm,g in frame.groupby('arm'):
        summary[arm]={key:float(np.percentile(g.ms,k)) for key,k in [('p50_ms',50),('p95_ms',95),('p99_ms',99)]}
        summary[arm].update(mean_ms=float(g.ms.mean()),serial_queries_per_s=1000/float(g.ms.mean()),
                            gate_pass=int(g.gate.sum()),swaps=int(g.swapped.sum()))
    write_json(RESULT/'latency.json',dict(models=summary,model_selection='initial GTE and fixed final step for trained models',
        gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,length=LENGTH,
        candidates=20,warmup_per_model=10,measured_per_model=100,concurrency=1,
        includes='raw text tokenization, H2D, encoder and heads, D2H, gating, sort and return IDs'))
    print(summary,flush=True)


if __name__=='__main__':
    benchmark()
