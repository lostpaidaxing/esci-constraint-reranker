"""Frozen CE@256 anchor, short CE@512 continuation and gated top-two replay."""
import argparse
import json
import math
import os
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from .common import path, write_json
from scripts.historical_scorecard import metrics

DATA=path('data/es_evidence')
BASE=path('models/trained/listwise/gte_ce')
ATTR=['brand','model','spec','exclusion']


def save(obj,file):
    tmp=file.with_suffix('.tmp')
    torch.save(obj,tmp)
    os.replace(tmp,file)


class Student(nn.Module):
    def __init__(self, base=BASE):
        super().__init__()
        self.encoder=AutoModelForSequenceClassification.from_pretrained(base,attn_implementation='sdpa')
        self.head=nn.Linear(self.encoder.config.hidden_size,6)

    def forward(self,ids):
        mask=ids.ne(self.encoder.config.pad_token_id)
        out=self.encoder(input_ids=ids,attention_mask=mask,output_hidden_states=True)
        pooled=(out.hidden_states[-1]*mask.unsqueeze(-1)).sum(1,dtype=torch.float32)/mask.sum(1,keepdim=True)
        return torch.cat([out.logits,self.head(pooled)],1).float()


def ids_batch(cache,ix,pad,limit=512,sep=None):
    vals=cache[ix,:limit].copy()
    if limit<512:
        cut=cache[ix,limit]!=pad
        vals[cut,-1]=sep
    width=np.flatnonzero((vals!=pad).any(0))[-1]+1
    return torch.as_tensor(vals[:,:width].copy(),dtype=torch.long,device='cuda')


def encode(model,cache,indices,chunk=8):
    outputs=[]
    for start in range(0,len(indices),chunk):
        ids=ids_batch(cache,indices[start:start+chunk],model.encoder.config.pad_token_id)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            outputs.append(checkpoint(model,ids,use_reentrant=False) if model.training else model(ids))
    return torch.cat(outputs)


@torch.inference_mode()
def anchor():
    dest=DATA/'anchor_train.npy'
    if dest.exists(): return
    print('Caching frozen training scores on the first GPU.',flush=True)
    model=AutoModelForSequenceClassification.from_pretrained(BASE,attn_implementation='sdpa').cuda().eval()
    tokens=np.load(DATA/'train_tokens.npy',mmap_mode='r')
    values=[]
    for i in range(0,len(tokens),32):
        ix=np.arange(i,min(i+32,len(tokens)))
        ids=ids_batch(tokens,ix,model.config.pad_token_id,256,model.config.sep_token_id)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            values.extend(model(input_ids=ids,attention_mask=ids.ne(model.config.pad_token_id)).logits[:,0].float().cpu().tolist())
    tmp=DATA/'anchor_train.tmp.npy'
    np.save(tmp,np.asarray(values,dtype='float32'))
    os.replace(tmp,dest)


def fine_score(out,applicable):
    acts=out[:,3:].sigmoid()
    satisfaction=torch.cat([acts[:,:3],1-acts[:,3:]],1)
    signed=((2*satisfaction-1)*applicable).sum(1)/applicable.sum(1).clamp_min(1)
    return .5*(2*out[:,2].sigmoid()-1)+.25*signed


def bce_mask(logit,truth):
    present=truth.ge(0)
    losses=F.binary_cross_entropy_with_logits(logit,truth.clamp_min(0).float(),reduction='none')
    return (losses*present).sum()/present.sum().clamp_min(1)


def transitions(before,after,frame):
    # Separate opportunities with an E in the candidate list from all S-at-one queries.
    has_e=frame.esci_label.eq('E').groupby(frame.query_id).any().reindex(before.index)
    target=(before=='S') & has_e
    def fraction(x,den):
        a,b=int(x.sum()),int(den.sum())
        return dict(count=a,denominator=b,rate=a/b if b else None)
    grade={'E':3,'S':2,'C':1,'I':0}
    return dict(all_query_top1_downgrade=fraction(after.map(grade)<before.map(grade),before.notna()),
                es_repair=fraction(target & after.eq('E'),target),
                all_s_to_e=fraction(before.eq('S') & after.eq('E'),before.eq('S')),
                loss_of_exact=fraction(before.eq('E') & after.ne('E'),before.eq('E')),
                e_to_i=fraction(before.eq('E') & after.eq('I'),before.eq('E')),
                matrix=pd.crosstab(before,after).reindex(index=list('ESCI'),columns=list('ESCI'),fill_value=0).to_dict('index'))


@torch.inference_mode()
def replay(model,arm,margin,result):
    model.eval()
    v=pd.read_parquet(DATA/'valid_meta.parquet')
    cache=np.load(DATA/'valid_tokens.npy',mmap_mode='r')
    order=v.sort_values(['query_id','anchor','product_id'],ascending=[True,False,True])
    position=order.groupby('query_id').cumcount()+1
    ranks=pd.Series(position.to_numpy(),index=order.index)
    tops=order[position<=2].groupby('query_id').indices
    short=order[position<=2]
    ambiguous=[]
    for ix in tops.values():
        if len(ix)==2:
            a,b=short.index[ix]
            if v.anchor[a]-v.anchor[b]<=margin:
                ambiguous.append((a,b))
    candidates=np.asarray(ambiguous,dtype=int).reshape(-1,2)
    changed=[]
    allowed=0
    if len(candidates):
        flat=candidates.flatten()
        out=encode(model,cache,flat,16)
        base=torch.as_tensor(v.anchor.to_numpy()[flat],device='cuda')
        correction=(out[:,0]-base).clamp(-.25,.25)
        if arm=='joint':
            active=torch.as_tensor(np.load(DATA/'valid_active.npy')[flat],device='cuda')
            correction+=fine_score(out,active)
        proposed=(base+correction).reshape(-1,2)
        gate=(out[:,1].sigmoid().reshape(-1,2)>=.80).all(1)
        allowed=int(gate.sum())
        changed=candidates[(gate & (proposed[:,1]>proposed[:,0])).cpu().numpy()]
        for a,b in changed: ranks[a],ranks[b]=2,1
    pred=pd.DataFrame(dict(example_id=v.example_id,score=-ranks.reindex(v.index).to_numpy(dtype=float)))
    basepred=v[['example_id','anchor']].rename(columns={'anchor':'score'})
    before=order.groupby('query_id').esci_label.first()
    after=v.assign(score=pred.score).sort_values(['query_id','score'],ascending=[True,False]).groupby('query_id').esci_label.first()
    summary=dict(anchor=metrics(v,basepred),system=metrics(v,pred),changes=transitions(before,after,v),
                 margin=margin,close_pairs=len(candidates),gate_pass=allowed,swaps=len(changed))
    pred.to_parquet(result/'valid_predictions.parquet',index=False)
    write_json(result/'metrics.json',summary)


def run(arm):
    torch.manual_seed(42)
    model=Student().cuda()
    cache=np.load(DATA/'train_tokens.npy',mmap_mode='r')
    cf_cache=np.load(DATA/'cf_tokens.npy',mmap_mode='r')
    meta=pd.read_parquet(DATA/'train_meta.parquet')
    pairs=pd.read_parquet(DATA/'pairs.parquet')
    cfs=pd.read_parquet(DATA/'counterfactuals.parquet').reset_index(names='idx').set_index('pair')
    labels=torch.tensor(meta.esci_label.map({'I':0,'C':1,'S':2,'E':3}).to_numpy(),device='cuda')
    attrs=torch.tensor(meta[ATTR].to_numpy(),device='cuda')
    active=torch.tensor(np.load(DATA/'train_active.npy'),device='cuda')
    base=torch.tensor(np.load(DATA/'anchor_train.npy'),device='cuda')
    groups=[g.index.to_numpy() for _,g in meta[meta.main_list].groupby('query_id')]
    rng=np.random.default_rng(42)
    rng.shuffle(groups)
    total=math.ceil(len(groups)/8)
    evidence=np.array_split(rng.permutation(len(pairs)),total)
    # Fixed threshold from training anchor scores only.
    base_cpu=base.cpu().numpy()
    margins=[np.diff(np.sort(base_cpu[g])[-2:])[0] for g in groups if len(g)>=2]
    margin=float(np.quantile(margins,.25))
    gain=torch.tensor([0.,.01,.1,1.],device='cuda')
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-6,weight_decay=.01)
    sched=get_linear_schedule_with_warmup(optimizer,25,total)
    result=path(f'results/runs/es_evidence/{arm}')
    weights=path(f'models/trained/es_evidence/{arm}')
    logs=path(f'logs/es_evidence/{arm}')
    for folder in (result,weights,logs): folder.mkdir(parents=True,exist_ok=True)
    if (result/'completion.json').exists(): return
    checkpoint_file=weights/'resume.pt'
    start=0
    if checkpoint_file.exists():
        s=torch.load(checkpoint_file,map_location='cpu',weights_only=True)
        model.load_state_dict(s['model'])
        optimizer.load_state_dict(s['optimizer'])
        sched.load_state_dict(s['scheduler'])
        start=s['step']
        torch.cuda.set_rng_state(s['rng'])
        del s
    for step in range(start,total):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        lists=groups[8*step:8*step+8]
        indices=np.concatenate(lists)
        out=encode(model,cache,indices)
        listloss=out.new_zeros(())
        offset=0
        for g in lists:
            scores=out[offset:offset+len(g),0]
            offset+=len(g)
            gains=torch.exp2(gain[labels[g]])-1
            ce=-(gains/gains.sum().clamp_min(1e-8)*scores.log_softmax(0)).sum()
            kl=F.kl_div((scores/2).log_softmax(0),(base[g]/2).softmax(0),reduction='sum')*4
            listloss+=(ce+.5*kl)/len(lists)
        related=bce_mask(out[:,1],labels[indices].ne(0))
        loss=listloss+.1*related
        aux=out.new_zeros(())
        if arm=='joint':
            aux=.05*bce_mask(out[:,3:],attrs[indices])
            conflict=(attrs[indices,:3]==0).any(1)|(attrs[indices,3]==1)
            c=(labels[indices]==1)&conflict
            if c.any():
                aux+=.025*F.softplus(out[c,2]).mean()
        # Release activation graphs between list and pair backward passes.
        (loss+aux).backward()
        chosen=evidence[step]
        if arm=='joint' and len(chosen):
            p=pairs.iloc[chosen]
            n=len(p)
            ix=np.r_[p.pos,p.neg]
            h=encode(model,cache,ix)
            cent=torch.cat([torch.ones(n,device='cuda'),torch.zeros(n,device='cuda')])
            boundary=F.binary_cross_entropy_with_logits(h[:,2],cent)
            detail=fine_score(h,active[ix])
            aux2=.1*boundary+.05*bce_mask(h[:,3:],attrs[ix])+.1*F.softplus(detail[n:]-detail[:n]).mean()
            parents=[j for j,idx in enumerate(chosen) if idx in cfs.index]
            if parents:
                subset=p.iloc[parents]
                ch=encode(model,cf_cache,cfs.loc[subset.index,'idx'].to_numpy())
                new_score=fine_score(ch,active[subset.pos.to_numpy()])
                columns=torch.as_tensor(subset['attr'].to_numpy()+3,device='cuda')
                changed_logit=ch.gather(1,columns[:,None]).squeeze(1)
                aux2+=.05*(F.softplus(new_score-detail[parents]).mean()+F.softplus(changed_logit).mean())
            aux2.backward()
            aux=aux.detach()+aux2.detach()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        sched.step()
        if step==0 or (step+1)%10==0:
            record=dict(step=step+1,main=float(loss.detach()),aux=float(aux.detach()),grad=float(norm))
            print(record,flush=True)
            with (logs/'training.jsonl').open('a') as f: f.write(json.dumps(record)+'\n')
        if (step+1)%50==0 or step+1==total:
            save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=sched.state_dict(),
                      rng=torch.cuda.get_rng_state(),step=step+1),checkpoint_file)
    save(model.state_dict(),weights/'final.pt')
    replay(model,arm,margin,result)
    write_json(result/'completion.json',dict(steps=total,seed=42,anchor_length=256,student_length=512,
               lr=2e-6,margin=margin,related_threshold=.8,selection='fixed_final_step'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=['anchor','control','joint'])
    args=parser.parse_args()
    if args.arm=='anchor': anchor()
    else: run(args.arm)
