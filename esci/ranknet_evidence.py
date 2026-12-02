"""Full-data, matched GTE RankNet training with the historical self-mined 50% schedule."""
import argparse
import json
import math
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from .common import path, read_json, sha256, write_json
from .evidence_rank import Student, ATTR, bce_mask, fine_score, ids_batch, save
from .ranknet_audit import audit, correct, fixed_valid_pairs
from scripts.compare_es_evidence import diff
from scripts.ranknet_recovery import compare_references, recovery
from scripts.historical_scorecard import metrics

DATA=path('data/ranknet_evidence')
ES=path('data/es_evidence')
LENGTH=int(os.environ.get('ESCI_LENGTH','512'))
if LENGTH not in (256,512):
    raise ValueError('ESCI_LENGTH must be 256 or 512')
NAME=f'ranknet50_evidence_{LENGTH}'
RESULT=path(f'results/runs/{NAME}')
WEIGHTS=path(f'models/trained/{NAME}')
LOGS=path(f'logs/{NAME}')
ARMS=('ranknet','joint')


def base_dir():
    locations=[os.getenv('ESCI_BASE'),path('models/gte-reranker-modernbert-base'),'/data/esci/models/gte-base']
    for loc in filter(None,locations):
        if (Path(loc)/'model.safetensors').is_file():
            return Path(loc)
    raise FileNotFoundError('Set ESCI_BASE to the original GTE reranker directory')


def model_for(arm):
    if arm=='joint':
        model=Student(base_dir())
        torch.nn.init.zeros_(model.head.weight)
        torch.nn.init.zeros_(model.head.bias)
    else:
        model=AutoModelForSequenceClassification.from_pretrained(base_dir(),attn_implementation='sdpa')
    return model.cuda()


def forward(model,ids):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        if isinstance(model,Student):
            return model(ids)
        return model(input_ids=ids,attention_mask=ids.ne(model.config.pad_token_id)).logits.float()


def cached(model,tokens,ix):
    config=model.encoder.config if isinstance(model,Student) else model.config
    return forward(model,ids_batch(tokens,ix,config.pad_token_id,LENGTH,config.sep_token_id))


@torch.inference_mode()
def predict(model,tokens,ix=None):
    model.eval()
    if ix is None:
        ix=np.arange(len(tokens))
    return torch.cat([cached(model,tokens,ix[s:s+24]).cpu() for s in range(0,len(ix),24)])


def reference(split):
    out=RESULT/'reference'
    out.mkdir(parents=True,exist_ok=True)
    done=out/f'{split}_complete.json'
    if done.exists():
        return
    manifest=read_json(DATA/'manifest.json')
    if sha256(base_dir()/'model.safetensors')!=manifest['base_sha256']:
        raise ValueError('Initial model differs from the original GTE checkpoint')
    meta=pd.read_parquet(DATA/f'{split}_meta.parquet')
    tokens=np.load((DATA if split=='train' else ES)/f'{split}_tokens.npy',mmap_mode='r')
    scores=predict(model_for('ranknet'),tokens)[:,0].numpy()
    if len(scores)!=len(meta) or not np.isfinite(scores).all():
        raise ValueError('Invalid pre-training predictions')
    np.save(out/f'{split}_scores.npy',scores)
    if split=='valid':
        pairs=fixed_valid_pairs(meta,scores)
        baseline=pd.DataFrame(dict(example_id=meta.example_id,score=scores))
        write_json(out/'valid_metrics.json',metrics(meta,baseline))
    else:
        pairs=pd.read_parquet(DATA/'pool.parquet')
        labels=meta.esci_label.to_numpy()
        pairs['es']=(labels[pairs.pos]=='E')&(labels[pairs.neg]=='S')
        pairs['was_correct']=correct(meta,scores,pairs)
    pairs.to_parquet(out/f'{split}_audit_pairs.parquet',index=False)
    write_json(done,dict(rows=len(scores),pairs=len(pairs),length=LENGTH))


def order_candidates(outputs,pids,applicable,margin):
    scores=outputs[:,0].numpy()
    order=np.lexsort((np.asarray(pids,str),-scores))
    eligible=swapped=False
    if outputs.shape[1]>1 and len(order)>=2:
        a,b=order[:2]
        if scores[a]-scores[b]<=margin:
            h=outputs[[a,b]]
            eligible=bool((h[:,1].sigmoid()>=.8).all())
            if eligible:
                proposal=h[:,0]+fine_score(h,torch.as_tensor(applicable,dtype=torch.float32).expand(2,-1))
                swapped=bool(proposal[1]>proposal[0])
                if swapped:
                    order[:2]=[b,a]
    return order,eligible,swapped


def margin_for(model,tokens,meta):
    ids=np.flatnonzero(meta.calibration)
    vals=predict(model,tokens,ids)[:,0].numpy()
    items=pd.DataFrame({'q':meta.query_id.to_numpy()[ids],'s':vals})
    gaps=[np.diff(np.sort(g.s.to_numpy())[-2:])[0] for _,g in items.groupby('q') if len(g)>=2]
    return float(np.quantile(gaps,.25))


def validate(model,arm,train_tokens,meta,v,vt,scope):
    start=time.monotonic()
    scope.mkdir(parents=True,exist_ok=True)
    joint=arm=='joint'
    margin=margin_for(model,train_tokens,meta) if joint else 0.
    outputs=predict(model,vt)
    active=np.load(ES/'valid_active.npy')
    ids=v.product_id.to_numpy()
    ranks=np.empty(len(v),dtype=np.int32)
    allowed=swaps=0
    for indices in v.groupby('query_id',sort=False).indices.values():
        order,eligible,changed=order_candidates(outputs[indices],ids[indices],active[indices[0]],margin)
        ranks[indices[order]]=np.arange(1,len(indices)+1)
        allowed+=eligible
        swaps+=changed
    pred=pd.DataFrame(dict(example_id=v.example_id,score=-ranks,raw_score=outputs[:,0].numpy()))
    raw=pred[['example_id','raw_score']].rename(columns={'raw_score':'score'})
    pred.to_parquet(scope/'predictions.parquet',index=False)
    summary=dict(system=metrics(v,pred),main_head=metrics(v,raw),margin=margin,gate_pass=allowed,
                 swaps=swaps,seconds=time.monotonic()-start)
    fixed=pd.read_parquet(RESULT/'reference/valid_audit_pairs.parquet')
    current=correct(v,pred.score,fixed)
    stage={name:recovery(fixed,fixed[field],current) for name,field in
           [('ordinary256','ordinary_correct'),('old50','old50_correct'),('initial','was_correct')]}
    write_json(scope/'historical_recovery.json',stage)
    write_json(scope/'metrics.json',summary)
    return summary


def evidence_loss(model,tokens,pairs,chosen,cfs,cf_tokens,active,attrs):
    p=pairs.iloc[chosen]
    n=len(p)
    ix=np.r_[p.pos,p.neg]
    out=cached(model,tokens,ix)
    applicability=torch.as_tensor(active[chosen],device='cuda')
    detail=fine_score(out,torch.cat((applicability,applicability)))
    targets=torch.cat((torch.ones(n,device='cuda'),torch.zeros(n,device='cuda')))
    loss=.1*F.binary_cross_entropy_with_logits(out[:,2],targets)+.05*bce_mask(out[:,3:],attrs[ix])
    loss+=.1*F.softplus(detail[n:]-detail[:n]).mean()
    parents=np.flatnonzero(np.isin(chosen,cfs.index))
    if len(parents) and LENGTH==256:
        cf_rows=cfs.loc[p.iloc[parents].index,'cf_row'].to_numpy()
        # Position 255 can be replaced by SEP during truncation.
        visible=(cf_tokens[cf_rows,:255]!=tokens[p.iloc[parents].pos.to_numpy(),:255]).any(1)
        parents=parents[visible]
    if len(parents):
        sub=p.iloc[parents]
        ch=cached(model,cf_tokens,cfs.loc[sub.index,'cf_row'].to_numpy())
        counter=fine_score(ch,applicability[parents])
        k=torch.as_tensor(sub['attr'].to_numpy()+3,device='cuda')
        attr_logit=ch.gather(1,k[:,None]).flatten()
        loss+=.05*(F.softplus(counter-detail[parents]).mean()+F.softplus(attr_logit).mean())
    return loss


def train(arm):
    result,weights,logs=RESULT/arm,WEIGHTS/arm,LOGS/arm
    for folder in (result,weights,logs):
        folder.mkdir(parents=True,exist_ok=True)
    if (result/'completion.json').exists():
        return
    torch.manual_seed(42)
    meta=pd.read_parquet(DATA/'train_meta.parquet')
    valid=pd.read_parquet(DATA/'valid_meta.parquet')
    tokens=np.load(DATA/'train_tokens.npy',mmap_mode='r')
    vt=np.load(ES/'valid_tokens.npy',mmap_mode='r')
    if arm=='ranknet':
        tokens=np.load(DATA/'ordinary_tokens.npz')['tokens']
    plan=pd.read_parquet(DATA/('ordinary_plan.parquet' if arm=='ranknet' else 'plan.parquet'))
    epochs=[e[['pos','neg']].to_numpy() for _,e in plan.groupby('epoch',sort=True)]
    pairs=pd.read_parquet(DATA/'pairs.parquet')
    cfs=pd.read_parquet(ES/'counterfactuals.parquet').reset_index(names='cf_row').set_index('pair')
    cf_tokens=np.load(ES/'cf_tokens.npy',mmap_mode='r')
    active=np.load(DATA/'pair_active.npy')
    labels=torch.as_tensor(meta.esci_label.map({'E':3,'S':2,'C':1,'I':0}).to_numpy(),device='cuda')
    attrs=torch.as_tensor(meta[ATTR].to_numpy(),device='cuda')
    joint=arm=='joint'
    model=model_for(arm)
    base=torch.tensor(np.load(RESULT/'reference/train_scores.npy'),device='cuda') if joint else None
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
    steps_per_epoch=math.ceil(len(epochs[0])/64)
    total=steps_per_epoch*2
    scheduler=get_linear_schedule_with_warmup(optimizer,int(.1*total),total)
    ck=weights/'resume.pt'
    start=0
    best=-1.
    if ck.exists():
        state=torch.load(ck,map_location='cpu',weights_only=True)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        torch.cuda.set_rng_state(state['rng'])
        start,best=state['step'],state['best']
        del state
    rng=np.random.default_rng(42)
    schedules=[np.array_split(rng.permutation(len(pairs)),steps_per_epoch) for _ in epochs]
    clock=time.monotonic()
    for t in range(start,total):
        epoch,offset=divmod(t,steps_per_epoch)
        batch=epochs[epoch][64*offset:64*(offset+1)]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for micro in np.array_split(batch,math.ceil(len(batch)/8)):
            ix=micro.T.flatten()
            out=cached(model,tokens,ix)
            pos,neg=out[:,0].chunk(2)
            loss=F.softplus(neg-pos).mean()
            if joint:
                z=torch.stack((pos,neg),1)
                reference_scores=base[ix].reshape(2,-1).T
                kl=F.kl_div((z/2).log_softmax(1),(reference_scores/2).softmax(1),reduction='batchmean')*4
                loss=loss+.5*kl+.1*bce_mask(out[:,1],labels[ix].ne(0))+.05*bce_mask(out[:,3:],attrs[ix])
                conflict=(attrs[ix,:3]==0).any(1)|(attrs[ix,3]==1)
                mask=(labels[ix]==1)&conflict
                loss+=.025*(F.softplus(out[:,2])*mask).sum()/mask.sum().clamp_min(1)
            (loss*(len(micro)/len(batch))).backward()
        chosen=schedules[epoch][offset]
        if joint and len(chosen):
            evidence_loss(model,tokens,pairs,chosen,cfs,cf_tokens,active,attrs).backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        step=t+1
        if step==1 or step%10==0:
            print(dict(step=step,total=total,grad=float(norm),seconds=time.monotonic()-clock),flush=True)
        evaluate=step%500==0 or step%steps_per_epoch==0
        if evaluate:
            summary=validate(model,arm,tokens,meta,valid,vt,result/f'step_{step}')
            value=summary['system']['exp10']
            if value>best:
                best=value
                save(dict(model=model.state_dict(),step=step,margin=summary['margin']),weights/'best.pt')
                write_json(result/'best.json',dict(step=step,exp10=best))
            print('validation',step,value,flush=True)
        if step%100==0 or evaluate:
            save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                 rng=torch.cuda.get_rng_state(),step=step,best=best),ck)
    scope=result/f'step_{total}'
    summary=read_json(scope/'metrics.json')
    save(dict(model=model.state_dict(),step=total,margin=summary['margin']),weights/'final.pt')
    # Only final-step training-pool accuracy is interpreted as memorization.
    tokens=np.load(DATA/'train_tokens.npy',mmap_mode='r')
    old=pd.read_parquet(RESULT/'reference/train_audit_pairs.parquet')
    if arm=='ranknet':
        old['drawn']=np.load(DATA/'ordinary_pool_seen.npy')
    unique=np.unique(old[['pos','neg']].to_numpy())
    values=np.full(len(meta),np.nan)
    values[unique]=predict(model,tokens,unique)[:,0].numpy()
    write_json(result/'train_pool_accuracy.json',audit(meta,old,values,training=True))
    pd.DataFrame(dict(example_id=meta.example_id.to_numpy()[unique],score=values[unique])).to_parquet(
        result/'train_pool_predictions.parquet',index=False)
    write_json(result/'completion.json',dict(steps=total,length=LENGTH,training_pool='final main head'))


def compare():
    v=pd.read_parquet(DATA/'valid_meta.parquet')
    pairs=pd.read_parquet(RESULT/'reference/valid_audit_pairs.parquet')
    initial=np.load(RESULT/'reference/valid_scores.npy')
    before=pd.DataFrame(dict(example_id=v.example_id,score=initial))
    summary={}
    for selection in ('final','best'):
        preds={}
        record={}
        for arm in ARMS:
            source=RESULT/arm
            step=read_json(source/('completion.json' if selection=='final' else 'best.json'))[
                'steps' if selection=='final' else 'step']
            scope=source/f'step_{step}'
            pred=pd.read_parquet(scope/'predictions.parquet')
            assert pred.example_id.equals(v.example_id)
            preds[arm]=pred
            if arm=='ranknet':
                pairs['current_ranknet_correct']=correct(v,pred.score,pairs)
                pairs[['positive_id','negative_id','current_ranknet_correct']].to_parquet(
                    RESULT/f'{selection}_control_pair_decisions.parquet',index=False)
            record[arm]=dict(step=step,metrics=read_json(scope/'metrics.json'),
                before_after=diff(v,before,pred),audit=audit(v,pairs,pred.score),
                main_head_audit=audit(v,pairs,pred.raw_score))
        record['joint_minus_ranknet']=diff(v,preds['ranknet'],preds['joint'])
        ordinary=v[['example_id','ordinary256']].rename(columns={'ordinary256':'score'})
        record['joint_vs_historical_ordinary256']=diff(v,ordinary,preds['joint'])
        record['historical_ordinary_pair_accuracy']=audit(v,pairs,v.ordinary256)
        record['historical_50_pair_accuracy']=audit(v,pairs,v.old50)
        record['repairs_by_reference']=compare_references(v,pairs,preds)
        summary[selection]=record
    write_json(RESULT/'comparison.json',summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['reference-train','reference-valid','compare','ranknet_hard50',*ARMS])
    args=parser.parse_args()
    if args.action.startswith('reference-'):
        reference(args.action.split('-')[1])
    elif args.action=='compare':
        compare()
    else:
        train(args.action)
