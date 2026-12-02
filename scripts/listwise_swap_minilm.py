"""Matched short MiniLM continuations with fixed OOF swap weights at cutoff 10."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

KIT = Path(os.environ.get("ESCI_LISTWISE_KIT", "/data/esci/listwise-v1"))
sys.path.insert(0, str(KIT))
from esci.common import sha256
from esci.listwise import dump, measure
from esci.metrics import paired_bootstrap
from esci.model import Ranker, load_tokenizer, tokenize

ROOT = KIT.parent
CACHE = ROOT / "data/listwise_swap_minilm"
OUT = ROOT / "results/listwise_swap_minilm"
MODEL = ROOT / "models/listwise"
SEED = 137
N = 4096
ARMS = ("ce_control", "ce_swap")


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((KIT/"manifest.json").read_bytes())
    tokenizer = load_tokenizer(ROOT/"models/minilm-base")
    for split in ("train", "valid"):
        src = ROOT/"data/splits"/(split+".parquet")
        if sha256(src) != manifest[split]:
            raise ValueError("Unexpected "+split+" split")
        df = pd.read_parquet(src, columns=["example_id","query_id","query","product_id","product_text","gain","esci_label","slices"])
        if split == "train":
            ids = np.random.default_rng(SEED).choice(sorted(df.query_id.unique()), N, replace=False)
            df = df[df.query_id.isin(ids)]
            src_oof = KIT/"oof.parquet"
            if sha256(src_oof) != manifest["files"]["oof.parquet"]:
                raise ValueError("OOF checksum mismatch")
            df = df.merge(pd.read_parquet(src_oof, columns=["example_id","minilm"]), on="example_id", how="left", validate="one_to_one")
            if not np.isfinite(df.minilm).all():
                raise ValueError("Missing OOF scores")
        df = df.sort_values(["query_id","product_id"]).reset_index(drop=True)
        arrays = {k:np.lib.format.open_memmap(CACHE/f"{split}_{k}.npy",mode="w+",dtype=d,shape=(len(df),256))
                  for k,d in [("input_ids","int32"),("token_type_ids","uint8")]}
        lengths = []
        for start in range(0,len(df),128):
            part = df.iloc[start:start+128]
            tok = tokenize(tokenizer,part["query"].tolist(),part.product_text.tolist(),256,"cpu")
            lengths.extend(tok["attention_mask"].sum(1).tolist())
            for k,arr in arrays.items():
                arr[start:start+len(part),:tok[k].shape[1]] = tok[k].numpy()
        for arr in arrays.values(): arr.flush()
        df.drop(columns=["query","product_text"]).assign(length=lengths).to_parquet(CACHE/f"{split}.parquet",index=False)
    dump(CACHE/"ready.json",dict(seed=SEED,queries=N,train=manifest["train"],valid=manifest["valid"],oof=manifest["files"]["oof.parquet"]))
    print("CPU token cache ready",flush=True)


class Split:
    def __init__(self, name):
        self.df = pd.read_parquet(CACHE/f"{name}.parquet")
        self.arrays = {k:np.load(CACHE/f"{name}_{k}.npy",mmap_mode="r") for k in ("input_ids","token_type_ids")}
        self.lengths = self.df.length.to_numpy()
    def tokens(self, idx):
        lens = self.lengths[idx]
        width = int(lens.max())
        tokens = {k:torch.as_tensor(v[idx,:width],device="cuda",dtype=torch.long) for k,v in self.arrays.items()}
        tokens["attention_mask"] = (torch.arange(width,device="cuda")[None,:] < torch.as_tensor(lens,device="cuda")[:,None]).long()
        return tokens


def targets(group):
    gain = np.exp2(group.gain.to_numpy(dtype=float))-1
    order = np.argsort(-group.minilm.to_numpy(),kind="stable")
    discount = np.zeros(len(group))
    top = min(10,len(group))
    discount[order[:top]] = 1/np.log2(np.arange(top)+2.)
    idcg = np.sort(gain)[::-1][:top] @ np.sort(discount)[::-1][:top]
    weights = np.maximum(gain[:,None]-gain[None,:],0)*abs(discount[:,None]-discount[None,:])/max(idcg,1e-12)
    i,j = np.nonzero(weights)
    # Divide by eligible pair count. Keep the absolute swap impact in the auxiliary gradient.
    return gain/max(gain.sum(),1e-12), i, j, weights[i,j]/max(len(i),1)


def pack(groups, limit=80):
    batch,n=[],0
    for group in groups:
        if batch and n+len(group)>limit:
            yield batch
            batch,n=[],0
        batch.append(group)
        n+=len(group)
    if batch: yield batch


@torch.inference_mode()
def score(model, split):
    model.eval()
    scores=[]
    for start in range(0,len(split.df),64):
        idx=np.arange(start,min(start+64,len(split.df)))
        with torch.autocast("cuda",dtype=torch.bfloat16): logits=model(split.tokens(idx))[0]
        scores.extend(logits.float().cpu().tolist())
    return split.df[["example_id"]].assign(score=scores)


def train(gte_distill=False):
    assert (CACHE/"ready.json").is_file()
    trainset,valid=Split("train"),Split("valid")
    lookup=list(trainset.df.groupby("query_id",sort=True).indices.values())
    order=np.random.default_rng(SEED+1).permutation(len(lookup))
    ts={}
    for ix in lookup:
        raw=targets(trainset.df.iloc[ix])
        ts[int(ix[0])]=tuple(torch.as_tensor(x,device="cuda",dtype=torch.long if k in (1,2) else torch.float32) for k,x in enumerate(raw))
    parent=MODEL/"minilm_ce/best"
    source=ROOT/"results/listwise/minilm_ce"
    _,p0=measure(valid.df,pd.read_parquet(source/"valid_predictions.parquet"))
    experiment = "listwise_swap_minilm"
    arms = ARMS
    parent_step=json.loads((source/"best.json").read_bytes())["step"]
    soft_targets = {}
    if gte_distill:
        experiment = "minilm_ranknet_gte_distill"
        arms = ("ce_control","ce_gte_kl")
        parent=ROOT/"models/minilm-tuned"
        parent_step=json.loads((parent/"best_metrics.json").read_bytes())["step"]
        _,p0=measure(valid.df,pd.read_parquet(ROOT/"results/minilm_weight_average/ranknet_predictions.parquet"))
        manifest=json.loads((KIT/"manifest.json").read_bytes())
        assert sha256(KIT/"oof.parquet")==manifest["files"]["oof.parquet"]
        teachers=pd.read_parquet(KIT/"oof.parquet",columns=["example_id","gte"]).set_index("example_id",verify_integrity=True)
        scores=teachers.loc[trainset.df.example_id,"gte"].to_numpy()
        assert np.isfinite(scores).all()
        for ix in lookup:
            soft_targets[int(ix[0])]=torch.as_tensor(scores[ix],device="cuda",dtype=torch.float32).div(2).softmax(0)
    for arm in arms:
        out=ROOT/"results"/experiment/arm
        weights=ROOT/"models"/experiment/arm
        out.mkdir(parents=True,exist_ok=True)
        weights.mkdir(parents=True,exist_ok=True)
        if (out/"completion.json").exists():continue
        torch.manual_seed(SEED)
        model=Ranker(parent).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=3e-6,weight_decay=.01)
        spec=dict(parent_sha256=sha256(parent/"model.safetensors"),parent_step=parent_step,
                  seed=SEED,queries=N,lr=3e-6,swap_weight=1 if arm=="ce_swap" else 0,queries_per_update=16,updates=256,cutoff=10)
        if gte_distill:spec.update(temperature=2.,beta=.25 if arm=="ce_gte_kl" else 0.,oof_sha256=manifest["files"]["oof.parquet"])
        if (out/"config.json").exists() and json.loads((out/"config.json").read_bytes())!=spec:raise ValueError("Run configuration changed")
        dump(out/"config.json",spec)
        statefile=weights/"resume.pt"
        start=0
        if statefile.exists():
            state=torch.load(statefile,map_location="cpu",weights_only=True)
            model.load_state_dict(state["model"]);opt.load_state_dict(state["opt"]);start=state["step"]
            del state
        model.train()
        for u in range(start,256):
            torch.manual_seed(SEED+u)
            window=[lookup[i] for i in order[16*u:16*(u+1)]]
            opt.zero_grad(set_to_none=True)
            for block in pack(window):
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    logits=model(trainset.tokens(np.concatenate(block)))[0].float()
                loss=logits.new_zeros(())
                for x,idx in zip(logits.split([len(g) for g in block]),block):
                    p,i,j,w=ts[int(idx[0])]
                    loss=loss-(p*x.log_softmax(0)).sum()
                    if arm=="ce_swap":loss=loss+(w*F.softplus(x[j]-x[i])).sum()
                    if arm=="ce_gte_kl":
                        loss=loss+(.25*2**2)*F.kl_div((x/2).log_softmax(0),soft_targets[int(idx[0])],reduction="sum")
                (loss/16).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if (u+1)%32==0:
                print(arm,u+1,time.strftime("%T"),flush=True)
                stage=weights/"resume.tmp"
                torch.save(dict(step=u+1,model=model.state_dict(),opt=opt.state_dict()),stage)
                stage.replace(statefile)
        preds=score(model,valid)
        metrics,per=measure(valid.df,preds)
        model.save(weights/"final",load_tokenizer(parent))
        preds.to_parquet(out/"valid_predictions.parquet",index=False)
        per.to_parquet(out/"valid_per_query.parquet",index=False)
        report=dict(metrics=metrics,vs_parent=paired_bootstrap(p0,per))
        if arm!="ce_control":
            report["vs_matched_control"]=paired_bootstrap(pd.read_parquet(out.parent/"ce_control/valid_per_query.parquet"),per)
        dump(out/"completion.json",report)
        del model,opt
        torch.cuda.empty_cache()


if __name__=="__main__":
    torch.set_num_threads(3)
    if sys.argv[1]=="prepare":prepare()
    elif sys.argv[1]=="train":train()
    elif sys.argv[1]=="gte-distill":train(gte_distill=True)
    else:raise ValueError("Expected prepare or train")
