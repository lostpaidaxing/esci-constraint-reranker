"""Fixed 50/50 parameter average and score-fusion diagnostic on frozen validation."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/data/esci")
sys.path.insert(0, str(ROOT / "listwise-v1"))
from esci.common import sha256
from esci.listwise import dump, measure
from esci.metrics import paired_bootstrap
from esci.model import Ranker, load_tokenizer
from listwise_swap_minilm import Split, score


def main():
    torch.set_num_threads(4)
    out = ROOT / "results/minilm_weight_average"
    out.mkdir(parents=True, exist_ok=True)
    valid = Split("valid")
    original = ROOT / "models/minilm-tuned"
    ce = ROOT / "models/listwise/minilm_ce/best"
    parents = {"ranknet":original, "ce":ce}
    hashes = {n:sha256(p/"model.safetensors") for n,p in parents.items()}
    for name in ["tokenizer.json","vocab.txt"]:
        assert sha256(original/name) == sha256(ce/name)
    assert valid.df.example_id.is_unique and valid.df.query_id.nunique()==2089 and len(valid.df)==41757
    a,b = Ranker(original).cuda().eval(),Ranker(ce).cuda().eval()
    pred_a,pred_b = score(a,valid),score(b,valid)
    assert pred_a.example_id.equals(pred_b.example_id)
    with torch.no_grad():
        state_a,state_b=a.encoder.state_dict(),b.encoder.state_dict()
        assert state_a.keys()==state_b.keys()
        for k,v in state_a.items():
            w=state_b[k]
            assert v.shape==w.shape and v.dtype==w.dtype
            if v.is_floating_point(): v.lerp_(w,0.5)
            else: assert torch.equal(v,w)
    pred_avg=score(a,valid)
    # Separate two-forward reference. Scale scores inside each query before averaging.
    norm=[]
    for pred in (pred_a,pred_b):
        groups=pred.score.groupby(valid.df.query_id)
        norm.append((pred.score-groups.transform("mean"))/groups.transform("std",ddof=0).clip(lower=1e-8))
    pred_mix=pred_a.assign(score=(norm[0]+norm[1])/2)
    report={"split":"valid","weight_fraction_ce":0.5,"precision":"bf16","parents_sha256":hashes,"models":{}}
    for n,p in [("ranknet",pred_a),("ce",pred_b),("weight_average",pred_avg),("score_average",pred_mix)]:
        metrics,per=measure(valid.df,p)
        if n=="ranknet":baseline=per
        report["models"][n]={"metrics":metrics,"vs_ranknet":paired_bootstrap(baseline,per)}
        p.to_parquet(out/(n+"_predictions.parquet"),index=False)
        print(n,metrics["ndcg@5"],metrics["ndcg@10"],flush=True)
    a.save(ROOT/"models/minilm_weight_average",load_tokenizer(original))
    dump(out/"report.json",report)


if __name__=="__main__":main()
