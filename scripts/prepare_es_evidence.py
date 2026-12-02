"""Mine explicit textual agreement/conflict; validation labels never enter mining."""
from collections import Counter
import re
import numpy as np
import pandas as pd
from esci.common import path, write_json
from esci.model import load_tokenizer, tokenize

# One unambiguous model code or one scalar quantity per kind; abstain on ranges and bundles.
MODEL = re.compile(r'\b(?=[a-z0-9-]*[a-z])(?=[a-z0-9-]*\d)[a-z]{1,6}-?\d{2,6}[a-z]{0,3}\b',re.I)
SPEC = re.compile(r'(?<![\w./-])(\d+(?:\.\d+)?)\s*(gb|tb|ml|mm|cm|oz|inch(?:es)?|count|pack)\b',re.I)
NEG = re.compile(r'\b(?:without|no)\s+(battery|batteries|sugar|latex|fragrance|needle|needles)\b',re.I)
ALT = re.compile(r'\b(?:compatible|fits?|replacement|universal|adapter|assorted|various|bundle|or)\b|\d\s*[-–x×/]\s*\d',re.I)
ATTR = ['brand','model','spec','exclusion']
UNITS = {'inches':'inch'}
def signals(text):
    models = {m.group().lower() for m in MODEL.finditer(text) if not SPEC.fullmatch(m.group())}
    specs = {(float(m[1]),UNITS.get(m[2].lower(),m[2].lower())):m.group() for m in SPEC.finditer(text)}
    return models,specs


def labels(query,title,brand,brands):
    y=[-1]*4
    # Only compare brand when the catalogue field and the title both name it.
    if ALT.search(query+' '+title):
        return y,{}
    if len(brands)==1 and len(brand)>=3 and re.search(r'(?<!\w)'+re.escape(brand)+r'(?!\w)',title):
        y[0]=int(brand in brands)
    qm,qs=signals(query)
    tm,ts=signals(title)
    values={}
    if len(qm)==len(tm)==1:
        a,b=next(iter(qm)),next(iter(tm))
        if re.match('[a-z]+',a)[0]==re.match('[a-z]+',b)[0]:
            y[1]=int(a==b)
            values[1]=b
    if len(qs)==len(ts)==1:
        a,b=next(iter(qs)),next(iter(ts))
        if a[1]==b[1]:
            y[2]=int(a==b)
            values[2]=ts[b]
    m=NEG.search(query)
    if m:
        term=re.escape(m[1])
        ok=re.search(r'\b(?:without|no)\s+'+term+r'\b',title)
        bad=re.search(r'\b(?:with|includes)\s+'+term+r'\b',title)
        if bool(ok)!=bool(bad):
            y[3]=int(bool(bad))  # 1 means a prohibited attribute is present.
    return y,values


def main():
    source=path('data/processed/train.parquet')
    cols=['example_id','query_id','query','esci_label','product_brand','product_title','product_text']
    f=pd.read_parquet(source,columns=cols)
    rng=np.random.default_rng(42)
    chosen=rng.choice(sorted(f.query_id.unique()),4096,replace=False)
    lists=f[f.query_id.isin(chosen)].copy()
    # Conservative brand lexicon; avoid generic single-word and short dictionary brand names.
    lex={'samsung','lenovo','dell','canon','epson','logitech','dewalt','nike','adidas','philips',
         'sony','panasonic','brother','makita','sandisk','kingston','seagate','toshiba','nintendo'}
    out=path('data/es_evidence')
    out.mkdir(exist_ok=True)
    pairs=[]
    synthetic=[]
    unknown=np.full((len(f),4),-1,dtype=np.int8)
    tok=load_tokenizer(path('models/trained/listwise/gte_ce'))
    for q,g in f.groupby('query_id',sort=True):
        query=str(g['query'].iloc[0]).lower()
        brands=set(re.findall(r'[a-z]+',query)) & lex
        if not (brands or MODEL.search(query) or SPEC.search(query) or NEG.search(query)):
            continue
        values={}
        for r in g.itertuples():
            title=str(r.product_title).lower()
            if len(title.split())>85 or len(query.split())>30:
                continue
            y,values[r.Index]=labels(query,title,str(r.product_brand).lower(),brands)
            unknown[r.Index]=y
        candidates=[]
        for e in g.index[g.esci_label=='E']:
            for s in g.index[g.esci_label=='S']:
                for k in range(4):
                    good=int(k!=3)
                    if unknown[e,k]==good and unknown[s,k]==1-good and not any(
                        unknown[e,j]==int(j==3) for j in range(4) if unknown[e,j]>=0):
                        candidates.append((e,s,k))
        if not candidates:
            continue
        used=set()
        for idx in rng.permutation(len(candidates)):
            e,s,k=candidates[idx]
            if (e,s) in used:
                continue
            used.add((e,s))
            pairs.append((q,e,s,k))
            if k in (1,2):
                a,b=values[e][k],values[s][k]
                product=f.product_text.iloc[e]
                pat=r'(?<!\w)'+re.escape(a)+r'(?!\w)'
                # Mutate only a clean original with no competing mentions of the same kind.
                field=1 if k==2 else 0
                if len(signals(product)[field])==1 and re.search(pat,product,re.I) and not ALT.search(product):
                    changed=re.sub(pat,lambda _: b,product,flags=re.I)
                    original_title=str(f.product_title.iloc[e]).lower()
                    altered=re.sub(pat,lambda _:b,original_title,flags=re.I)
                    check,_=labels(query,altered,str(f.product_brand.iloc[e]).lower(),brands)
                    if check[k]==0:
                        synthetic.append((len(pairs)-1,str(f.loc[e,'query']),changed,a,b))
            if len(used)==4:
                break
    if not pairs:
        raise ValueError('No evidence-supported pairs')
    pairs=pd.DataFrame(pairs,columns=['query_id','pos','neg','attr'])
    chosen_rows=np.unique(np.r_[lists.index,pairs.pos,pairs.neg])
    lookup=pd.Series(np.arange(len(chosen_rows)),index=chosen_rows)
    raw=path('data/es_round1')
    real_tokens=np.load(raw/'train_tokens.npy',mmap_mode='r')
    # The auxiliary signal must be visible in the model input. Only accept synthetic changes
    # with different encoded text and with the replaced value visible on the product side.
    synthetic_tokens=[]
    cf=[]
    for parent,query,changed,a,b in synthetic:
        ids=tokenize(tok,[query],[changed],512,'cpu')['input_ids'][0].numpy()
        visible=tok.decode(ids[list(ids).index(tok.sep_token_id)+1:],skip_special_tokens=True)
        if not re.search(r'(?<!\w)'+re.escape(b)+r'(?!\w)',visible,re.I):
            continue
        orig=real_tokens[pairs.pos.iloc[parent]]
        padded=np.full(512,tok.pad_token_id,dtype=np.uint16)
        padded[:len(ids)]=ids
        if not np.array_equal(orig,padded):
            cf.append(dict(pair=parent,old=a,new=b))
            synthetic_tokens.append(padded)
    train=f.iloc[chosen_rows][['example_id','query_id','esci_label']].copy()
    train['main_list']=train.query_id.isin(chosen)
    train[ATTR]=unknown[chosen_rows]
    for c in ('pos','neg'):
        pairs[c]=pairs[c].map(lookup)
    train.to_parquet(out/'train_meta.parquet',index=False)
    pairs.to_parquet(out/'pairs.parquet',index=False)
    pd.DataFrame(cf,columns=['pair','old','new']).to_parquet(out/'counterfactuals.parquet',index=False)
    np.save(out/'train_tokens.npy',real_tokens[chosen_rows])
    np.save(out/'cf_tokens.npy',np.asarray(synthetic_tokens,dtype=np.uint16).reshape(-1,512))
    valid=pd.read_parquet(raw/'valid_meta.parquet')
    pred=pd.read_parquet(path('results/runs/listwise/gte_ce/valid_predictions.parquet'))
    valid=valid.merge(pred,validate='one_to_one',on='example_id',how='left').rename(columns={'score':'anchor'})
    if valid.anchor.isna().any(): raise ValueError('Incomplete baseline')
    valid.to_parquet(out/'valid_meta.parquet',index=False)
    summary=dict(main_queries=len(chosen),main_candidates=len(lists),train_rows=len(train),
                 verified_by_rule_pairs=len(pairs),pair_queries=pairs.query_id.nunique(),
                 attr_pairs={ATTR[k]:int(v) for k,v in pairs.attr.value_counts().items()},
                 counterfactuals=len(cf),valid_rows=len(valid),valid_queries=valid.query_id.nunique())
    print(summary,flush=True)
    write_json(out/'manifest.json',summary)


if __name__=='__main__':
    main()
