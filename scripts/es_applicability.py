"""Query-only attribute applicability, aligned by candidate ID."""
import os
import re
import numpy as np
import pandas as pd
from esci.common import path
from scripts.prepare_es_evidence import signals, NEG

BRANDS=set('samsung lenovo dell canon epson logitech dewalt nike adidas philips sony panasonic brother makita sandisk kingston seagate toshiba nintendo'.split())

def active(query):
    query=query.lower()
    model,spec=signals(query)
    return [bool(set(re.findall('[a-z]+',query))&BRANDS),len(model)==1,len(spec)==1,bool(NEG.search(query))]

def main():
    out=path('data/es_evidence')
    for split in ('train','valid'):
        frame=pd.read_parquet(path(f'data/processed/{split}.parquet'),columns=['example_id','query'])
        frame=frame.set_index('example_id')
        meta=pd.read_parquet(out/f'{split}_meta.parquet',columns=['example_id'])
        queries=frame.loc[meta.example_id,'query']
        flags={q:active(q) for q in queries.unique()}
        np.save(out/f'{split}_active.npy',np.array([flags[q] for q in queries],dtype='float32'))
    if not (out/'valid_tokens.npy').exists():
        os.link(path('data/es_round1/valid_tokens.npy'),out/'valid_tokens.npy')

if __name__=='__main__':
    main()
