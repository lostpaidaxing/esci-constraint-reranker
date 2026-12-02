"""Build portable GTE 512-token inputs on the local CPU, in original split order."""
from esci.common import path, sha256, write_json
import numpy as np
import pandas as pd
from transformers import AutoTokenizer


def main():
    model = path('models/gte-reranker-modernbert-base')
    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True)
    out = path('data/es_round1')
    out.mkdir(exist_ok=True)
    assert len(tokenizer) < 65536
    for split in ('train', 'valid'):
        source = path(f'data/processed/{split}.parquet')
        cols = ['example_id', 'query_id', 'product_id', 'esci_label', 'gain', 'slices']
        frame = pd.read_parquet(source, columns=cols + ['query', 'product_text'])
        dest = out / f'{split}_tokens.npy'
        tmp = dest.with_suffix('.tmp.npy')
        cache = np.lib.format.open_memmap(tmp, mode='w+', dtype='uint16', shape=(len(frame), 512))
        query = {s: tokenizer.decode(tokenizer.encode(s, add_special_tokens=False)[:48],
                                     skip_special_tokens=True) for s in frame['query'].unique()}
        for start in range(0, len(frame), 512):
            batch = frame.iloc[start:start + 512]
            ids = tokenizer(batch['query'].map(query).tolist(), batch.product_text.tolist(),
                            padding='max_length', max_length=512, truncation='only_second',
                            return_tensors='np')['input_ids']
            cache[start:start + len(batch)] = ids
        cache.flush()
        del cache
        tmp.replace(dest)
        frame[cols].to_parquet(out / f'{split}_meta.parquet', index=False)
        write_json(out / f'{split}_source.json', dict(source_sha256=sha256(source),
                   tokenizer_sha256=sha256(model/'tokenizer.json'), rows=len(frame), max_length=512))
        print(split, len(frame), flush=True)


if __name__ == '__main__':
    main()
