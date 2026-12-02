"""Compare saved first-pass GTE rankings against the two MiniLM baselines."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from esci.common import path, write_json
from esci.metrics import paired_bootstrap


def main():
    folder = path('runs/v2_gte_zero')
    frame = pd.read_parquet(path('data/processed/valid.parquet'), columns=[
        'query_id','query','example_id','product_id','product_title','esci_label','slices'])

    def first(predictions):
        preds = pd.read_parquet(predictions, columns=['example_id','score'])
        if set(preds.example_id) != set(frame.example_id):
            raise ValueError('Incomplete predictions')
        scored = frame.merge(preds, on='example_id', validate='one_to_one')
        return scored.sort_values(['query_id','score','product_id'], ascending=[True,False,True]
                                  ).drop_duplicates('query_id').set_index('query_id')

    top = first(folder/'valid_predictions.parquet')
    new = pd.read_parquet(folder/'valid_predictions_per_query.parquet')
    report = {}
    for name, prefix, per_file in [
        ('pretrained_minilm', 'b1_pretrained', 'valid_predictions_per_query.parquet'),
        ('domain_trained_minilm', 'e0_3060_seed42_v2', 'valid_per_query.parquet')]:
        source = path('runs')/prefix
        old = pd.read_parquet(source/per_file)
        old_top = first(source/'valid_predictions.parquet').reindex(top.index)
        gained = old_top.esci_label.ne('E') & top.esci_label.eq('E')
        lost = old_top.esci_label.eq('E') & top.esci_label.ne('E')
        cases = {}
        for label, mask in [('gained_exact',gained), ('lost_exact',lost)]:
            examples = []
            for qid in top.index[mask][:3]:
                fields = ['product_id','product_title','esci_label']
                examples.append({'query':top.at[qid,'query'], 'old':old_top.loc[qid,fields].to_dict(),
                                 'new':top.loc[qid,fields].to_dict()})
            cases[label] = examples
        slice_counts = {}
        for tag in ['model_number_query','specification_query','accessory_query','other']:
            membership = top.slices.fillna('').str.split('|').map(lambda tags: tag in tags) if tag != 'other' else top.slices.fillna('').eq('')
            slice_counts[tag] = dict(queries=int(membership.sum()), gained=int((membership & gained).sum()),
                                     lost=int((membership & lost).sum()))
        report[name] = dict(v2_minus_reference=paired_bootstrap(old,new), slice_counts=slice_counts,
                            old_exact_at_1=int(old_top.esci_label.eq('E').sum()),
                            new_exact_at_1=int(top.esci_label.eq('E').sum()),
                            gained_exact=int(gained.sum()), lost_exact=int(lost.sum()), cases=cases)
    write_json(folder/'paired_comparison.json',report)


if __name__ == '__main__':
    main()
