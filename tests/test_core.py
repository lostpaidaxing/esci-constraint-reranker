import math
import numpy as np
import pandas as pd
import pytest
from esci.common import ASPECTS, product_text, query_key
from esci.data import assign_splits
from esci.metrics import ndcg, evaluate, paired_bootstrap
from esci.annotations import validate_response
from esci.train import Pairs
from esci.train import visible_attribute_labels
import torch

def test_ndcg_uses_linear_gains_and_zero_policy():
    expected = (.1 + 1 / math.log2(3)) / (1 + .1 / math.log2(3))
    assert ndcg([1,.1,0], [0,1,-1], ['a','b','c'], 2) == pytest.approx(expected)
    assert ndcg([0,0], [1,0], ['a','b'], 10) == 0
    assert ndcg([1,.1], [1,0], ['a','b'], 10) == 1
    assert ndcg([1,0], [0,0], ['a','b'], 1) == 1

def test_evaluate_rejects_missing_and_duplicate_candidates():
    f = pd.DataFrame({'example_id':['a','b'], 'query_id':['q','q'], 'product_id':['x','y'], 'gain':[1,0]})
    with pytest.raises(ValueError):
        evaluate(f, pd.DataFrame({'example_id':['a'], 'score':[1]}))
    with pytest.raises(ValueError):
        evaluate(f, pd.DataFrame({'example_id':['a','a'], 'score':[1,0]}))

def test_query_split_never_separates_normalized_duplicates():
    f = pd.DataFrame({'query':['Phone Case',' phone   case ','other','third','leak','LEAK'],
                      'split':['train','train','train','train','train','test']})
    out, quarantine = assign_splits(f)
    assert len(quarantine) == 1
    assert out.groupby('query_key').split.nunique().max() == 1
    assert out[out.split.eq('test')]['query'].tolist() == ['LEAK']
    out2, _ = assign_splits(f)
    pd.testing.assert_frame_equal(out, out2)

def test_pairs_never_cross_queries_or_equal_grades():
    f = pd.DataFrame({'example_id':list('abcdef'), 'query_id':['q']*3+['r']*3,
                      'gain':[1,.1,0,1,.01,0]})
    ds = Pairs(f,42, pairs_per_query=30)
    for a,b in ds:
        assert a['query_id'] == b['query_id']
        assert a['gain'] > b['gain']

def test_fast_sampler_preserves_original_random_pairs():
    f = pd.DataFrame({'example_id':list('abcdef'), 'query_id':['q']*3+['r']*3,
                      'gain':[1,.1,0,1,.01,0]})
    ds = Pairs(f,42,pairs_per_query=20)
    for epoch in [0,1]:
        ds.epoch = epoch
        for index in range(len(ds)):
            rng = np.random.default_rng(42+epoch*10000019+index)
            indices = ds.groups[index//20]
            i = int(rng.choice(indices))
            eligible = indices[f.iloc[indices].gain.to_numpy()!=f.iloc[i].gain]
            j = int(rng.choice(eligible))
            if f.iloc[i].gain < f.iloc[j].gain:
                i,j=j,i
            a,b=ds[index]
            assert (a['example_id'],b['example_id'])==(f.iloc[i].example_id,f.iloc[j].example_id)

def test_attribute_evidence_and_unknown():
    req = {'example_id':'a','query':'phone case','product_text':'A phone case'}
    response = {'example_id':'a','review_status':'approved','teacher_model':'test','prompt_version':'v1',
                'attributes': {a:{'status':'not_applicable'} for a in ASPECTS}}
    response['attributes']['product_type'] = {'status':'match','query_evidence':'case','product_evidence':'case'}
    assert validate_response(response,req)['labels'] == [0,-100,-100,-100]
    response['attributes']['brand'] = {'status':'unknown'}
    assert validate_response(response,req)['labels'][1] == 2
    response['attributes']['brand'] = {'status':'conflict','query_evidence':'made up','product_evidence':'case'}
    with pytest.raises(ValueError):
        validate_response(response,req)

def test_paired_bootstrap_aligns_queries():
    a = pd.DataFrame({'query_id':['q','r'],'ndcg@10':[.2,.4]})
    b = pd.DataFrame({'query_id':['r','q'],'ndcg@10':[.5,.3]})
    result = paired_bootstrap(a,b,repeats=100)
    assert result['delta_b_minus_a'] == pytest.approx(.1)
    assert result['ci95'] == pytest.approx([.1,.1])

def test_product_cleaning_keeps_compatibility_and_negation():
    text = product_text({'product_title':'<b>Not for iPhone 14 Pro</b>', 'product_description':'128GB &amp; 6.1 inch'})
    assert 'Not for iPhone 14 Pro' in text
    assert '128GB & 6.1 inch' in text

def test_truncated_attribute_evidence_is_masked():
    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            return {'case':[4], 'model14':[6], 'model15':[7]}[text]
    rows = [{'example_id':'a'}]
    annotations = {'a': {'labels':[1,-100,-100,-100],
                        'evidence':[{'query_evidence':'case','product_evidence':'model15'},{},{},{}]}}
    tokens = {'input_ids':torch.tensor([[2,4,3,6,3]]), 'token_type_ids':torch.tensor([[0,0,0,1,1]])}
    assert visible_attribute_labels(rows,annotations,tokens,Tokenizer()).tolist() == [[-100]*4]
    annotations['a']['evidence'][0]['product_evidence'] = 'model14'
    assert visible_attribute_labels(rows,annotations,tokens,Tokenizer()).tolist() == [[1,-100,-100,-100]]
