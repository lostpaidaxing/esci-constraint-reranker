import numpy as np
import pandas as pd

from esci.fusion import features


def test_constraint_mentions_and_query_local_percentiles():
    rows = pd.DataFrame({
        'query_id': ['a', 'a', 'b'],
        'query': ['A20 3 pack'] * 2 + ['A10e case'],
        'product_title': ['A20 3-pack case', 'A20 2 pack case', 'A20 case'],
        'product_brand': ['', '', ''],
    })
    x = features(rows, np.array([1, 2, -4]))
    assert x.measure_exact.tolist() == [1, 0, 0]
    assert x.measure_other_value.tolist() == [0, 1, 0]
    assert x.model_coverage.tolist() == [1, 1, 0]
    assert x.neural_percentile.tolist() == [.5, 1, 1]
