"""Check that a saved checkpoint reproduces a fixed validation subset."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
from esci.common import path, write_json

run = path('runs/e0_3060_seed42_v2')
full = pd.read_parquet(run/'valid_predictions.parquet')
check = pd.read_parquet(run/'reload_check.parquet')
assert check.example_id.is_unique and len(check) > 0
joined = check.merge(full, on='example_id', suffixes=('_reload', '_saved'), validate='one_to_one')
assert len(joined) == len(check)
assert np.isfinite(joined[['score_reload', 'score_saved']].to_numpy()).all()
max_diff = float((joined.score_reload - joined.score_saved).abs().max())
# FP16 batch padding/shape changes may alter scores slightly.
assert np.allclose(joined.score_reload, joined.score_saved, atol=0.03, rtol=0.002)
a = pd.read_parquet(run/'valid_per_query.parquet')
b = pd.read_parquet(run/'reload_check_per_query.parquet')
q = b.merge(a, on='query_id', suffixes=('_reload', '_saved'), validate='one_to_one')
assert len(q) == len(b) == 10
report = {'rows': len(joined), 'queries': len(q), 'max_absolute_score_difference': max_diff,
          'max_absolute_ndcg10_difference': float((q['ndcg@10_reload']-q['ndcg@10_saved']).abs().max()),
          'score_atol': 0.03, 'score_rtol': 0.002, 'passed': True}
write_json('reports/e0_reload_check.json', report)
print(report)
