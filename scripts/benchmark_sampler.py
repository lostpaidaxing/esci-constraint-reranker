import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import time
import pandas as pd
from esci.train import Pairs
from esci.common import path, write_json

f = pd.read_parquet(path('data/processed/train.parquet'))
d = Pairs(f,42)
t = time.perf_counter()
samples = [d[i] for i in range(1000)]
elapsed = time.perf_counter()-t
write_json('reports/sampler_performance.json', {'samples':1000,'elapsed_seconds':elapsed,
    'seconds_per_sample':elapsed/1000,'training_queries':len(d.groups),
    'old_measurement':{'samples':50,'elapsed_seconds':6.445197900058702,
                       'note':'Measured while first training attempt was running; not a controlled speedup comparison'},
    'equivalence':'Regression test confirms exact sampled IDs for two epochs on fixed synthetic data'})
print(f'1000 samples: {elapsed:.4f}s',flush=True)
