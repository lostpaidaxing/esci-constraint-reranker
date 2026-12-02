import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
import numpy as np
from esci.common import path, write_json
from esci.model import load_tokenizer

tokenizer = load_tokenizer(path('models/minilm-base'))
frame = pd.read_parquet(path('data/processed/train.parquet')).sample(n=2000, random_state=42)
query_len = [len(x) for x in tokenizer(frame['query'].tolist(), add_special_tokens=False)['input_ids']]
product_len = [len(x) for x in tokenizer(frame.product_text.tolist(), add_special_tokens=False, verbose=False)['input_ids']]
lengths = np.minimum(query_len,48) + np.array(product_len) + 3
write_json('reports/token_audit.json', {'sample_rows':len(frame), 'sampling_seed':42,
    'query_truncated_at_48_rate': float(np.mean(np.array(query_len)>48)),
    'product_truncation_rate_at_256': float(np.mean(lengths>256)),
    'product_truncation_rate_at_384': float(np.mean(lengths>384)),
    'product_truncation_rate_at_512': float(np.mean(lengths>512)),
    'combined_token_p50_p95': np.quantile(lengths,[.5,.95]).tolist(),
    'note':'Measured after deterministic field word budgets. Missing trailing attributes are not conflicts.'})
print('Wrote reports/token_audit.json')
