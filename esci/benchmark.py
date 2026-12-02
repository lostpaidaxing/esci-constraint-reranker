"""Single-request latency with tokenization included, fixed supplied candidate count."""
import argparse
import time
import numpy as np
import pandas as pd
import torch
from .common import path, write_json
from .model import Ranker, load_tokenizer
from .train import predict

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='models/minilm-base')
    ap.add_argument('--candidates', type=int, default=20)
    ap.add_argument('--requests', type=int, default=30)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--output', default='reports/latency_3060.json')
    args = ap.parse_args()
    frame = pd.read_parquet(path('data/processed/valid.parquet'))
    batches = [g.head(args.candidates) for _,g in frame.groupby('query_id') if len(g) >= args.candidates][:args.requests]
    if not batches:
        raise ValueError('No queries with enough candidates')
    device = torch.device(args.device)
    torch.set_num_threads(4)
    model = Ranker(path(args.model)).to(device)
    tokenizer = load_tokenizer(path(args.model))
    precision = 'fp16' if device.type == 'cuda' else 'fp32'
    for _ in range(3):
        predict(model,tokenizer,batches[0],args.candidates,256,device,precision)
    if device.type == 'cuda':
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    elapsed = []
    for batch in batches:
        started = time.perf_counter()
        predict(model,tokenizer,batch,args.candidates,256,device,precision)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        elapsed.append(time.perf_counter() - started)
    report = {'model': args.model, 'device': str(device), 'precision': precision, 'max_length': 256,
        'gpu': torch.cuda.get_device_name() if device.type == 'cuda' else None,
        'requests': len(batches), 'candidates_per_request': args.candidates,
        'p50_ms': float(np.quantile(elapsed,.5)*1000), 'p95_ms': float(np.quantile(elapsed,.95)*1000),
        'sequential_requests_per_second': len(elapsed)/sum(elapsed),
        'peak_allocated_mb': torch.cuda.max_memory_allocated()/2**20 if device.type == 'cuda' else None,
        'includes': 'tokenization + model + CPU result transfer; excludes network and model loading',
        'scope': 'single client; not a concurrent production throughput test'}
    write_json(args.output, report); print(report)

if __name__ == '__main__':
    main()
