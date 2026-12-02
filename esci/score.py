import argparse
import time
import pandas as pd
import torch
from .common import path, read_json, sha256, write_json
from .metrics import evaluate
from .model import Ranker, load_tokenizer
from .train import predict

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--data-dir', default='data/processed')
    ap.add_argument('--split', choices=['train','valid','test'], default='valid')
    ap.add_argument('--allow-test', action='store_true')
    ap.add_argument('--fold', type=int, choices=[0,1])
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--precision', default='fp16', choices=['fp32','fp16','bf16'])
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--max-length', type=int, default=256)
    ap.add_argument('--max-queries', type=int)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    if args.split == 'test' and not args.allow_test:
        raise ValueError('Final test is locked. Use --allow-test only after model selection.')
    source = path(args.data_dir) / f'{args.split}.parquet'
    frame = pd.read_parquet(source)
    if args.fold is not None:
        if args.split != 'train':
            raise ValueError('Fold scoring is only defined on the training partition')
        provenance = read_json(path(args.model).parent / 'provenance.json')
        if provenance['exclude_fold'] != args.fold or provenance['train_sha256'] != sha256(source):
            raise ValueError('Not a matching out-of-fold checkpoint')
        frame = frame[frame.fold.eq(args.fold)].copy()
        if set(frame.query_id) & set(provenance['training_query_ids']):
            raise ValueError('OOF leakage: scored query was used in training')
    if args.max_queries:
        frame = frame[frame.query_id.isin(sorted(frame.query_id.unique())[:args.max_queries])]
    if not len(frame):
        raise ValueError('Empty scoring partition')
    output = path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(path(args.model))
    device = torch.device(args.device)
    torch.set_num_threads(4)
    model = Ranker(path(args.model)).to(device)
    started = time.perf_counter()
    predictions = predict(model, tokenizer, frame, args.batch_size, args.max_length, device, args.precision)
    predictions.to_parquet(output, index=False)
    summary, per_query = evaluate(frame, predictions)
    summary.update({'wall_seconds': time.perf_counter() - started, 'model': args.model,
                    'split': args.split, 'fold': args.fold, 'data_sha256': sha256(source),
                    'max_queries': args.max_queries, 'max_length': args.max_length, 'precision': args.precision})
    write_json(output.with_suffix('.json'), summary)
    per_query.to_parquet(output.with_name(output.stem + '_per_query.parquet'), index=False)
    print(summary, flush=True)

if __name__ == '__main__':
    main()
