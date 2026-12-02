"""Score an unlabeled query and its supplied candidates with the trained reranker."""
import argparse
import json

import pandas as pd
import torch

from .common import FIELDS, clean, path, product_text, read_json
from .model import Ranker, load_tokenizer
from .train import predict


def candidate_frame(request):
    query = request.get('query')
    candidates = request.get('candidates')
    if not isinstance(query, str) or not clean(query):
        raise ValueError('Provide a nonempty query string')
    if not isinstance(candidates, list) or not candidates:
        raise ValueError('Provide a nonempty candidates list')
    rows = []
    seen = set()
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError('Each candidate must be an object')
        pid = candidate.get('product_id')
        if not isinstance(pid, str) or not pid.strip() or pid in seen:
            raise ValueError('Each candidate needs a unique nonempty string product_id')
        for field in FIELDS:
            if candidate.get(field) is not None and not isinstance(candidate[field], str):
                raise ValueError(f'{field} must be a string or null')
        text = product_text(candidate)
        if not text:
            raise ValueError(f'Missing product text for {pid}')
        seen.add(pid)
        rows.append(dict(example_id=pid, query=clean(query), product_text=text,
                         product_title=clean(candidate.get('product_title')),
                         product_brand=clean(candidate.get('product_brand')), query_id='request'))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', default='examples/baofeng_usb_charger.json')
    ap.add_argument('--model', default='runs/e0_3060_seed42_v2/best')
    ap.add_argument('--fusion-model', help='Optional trained LambdaMART correction file')
    ap.add_argument('--device', choices=['cpu', 'cuda'], default=None)
    ap.add_argument('--precision', choices=['fp32', 'fp16', 'bf16'],
                    help='Default: CUDA fp16, CPU fp32. Use bf16 to reproduce the fine-tuned GTE validation run.')
    ap.add_argument('--top-k', type=int, default=5)
    args = ap.parse_args()
    if args.top_k < 1:
        ap.error('--top-k must be positive')
    frame = candidate_frame(read_json(args.input))
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    precision = args.precision or ('fp16' if device.type == 'cuda' else 'fp32')
    if device.type == 'cpu' and precision != 'fp32':
        ap.error('CPU scoring uses fp32')
    if device.type == 'cuda' and precision == 'bf16' and not torch.cuda.is_bf16_supported():
        ap.error('bf16 is unsupported on the selected GPU')
    torch.set_num_threads(4)
    model = Ranker(path(args.model)).to(device)
    scores = predict(model, load_tokenizer(path(args.model)), frame, 32, 256, device, precision)
    if args.fusion_model:
        from lightgbm import Booster
        from .fusion import corrected_scores, features
        booster = Booster(model_file=str(path(args.fusion_model)))
        scores['score'] = corrected_scores(booster, features(frame, scores.score))
    ranked = frame[['example_id', 'product_title']].merge(scores, on='example_id', validate='one_to_one')
    ranked = ranked.sort_values(['score', 'example_id'], ascending=[False, True]).head(args.top_k)
    ranked = ranked.rename(columns={'example_id': 'product_id'})
    ranked.insert(0, 'rank', range(1, len(ranked) + 1))
    print(json.dumps(dict(query=frame['query'].iloc[0], candidate_count=len(frame),
                          results=ranked.to_dict('records')), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
