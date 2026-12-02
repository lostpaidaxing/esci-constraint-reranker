"""Same-field latency for GTE CE, zero-shot Qwen3-Reranker-4B and their score fusion."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from qwen_esci_score import PREFIX, SUFFIX, TASK


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gte', default='models/listwise/gte_ce/best')
    ap.add_argument('--qwen', default='/data/Qwen--Qwen3-Reranker-4B/snapshots/master')
    ap.add_argument('--data', default='data/splits/valid.parquet')
    ap.add_argument('--output', default='results/checks/qwen_gte_fusion_latency.json')
    ap.add_argument('--kit', default='listwise-v1')
    ap.add_argument('--weight', type=float, default=.4)
    ap.add_argument('--length', type=int, default=256)
    ap.add_argument('--qwen-length', type=int, default=1024)
    ap.add_argument('--requests', type=int, default=100)
    ap.add_argument('--include-top5', action='store_true')
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.kit).resolve()))
    from esci.listwise import dump
    from esci.model import Ranker, load_tokenizer, tokenize

    torch.set_num_threads(4)
    valid = pd.read_parquet(args.data)
    pools = [i for i in valid.groupby('query_id', sort=True).indices.values() if len(i) >= 20]
    requests = [valid.iloc[pools[i][:20]] for i in np.random.default_rng(42).permutation(len(pools))[:args.requests]]
    gte, gte_tok = Ranker(args.gte).cuda().eval(), load_tokenizer(args.gte)
    qwen_tok = AutoTokenizer.from_pretrained(args.qwen, local_files_only=True, padding_side='left')
    qwen = AutoModelForCausalLM.from_pretrained(args.qwen, local_files_only=True, torch_dtype=torch.bfloat16,
                                               attn_implementation='sdpa').cuda().eval()
    prefix, suffix = [qwen_tok.encode(s, add_special_tokens=False) for s in (PREFIX, SUFFIX)]
    yes, no = [qwen_tok.convert_tokens_to_ids(x) for x in ('yes', 'no')]

    def gte_scores(rows):
        tokens = tokenize(gte_tok, rows['query'].tolist(), rows.product_text.tolist(), args.length, 'cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return gte(tokens)[0].float().cpu()

    def qwen_scores(rows):
        texts = [f'<Instruct>: {TASK}\n<Query>: {q}\n<Document>: {d}' for q, d in zip(rows['query'], rows.product_text)]
        ids = qwen_tok(texts, add_special_tokens=False, truncation=True, max_length=args.qwen_length-len(prefix)-len(suffix)).input_ids
        batch = qwen_tok.pad({'input_ids': [prefix+x+suffix for x in ids]}, padding=True, return_tensors='pt').to('cuda')
        logits = qwen(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        return (logits[:, yes]-logits[:, no]).cpu()

    def z(x):
        return (x - x.mean()) / x.std().clamp_min(1e-8)

    arms = {'gte_ce': gte_scores, 'qwen4b': qwen_scores}
    arms['fusion'] = lambda rows: (1-args.weight)*z(gte_scores(rows)) + args.weight*z(qwen_scores(rows))
    if args.include_top5:
        def order(scores):
            return torch.argsort(scores, descending=True, stable=True)

        def cascade(rows):
            scores = gte_scores(rows)
            ranked = order(scores)
            head = ranked[:5]
            mixed = (1-args.weight)*z(scores[head]) + args.weight*z(qwen_scores(rows.iloc[head.tolist()]))
            return torch.cat((head[order(mixed)], ranked[5:]))

        arms = {name: (lambda rows, score=fn: order(score(rows))) for name, fn in arms.items()}
        arms['top5'] = cascade
    durations = {k: [] for k in arms}
    torch.cuda.reset_peak_memory_stats()
    for i, rows in enumerate([*requests[:5], *requests]):
        names = list(arms)
        offset = i % len(names) if args.include_top5 else 0
        for name in names[offset:] + names[:offset]:
            fn = arms[name]
            torch.cuda.synchronize()
            started = time.perf_counter()
            fn(rows)
            torch.cuda.synchronize()
            if i >= 5:
                durations[name].append(time.perf_counter() - started)

    def stats(d):
        return dict(p50_ms=1000*float(np.median(d)), p95_ms=1000*float(np.quantile(d, .95)),
                    sequential_queries_per_second=len(d)/sum(d))

    report = dict(requests=args.requests, candidates_per_request=20, warmup=5, gpu=torch.cuda.get_device_name(),
                  gte=args.gte, gte_max_length=args.length, qwen=args.qwen, qwen_max_length=args.qwen_length,
                  qwen_dtype='bf16', weight_qwen=args.weight, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  arms={k: stats(v) for k, v in durations.items()},
                  gte_plus_qwen=stats([a+b for a, b in zip(durations['gte_ce'], durations['qwen4b'])]))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    if args.include_top5:
        report['request_ids'] = [str(rows.query_id.iloc[0]) for rows in requests]
        report['latencies_ms'] = {name: [1000*t for t in times] for name, times in durations.items()}
        report['delta_p95_ms_full_minus_top5'] = report['arms']['fusion']['p95_ms'] - report['arms']['top5']['p95_ms']
    dump(Path(args.output), report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
