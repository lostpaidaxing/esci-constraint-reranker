"""Single-device RankNet with optional reviewed attribute supervision."""
import argparse
import contextlib
import math
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import get_linear_schedule_with_warmup
import yaml
from .common import ASPECTS, log_directory, path, read_json, sha256, write_json
from .metrics import evaluate
from .model import Ranker, load_tokenizer, tokenize

class Pairs(Dataset):
    def __init__(self, frame, seed, pairs_per_query=4, hard_pairs=None, hard_fraction=.5):
        # Pandas 3 string arrays make repeated whole-row iloc expensive at scale.
        # Materialize only the fields used by training once; sampling remains identical.
        keep = [c for c in ['example_id','query_id','query','product_text','gain'] if c in frame]
        self.frame = frame[keep].reset_index(drop=True)
        self.rows = self.frame.to_dict('records')
        self.gains = self.frame.gain.to_numpy()
        self.groups = [g.index.to_numpy() for _, g in self.frame.groupby('query_id') if g.gain.nunique() > 1]
        self.pairs_per_query, self.seed, self.epoch = pairs_per_query, seed, 0
        self.hard_fraction = hard_fraction
        self.hard = {}
        if hard_pairs:
            hp = pd.read_parquet(path(hard_pairs))
            lookup = {v: i for i, v in enumerate(self.frame.example_id)}
            for row in hp.itertuples():
                if row.positive_id not in lookup or row.negative_id not in lookup:
                    raise ValueError('Hard pairs include IDs outside this training partition')
                i, j = lookup[row.positive_id], lookup[row.negative_id]
                a, b = self.rows[i], self.rows[j]
                if a['query_id'] != b['query_id'] or a['gain'] <= b['gain']:
                    raise ValueError('Invalid hard pair')
                self.hard.setdefault(a['query_id'], []).append((i,j))
        if not self.groups:
            raise ValueError('No queries with unequal relevance labels')

    def __len__(self):
        return len(self.groups) * self.pairs_per_query

    def __getitem__(self, index):
        rng = np.random.default_rng(self.seed + self.epoch * 10000019 + index)
        indices = self.groups[index // self.pairs_per_query]
        qid = self.rows[indices[0]]['query_id']
        hard = self.hard.get(qid, [])
        if hard and rng.random() < self.hard_fraction:
            i, j = hard[int(rng.integers(len(hard)))]
        else:
            # Sample unequal-label pairs, never train equal grades against each other.
            i = int(rng.choice(indices))
            eligible = indices[self.gains[indices] != self.gains[i]]
            j = int(rng.choice(eligible))
            if self.gains[i] < self.gains[j]:
                i, j = j, i
        return self.rows[i], self.rows[j]

def identity_collate(rows):
    return rows

def amp_context(device, precision):
    if device.type != 'cuda' or precision == 'fp32':
        return contextlib.nullcontext()
    return torch.autocast('cuda', dtype=torch.bfloat16 if precision == 'bf16' else torch.float16)

@torch.inference_mode()
def predict(model, tokenizer, frame, batch_size, max_length, device, precision='fp32'):
    model.eval()
    scores = []
    for start in range(0, len(frame), batch_size):
        batch = frame.iloc[start:start + batch_size]
        tokens = tokenize(tokenizer, batch['query'].tolist(), batch.product_text.tolist(), max_length, device)
        with amp_context(device, precision):
            out, _ = model(tokens)
        scores.extend(out.float().cpu().tolist())
    return pd.DataFrame({'example_id': frame.example_id.tolist(), 'score': scores})

def load_annotations(file, train_ids):
    if not file:
        return {}
    annotations = {}
    for record in read_json(file):
        eid = str(record['example_id'])
        if eid not in train_ids:
            raise ValueError('Annotation contains ID outside training partition')
        if eid in annotations:
            raise ValueError('Duplicate annotation ID')
        values = record['labels']
        if len(values) != len(ASPECTS) or any(v not in [-100,0,1,2] for v in values):
            raise ValueError('Invalid attribute labels')
        if 'evidence' not in record or len(record['evidence']) != len(ASPECTS):
            raise ValueError('Attribute annotations must retain evidence for truncation masking')
        annotations[eid] = record
    return annotations

def visible_attribute_labels(rows, annotations, tokens, tokenizer):
    """Do not teach a conflict/match whose quoted evidence was truncated away."""
    if not annotations:
        return torch.full((len(rows),len(ASPECTS)), -100, device=tokens['input_ids'].device, dtype=torch.long)
    if getattr(tokens, 'encodings', None):
        labels = []
        for row, encoded in zip(rows, tokens.encodings):
            record = annotations.get(row['example_id'])
            values = list(record['labels']) if record else [-100] * len(ASPECTS)
            if any(v in (0, 1) for v in values):
                # tokenize() keeps the first 48 original query tokens before decoding.
                q_offsets = tokenizer(str(row['query']), add_special_tokens=False,
                                      return_offsets_mapping=True)['offset_mapping'][:48]
                p_offsets = [span for side, span in zip(encoded.sequence_ids, encoded.offsets) if side == 1]
                q = row['query'][q_offsets[0][0]:q_offsets[-1][1]] if q_offsets else ''
                p = row['product_text'][p_offsets[0][0]:p_offsets[-1][1]] if p_offsets else ''
                for j, label in enumerate(values):
                    if label in (0, 1):
                        evidence = record['evidence'][j]
                        a, b = evidence.get('query_evidence'), evidence.get('product_evidence')
                        if not a or not b or a not in q or b not in p:
                            values[j] = -100
            labels.append(values)
        return torch.tensor(labels, device=tokens['input_ids'].device, dtype=torch.long)
    result = []
    ids = tokens['input_ids'].detach().cpu().tolist()
    segments = tokens.get('token_type_ids')
    if segments is None and annotations:
        raise ValueError('Evidence masking currently requires BERT-style token_type_ids')
    segments = segments.detach().cpu().tolist() if segments is not None else [[0]*len(x) for x in ids]
    for i, row in enumerate(rows):
        record = annotations.get(row['example_id'])
        labels = list(record['labels']) if record else [-100]*len(ASPECTS)
        if record:
            for j, label in enumerate(labels):
                if label not in (0,1):
                    continue
                for key, segment in [('query_evidence',0),('product_evidence',1)]:
                    evidence = record['evidence'][j].get(key, '')
                    needle = tokenizer.encode(evidence, add_special_tokens=False)
                    haystack = [token for token, seg in zip(ids[i],segments[i]) if seg == segment]
                    visible = bool(needle) and any(haystack[k:k+len(needle)] == needle for k in range(len(haystack)-len(needle)+1))
                    if not visible:
                        labels[j] = -100
        result.append(labels)
    return torch.tensor(result, device=tokens['input_ids'].device)

def run(config, output_override=None):
    seed = int(config['seed'])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(int(config.get('cpu_threads', 4)))
    device = torch.device(config.get('device', 'cuda'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; run preflight first')
    precision = config.get('precision', 'fp32')
    if precision == 'bf16' and device.type == 'cuda' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('bf16 is unsupported; use fp16 or fp32')
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    output = path(output_override or config['output_dir'])
    state_file = output / 'resume.pt'
    resume = config.get('checkpoint_steps', 0) and state_file.exists()
    if resume and (output / 'completion.json').exists():
        raise FileExistsError('Run already complete')
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(f'Output is not empty: {output}; choose a new run name')
    output.mkdir(parents=True, exist_ok=True)
    log = log_directory(output) / 'train_log.jsonl'
    if log.exists() and not resume:
        raise FileExistsError(f'Training log already exists: {log}')
    log.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(path(config['data_dir']) / 'train.parquet')
    valid = pd.read_parquet(path(config['data_dir']) / 'valid.parquet')
    exclude_fold = config.get('exclude_fold')
    if exclude_fold is not None:
        frame = frame[frame.fold.ne(exclude_fold)].copy()
    if config.get('max_train_queries'):
        ids = sorted(frame.query_id.unique())[:config['max_train_queries']]
        frame = frame[frame.query_id.isin(ids)].copy()
    if config.get('max_valid_queries'):
        valid = valid[valid.query_id.isin(sorted(valid.query_id.unique())[:config['max_valid_queries']])].copy()
    if not len(valid):
        raise ValueError('Validation partition is empty')
    provenance = {
        'train_sha256': sha256(path(config['data_dir']) / 'train.parquet'),
        'valid_sha256': sha256(path(config['data_dir']) / 'valid.parquet'),
        'training_query_ids': sorted(frame.query_id.unique()), 'exclude_fold': exclude_fold,
        'initial_model': config['model'], 'torch': torch.__version__,
        'gpu': torch.cuda.get_device_name() if device.type == 'cuda' else None}
    if config.get('checkpoint_steps') and config.get('hard_pairs'):
        provenance['hard_sha256'] = sha256(path(config['hard_pairs']))
    if config.get('annotations'):
        provenance['annotations_sha256'] = sha256(config['annotations'])
    if config.get('annotation_plan'):
        provenance['annotation_plan_sha256'] = sha256(config['annotation_plan'])
    if resume:
        if read_json(output/'config.json') != config or read_json(output/'provenance.json') != provenance:
            raise ValueError('Cannot resume with changed config or input provenance')
    else:
        write_json(output / 'config.json', config)
        write_json(output / 'provenance.json', provenance)
    model_path = path(config['model'])
    tokenizer = load_tokenizer(model_path)
    model = Ranker(model_path).to(device)
    dataset = Pairs(frame, seed, config.get('pairs_per_query', 4), config.get('hard_pairs'), config.get('hard_fraction', .5))
    loader = DataLoader(dataset, batch_size=config['pair_batch_size'], shuffle=True,
                        generator=torch.Generator().manual_seed(seed), collate_fn=identity_collate, num_workers=0)
    annotations = load_annotations(config.get('annotations'), set(frame.example_id))
    if config.get('annotation_plan'):
        source = config['annotation_source']
        if source not in ('minilm', 'gte'):
            raise ValueError('Unknown student in annotation selection')
        selected = {r['example_id'] for r in read_json(config['annotation_plan'])['records'] if source in r['models']}
        annotations = {eid: record for eid, record in annotations.items() if eid in selected}
    attr_weight = float(config.get('attribute_weight', 0))
    if attr_weight and not annotations:
        raise ValueError('Attribute loss requested but no reviewed annotations supplied')
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config['learning_rate']), weight_decay=.01)
    accumulation = int(config['gradient_accumulation_steps'])
    updates_per_epoch = math.ceil(len(loader) / accumulation)
    total_steps = updates_per_epoch * config['epochs']
    if config.get('max_steps'):
        total_steps = min(total_steps, config['max_steps'])
    scheduler = get_linear_schedule_with_warmup(optimizer, int(.1 * total_steps), total_steps)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and precision == 'fp16')
    step, best, started = 0, -1., time.perf_counter()
    annotated_pairs_seen = 0
    first_epoch, skip_batches = 0, 0
    if resume:
        state = torch.load(state_file, map_location='cpu', weights_only=True)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        step, best = state['step'], state['best']
        first_epoch, skip_batches = state['epoch'], state['next_batch']
        started -= state['elapsed']
        annotated_pairs_seen = state['annotated']
        torch.set_rng_state(state['rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng'], device)
        loader.generator.set_state(state['epoch_generator'])
        del state
        import json
        lines = log.read_text(encoding='utf-8').splitlines()[:step]
        if len(lines) != step or json.loads(lines[-1])['step'] != step:
            raise ValueError('Training log does not cover checkpoint')
        temp_log = log.with_suffix('.tmp')
        temp_log.write_text('\n'.join(lines)+'\n', encoding='utf-8')
        temp_log.replace(log)
        print(f'Resuming after step {step}', flush=True)
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(first_epoch, config['epochs']):
        if step >= total_steps:
            break
        dataset.epoch = epoch
        epoch_generator = loader.generator.get_state()
        for batch_no, pairs in enumerate(loader):
            if epoch == first_epoch and batch_no < skip_batches:
                continue
            model.train()
            rows = [p for p,n in pairs] + [n for p,n in pairs]
            tokens = tokenize(tokenizer, [r['query'] for r in rows], [r['product_text'] for r in rows],
                              config['max_length'], device)
            labels = visible_attribute_labels(rows, annotations, tokens, tokenizer)
            use_attr = bool(attr_weight and labels.ne(-100).any())
            with amp_context(device, precision):
                scores, attrs = model(tokens, attributes=use_attr)
                n = len(pairs)
                rank_loss = F.softplus(-(scores[:n] - scores[n:])).mean()
                attr_loss = F.cross_entropy(attrs.reshape(-1,3), labels.reshape(-1), ignore_index=-100) if use_attr else scores.new_zeros(())
                loss = rank_loss + attr_weight * attr_loss
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            # Correct scale for final partial accumulation window.
            window_start = (batch_no // accumulation) * accumulation
            window_size = min(accumulation, len(loader) - window_start)
            scaler.scale(loss / window_size).backward()
            annotated_pairs_seen += int(labels.ne(-100).any(dim=1).sum())
            if (batch_no + 1) % accumulation == 0 or batch_no + 1 == len(loader):
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError('Non-finite gradients')
                scaler.step(optimizer); scaler.update(); scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                record = {'step': step, 'epoch': epoch, 'rank_loss': float(rank_loss.detach()),
                          'attribute_loss': float(attr_loss.detach()), 'lr': scheduler.get_last_lr()[0],
                          'elapsed_sec': time.perf_counter() - started}
                with log.open('a', encoding='utf-8') as f:
                    import json
                    f.write(json.dumps(record) + '\n')
                if step == 1 or step % config.get('log_steps', 25) == 0:
                    print(record, flush=True)
                if step % config.get('eval_steps', 500) == 0 or step == total_steps or batch_no + 1 == len(loader):
                    preds = predict(model, tokenizer, valid, config['eval_batch_size'], config['max_length'], device, precision)
                    summary, per_query = evaluate(valid, preds)
                    print({'step': step, 'validation_ndcg10': summary['ndcg@10']}, flush=True)
                    write_json(output / f'validation_step_{step}.json', summary)
                    if summary['ndcg@10'] > best:
                        best = summary['ndcg@10']
                        model.save(output / 'best', tokenizer)
                        preds.to_parquet(output / 'valid_predictions.parquet', index=False)
                        per_query.to_parquet(output / 'valid_per_query.parquet', index=False)
                        write_json(output / 'best_metrics.json', {'step': step, **summary})
                interval = config.get('checkpoint_steps', 0)
                if interval and (step % interval == 0 or batch_no + 1 == len(loader) or step == total_steps):
                    temp = state_file.with_suffix('.tmp')
                    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                    scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                                    step=step, best=best, epoch=epoch, next_batch=batch_no + 1,
                                    epoch_generator=epoch_generator, rng=torch.get_rng_state(),
                                    cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                                    annotated=annotated_pairs_seen, elapsed=time.perf_counter()-started), temp)
                    temp.replace(state_file)
                if step >= total_steps:
                    break
        if step >= total_steps:
            break
    write_json(output / 'completion.json', {'steps': step, 'best_validation_ndcg10': best,
        'elapsed_seconds': time.perf_counter() - started, 'annotated_examples_seen': annotated_pairs_seen,
        'peak_allocated_mb': torch.cuda.max_memory_allocated() / 2**20 if device.type == 'cuda' else None,
        'smoke_only': bool(config.get('max_steps') or config.get('max_train_queries'))})
    return output

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--output')
    args = ap.parse_args()
    config = yaml.safe_load(path(args.config).read_text(encoding='utf-8'))
    run(config, args.output)
