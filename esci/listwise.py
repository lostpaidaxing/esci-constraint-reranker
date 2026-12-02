"""Complete-query gain-weighted CE and same-backbone OOF distillation."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import get_linear_schedule_with_warmup

from .common import sha256
from .metrics import evaluate, paired_bootstrap
from .model import Ranker, load_tokenizer, tokenize
from .train import predict


def losses(logits, gain, teacher, temperature):
    logits = logits.float()
    weights = torch.exp2(gain.float()) - 1
    # A zero-gain list has zero hard loss. The soft target still defines a distribution.
    target = weights / weights.sum().clamp_min(torch.finfo(weights.dtype).tiny)
    hard = -(target * F.log_softmax(logits, dim=0)).sum()
    soft = F.kl_div(F.log_softmax(logits / temperature, dim=0),
                    F.softmax(teacher.float() / temperature, dim=0),
                    reduction="sum") * temperature ** 2
    return hard, soft


def measure(valid, predictions):
    transformed = valid.assign(gain=np.exp2(valid.gain.astype(float)) - 1)
    metrics, per_query = evaluate(transformed, predictions)
    metrics["gain_transform"] = "2**gain-1"
    rows = valid.merge(predictions, on="example_id", validate="one_to_one")
    rows = rows.sort_values(["query_id", "score", "product_id"], ascending=[True, False, True])
    rows["position"] = rows.groupby("query_id").cumcount() + 1
    exact = rows.esci_label.eq("E")
    groups = rows.query_id
    total = exact.groupby(groups).sum()
    hits = (exact & rows.position.le(5)).groupby(groups).sum()
    first = rows[rows.position.eq(1)].esci_label
    rr = (1 / rows.loc[exact & rows.position.le(10), "position"]).groupby(groups).max()
    metrics.update(exact_at_1=float(first.eq("E").mean()), irrelevant_at_1=float(first.eq("I").mean()),
                   exact_mrr10=float(rr.sum() / len(total)), recall5_eligible_queries=int(total.gt(0).sum()),
                   exact_recall5=float((hits / total.replace(0, np.nan)).mean()) if total.gt(0).any() else None)
    return metrics, per_query


def scores_for_query(model, tokenizer, group, chunk, device):
    pieces = []
    for start in range(0, len(group), chunk):
        batch = group.iloc[start:start + chunk]
        tokens = tokenize(tokenizer, batch["query"].tolist(), batch.product_text.tolist(), 256, device)
        def forward(tokens=tokens):
            return model(tokens)[0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            # Recompute long-list chunks during backward to bound activation memory.
            pieces.append(checkpoint(forward, use_reentrant=False) if len(group) > chunk else forward())
    return torch.cat(pieces)


def dump(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


@torch.inference_mode()
def benchmark(model, tokenizer, valid, device, max_length=256):
    model.eval()
    pools = [indices for indices in valid.groupby("query_id", sort=True).indices.values() if len(indices) >= 20]
    order = np.random.default_rng(42).permutation(len(pools))[:100]
    requests = [valid.iloc[pools[i][:20]] for i in order]
    durations = []
    torch.cuda.reset_peak_memory_stats()
    for i, rows in enumerate([*requests[:5], *requests]):
        torch.cuda.synchronize()
        started = time.perf_counter()
        tokens = tokenize(tokenizer, rows["query"].tolist(), rows.product_text.tolist(), max_length, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(tokens)[0].float().cpu()
        torch.cuda.synchronize()
        if i >= min(5, len(requests)):
            durations.append(time.perf_counter() - started)
    return dict(requests=len(durations), candidates_per_request=20, gpu=torch.cuda.get_device_name(),
                p50_ms=1000 * float(np.median(durations)), p95_ms=1000 * float(np.quantile(durations, .95)),
                sequential_queries_per_second=len(durations) / sum(durations),
                peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("student", choices=["minilm", "gte"])
    parser.add_argument("--beta", type=float, required=True, choices=[0., .25])
    parser.add_argument("--kit", type=Path, default=Path.cwd())
    parser.add_argument("--data", type=Path, default=Path("/data/esci/data/splits"))
    parser.add_argument("--models", type=Path, default=Path("/data/esci/models"))
    parser.add_argument("--output", type=Path, default=Path("/data/esci"))
    parser.add_argument("--chunk", type=int, default=24)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--qwen-arm", choices=["ce", "ce_kd", "lambda", "lambda_kd"])
    args = parser.parse_args()
    arm = args.qwen_arm
    if arm and (args.student != "gte" or args.smoke or args.beta != (.25 if arm.endswith("_kd") else 0)):
        parser.error("New GTE arms use fixed beta 0 or 0.25 and the full training split")
    evaluation = measure
    if arm:
        from .gte_cache import GteCache
        from .qwen_rank import evaluate_rank, lambda_loss
        evaluation = evaluate_rank
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or args.chunk < 1:
        raise ValueError("BF16 CUDA GPU and a positive chunk size required")
    torch.set_num_threads(4)
    device = torch.device("cuda")
    torch.manual_seed(42)
    manifest = json.loads((args.kit / "manifest.json").read_bytes())
    initial = args.models / ("minilm-base" if args.student == "minilm" else "gte-base")
    if not initial.exists() and args.student == "gte":
        initial = args.models / "gte-reranker-modernbert-base"
    for file, digest in [(args.data / "train.parquet", manifest["train"]),
                         (args.data / "valid.parquet", manifest["valid"]),
                         (initial / "model.safetensors", manifest["weights"][args.student])]:
        if sha256(file) != digest:
            raise ValueError(f"Asset mismatch: {file}")
    for name, digest in manifest["files"].items():
        if arm and name != "ranknet_valid.parquet":
            continue
        if sha256(args.kit / name) != digest:
            raise ValueError(f"Kit mismatch: {name}")
    name = f"{args.student}_{'ce' if args.beta == 0 else 'ce_kl'}" + ("_smoke" if args.smoke else "")
    family = "qwen_gte" if arm else "listwise"
    if arm:
        name = arm + "_512"
    result = args.output / "results" / family / name
    weights_dir = args.output / "models" / family / name
    logs = args.output / "logs" / family / name
    for folder in [result, weights_dir, logs]:
        folder.mkdir(parents=True, exist_ok=True)
    if (result / "completion.json").exists():
        print(f"Already completed: {name}")
        return
    spec = dict(student=args.student, beta=args.beta, temperature=2., seed=42, epochs=1 if args.smoke else 2,
                queries_per_update=1 if args.smoke else 16, max_length=256, chunk=args.chunk,
                precision="bf16", lr=2e-5, kit_sha256=sha256(args.kit / "manifest.json"),
                gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__))
    if arm:
        spec.update(arm=arm, max_length=512)
        if args.beta:
            folder = args.output / "data/qwen4b_scores/train"
            done = json.loads((folder/"completion.json").read_bytes())
            meta = json.loads((folder/"config.json").read_bytes())
            if (meta["split"] != "train" or meta["split_sha256"] != manifest["train"]
                    or done["config_sha256"] != sha256(folder/"config.json")):
                raise ValueError("Teacher provenance mismatch")
            spec["teacher_sha256"] = sha256(folder/"completion.json")
    if (result / "config.json").exists() and json.loads((result / "config.json").read_bytes()) != spec:
        raise ValueError("Existing run configuration differs")
    dump(result / "config.json", spec)
    columns = ["example_id", "query_id", "query", "product_text", "gain"]
    train = pd.read_parquet(args.data / "train.parquet", columns=columns + (["product_id"] if arm else []))
    valid = pd.read_parquet(args.data / "valid.parquet", columns=columns + ["product_id", "slices", "esci_label"])
    if arm and args.beta:
        blocks = []
        for filename, digest in done["shards"].items():
            if sha256(folder/filename) != digest:
                raise ValueError("Teacher score shard mismatch")
            blocks.append(pd.read_parquet(folder/filename))
        teacher = pd.concat(blocks).rename(columns={"score": args.student})
    elif arm:
        teacher = train[["example_id"]].assign(gte=0.)
    else:
        teacher = pd.read_parquet(args.kit / "oof.parquet", columns=["example_id", args.student])
    if set(train.example_id) != set(teacher.example_id) or not np.isfinite(teacher[args.student]).all():
        raise ValueError("Invalid training scores")
    train = train.merge(teacher, on="example_id", validate="one_to_one")
    if arm:
        train = train.sort_values(["query_id", "product_id"]).reset_index(drop=True)
    groups = list(train.groupby("query_id", sort=True).indices.values())
    if args.smoke:
        groups = [min(groups, key=len), max(groups, key=len)]
        valid = valid[valid.query_id.isin(valid.query_id.unique()[:3])]
    reference = pd.read_parquet(args.kit / "ranknet_valid.parquet", columns=["example_id", args.student])
    reference = reference[reference.example_id.isin(valid.example_id)].rename(columns={args.student: "score"})
    base_metrics, base_groups = evaluation(valid, reference)
    tokenizer = load_tokenizer(initial)
    if arm:
        cache_key = f"{manifest['train'][:16]}-{sha256(initial/'tokenizer.json')[:16]}-512"
        cache = GteCache(args.output/"data/gte_tokens"/cache_key, train, tokenizer, spec["max_length"])
    model = Ranker(initial).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=.01)
    accum = spec["queries_per_update"]
    steps = math.ceil(len(groups) / accum)
    schedule = get_linear_schedule_with_warmup(opt, int(.1 * steps * spec["epochs"]), steps * spec["epochs"])
    state_file = weights_dir / "resume.pt"
    start, best = 0, -1.
    if state_file.exists():
        state = torch.load(state_file, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        schedule.load_state_dict(state["schedule"])
        start, best = state["next"], state["best"]
        torch.cuda.set_rng_state(state["rng"])
        torch.set_rng_state(state["cpu_rng"])
        del state
    for epoch in range(spec["epochs"]):
        order = np.random.default_rng(42 + epoch).permutation(len(groups))
        model.train()
        for update in range(steps):
            step = epoch * steps + update + 1
            if step <= start:
                continue
            window = order[update * accum:(update + 1) * accum]
            opt.zero_grad(set_to_none=True)
            hard_total = soft_total = 0.
            for begin in range(0, len(window), 4 if arm else 1):
                indices = [groups[i] for i in window[begin:begin+(4 if arm else 1)]]
                if arm:
                    packed = cache.forward(model, np.concatenate(indices), args.chunk)
                    outputs = packed.split([len(idx) for idx in indices])
                else:
                    outputs = [scores_for_query(model, tokenizer, train.iloc[indices[0]], args.chunk, device)]
                batch_loss = 0.
                for idx, scores in zip(indices, outputs):
                    group = train.iloc[idx]
                    gains = torch.tensor(group.gain.to_numpy(), device=device)
                    hard, soft = losses(scores, gains, torch.tensor(group[args.student].to_numpy(), device=device),
                                        spec["temperature"])
                    if arm and arm.startswith("lambda"):
                        hard = lambda_loss(scores, gains)
                    batch_loss = batch_loss + hard + args.beta * soft
                    hard_total += hard.detach()
                    soft_total += soft.detach()
                (batch_loss / len(window)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if step == 1 or step % 50 == 0:
                print(f"step={step} hard={float(hard_total)/len(window):.5f} kl={float(soft_total)/len(window):.5f}", flush=True)
            validation = update + 1 == steps or (not args.smoke and step % 500 == 0)
            if validation:
                preds = predict(model, tokenizer, valid, args.chunk, spec["max_length"], device, "bf16")
                metrics, per_query = evaluation(valid, preds)
                dump(result / f"validation_{step}.json", metrics)
                if metrics["ndcg@10"] > best:
                    best = metrics["ndcg@10"]
                    model.save(weights_dir / "best", tokenizer)
                    preds.to_parquet(result / "valid_predictions.parquet", index=False)
                    per_query.to_parquet(result / "valid_per_query.parquet", index=False)
                    dump(result / "best.json", dict(step=step, metrics=metrics, historical_ranknet=base_metrics,
                         versus_ranknet=paired_bootstrap(base_groups, per_query)))
                model.train()
            if step % 250 == 0 or validation:
                tmp = state_file.with_suffix(".tmp")
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), schedule=schedule.state_dict(),
                                next=step, best=best, rng=torch.cuda.get_rng_state(), cpu_rng=torch.get_rng_state()), tmp)
                os.replace(tmp, state_file)
    report = dict(steps=steps * spec["epochs"], best_exponential_ndcg10=best, smoke=args.smoke)
    if not args.smoke:
        del opt, schedule, model
        torch.cuda.empty_cache()
        selected = Ranker(weights_dir / "best").to(device)
        dump(result / "latency.json", benchmark(selected, tokenizer, valid, device, spec["max_length"]))
    if arm:
        comparisons = {}
        references = {"ce_256": args.output/"results/listwise/gte_ce"}
        for other in ["ce", "ce_kd", "lambda"]:
            if other != arm:
                references[other+"_512"] = result.parent/(other+"_512")
        for label, source in references.items():
            if (source/"valid_per_query.parquet").exists():
                comparisons[label] = paired_bootstrap(pd.read_parquet(source/"valid_per_query.parquet"),
                                                       pd.read_parquet(result/"valid_per_query.parquet"))
        report["comparisons"] = comparisons
    elif args.beta:
        control = result.parent / name.replace("_ce_kl", "_ce") / "valid_per_query.parquet"
        if control.exists():
            report["versus_listwise_only"] = paired_bootstrap(pd.read_parquet(control), pd.read_parquet(result / "valid_per_query.parquet"))
    dump(result / "completion.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
