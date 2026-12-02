"""Offline teacher scoring on one frozen ESCI split, with resumable partitions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from esci.common import sha256
from esci.listwise import dump
from esci.metrics import paired_bootstrap
from esci.qwen_rank import evaluate_rank

PREFIX = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
TASK = 'Given a shopping query, retrieve products that exactly match the requested item and its stated requirements.'


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["train", "valid"])
    p.add_argument("model", type=Path)
    p.add_argument("--root", type=Path, default=Path("/data/esci"))
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()
    root, split = args.root, args.split
    manifest = json.loads((root/"listwise-v1/manifest.json").read_bytes())
    src = root/"data/splits"/(split+".parquet")
    if sha256(src) != manifest[split]:
        raise ValueError("Split fingerprint mismatch")
    folder = root/"data/qwen4b_scores"/split
    folder.mkdir(parents=True, exist_ok=True)
    assets = [*args.model.glob("*.safetensors"), *args.model.glob("*.json"), *args.model.glob("*.model")]
    if not any(f.suffix == ".safetensors" for f in assets):
        raise ValueError("Expected local Hugging Face Qwen3-Reranker-4B safetensors")
    spec = dict(split=split, split_sha256=manifest[split], assets={f.name:sha256(f) for f in assets},
                prompt=PREFIX+TASK+SUFFIX, length=1024, batch=args.batch, shard_rows=4096,
                script_sha256=sha256(Path(__file__)))
    if (folder/"config.json").exists() and json.loads((folder/"config.json").read_bytes()) != spec:
        raise ValueError("Teacher or scoring configuration differs from saved shards")
    dump(folder/"config.json", spec)
    data = pd.read_parquet(src)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    prefix, suffix = [tok.encode(s, add_special_tokens=False) for s in (PREFIX, SUFFIX)]
    yes, no = [tok.convert_tokens_to_ids(x) for x in ("yes", "no")]
    pieces = []
    for start in range(0, len(data), spec["shard_rows"]):
        part = data.iloc[start:start+spec["shard_rows"]]
        path = folder/f"{start:07d}.parquet"
        if not path.exists():
            scores = []
            for offset in range(0, len(part), args.batch):
                chunk = part.iloc[offset:offset+args.batch]
                texts = [f"<Instruct>: {TASK}\n<Query>: {q}\n<Document>: {d}"
                         for q, d in zip(chunk["query"], chunk.product_text)]
                ids = tok(texts, add_special_tokens=False, truncation=True,
                          max_length=spec["length"]-len(prefix)-len(suffix)).input_ids
                batch = tok.pad({"input_ids":[prefix+x+suffix for x in ids]},
                                padding=True, return_tensors="pt").to("cuda")
                logits = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()
                scores.extend((logits[:, yes]-logits[:, no]).cpu().tolist())
            tmp = path.with_suffix(".partial")
            part[["example_id"]].assign(score=scores).to_parquet(tmp, index=False)
            tmp.replace(path)
        block = pd.read_parquet(path)
        if list(block.example_id) != list(part.example_id) or not np.isfinite(block.score).all():
            raise ValueError(f"Invalid score shard {path}")
        pieces.append(block)
        print(f"{split}: {start+len(block)}/{len(data)}", flush=True)
    preds = pd.concat(pieces, ignore_index=True)
    if split == "valid":
        ref = pd.read_parquet(root/"results/listwise/gte_ce/valid_predictions.parquet")
        metrics, per = evaluate_rank(data, preds)
        base, base_per = evaluate_rank(data, ref)
        out = root/"results/qwen_gte/teacher_valid"
        out.mkdir(parents=True, exist_ok=True)
        dump(out/"metrics.json", dict(teacher=metrics, gte_ce=base, versus_gte_ce=paired_bootstrap(base_per, per)))
    dump(folder/"completion.json", dict(rows=len(preds), config_sha256=sha256(folder/"config.json"),
         shards={p.name:sha256(p) for p in sorted(folder.glob("*.parquet"))}))


if __name__ == "__main__":
    main()

