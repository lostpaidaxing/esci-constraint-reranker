"""Pre-tokenize fixed GTE training inputs once for all four arms."""
from pathlib import Path
import os
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from .model import tokenize


class GteCache:
    def __init__(self, folder, frame, tokenizer, length):
        folder.mkdir(parents=True, exist_ok=True)
        target = folder/"ids.npy"
        self.pad = tokenizer.pad_token_id
        if not target.exists():
            tmp = folder/f"ids-{os.getpid()}.npy"
            arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.int32, shape=(len(frame), length))
            for start in range(0, len(frame), 256):
                part = frame.iloc[start:start+256]
                batch = tokenize(tokenizer, part["query"].tolist(), part.product_text.tolist(), length, "cpu")
                rows = arr[start:start+len(part)]
                rows.fill(self.pad)
                rows[:, :batch.input_ids.shape[1]] = batch.input_ids.numpy()
            arr.flush()
            del arr
            tmp.replace(target)
        self.ids = np.load(target, mmap_mode="r")
        if self.ids.shape != (len(frame), length):
            raise ValueError("Unexpected token cache size")

    def forward(self, model, indices, chunk):
        pieces = []
        for offset in range(0, len(indices), chunk):
            ids = self.ids[indices[offset:offset+chunk]]
            width = np.flatnonzero((ids != self.pad).any(axis=0))[-1]+1
            tokens = torch.as_tensor(ids[:, :width], dtype=torch.long, device="cuda")
            def run(tokens=tokens):
                return model({"input_ids":tokens, "attention_mask":tokens.ne(self.pad).long()})[0]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pieces.append(checkpoint(run, use_reentrant=False) if len(indices)>chunk else run())
        return torch.cat(pieces)

