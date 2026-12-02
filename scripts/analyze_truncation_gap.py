"""Does the MiniLM-GTE gap concentrate on queries whose candidates are truncated at 256 tokens?"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from esci.model import load_tokenizer, tokenize

run = ROOT / "results/runs"
valid = pd.read_parquet(ROOT / "data/processed/valid.parquet", columns=["example_id", "query_id", "query", "product_text"])
valid["query_id"] = valid.query_id.astype(str)
mini = pd.read_parquet(run / "listwise/minilm_ce/valid_per_query.parquet").rename(columns={"ndcg@10": "minilm"})
gte = pd.read_parquet(run / "listwise/gte_ce/valid_per_query.parquet").rename(columns={"ndcg@10": "gte"})
per = mini[["query_id", "minilm"]].merge(gte[["query_id", "gte"]], on="query_id", validate="one_to_one")

tok = load_tokenizer(ROOT / "models/minilm-base")
lengths = {}
for width in (256, 512):
    out = []
    for start in range(0, len(valid), 256):
        part = valid.iloc[start:start + 256]
        out.extend(tokenize(tok, part["query"].tolist(), part.product_text.tolist(), width, "cpu")["attention_mask"].sum(1).tolist())
    lengths[width] = np.asarray(out)
valid["len512"] = lengths[512]
valid["truncated"] = lengths[512] > lengths[256]
print("rows truncated at 256: %.1f%%" % (100 * valid.truncated.mean()))
q = valid.groupby("query_id").agg(trunc=("truncated", "mean"), maxlen=("len512", "max"), n=("example_id", "size")).reset_index()
per = per.merge(q, on="query_id", validate="one_to_one")
per["gap"] = per.gte - per.minilm
per["bucket"] = pd.cut(per.trunc, [-1, 0, .5, 1.01], labels=["none", "some(0-50%]", "most(>50%)"])
rng = np.random.default_rng(42)
for name, g in per.groupby("bucket", observed=True):
    d = g.gap.to_numpy()
    boot = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    print(f"{name:15s} queries={len(g):4d} minilm={g.minilm.mean():.4f} gte={g.gte.mean():.4f} "
          f"gap={d.mean():+.4f} ci=[{np.quantile(boot,.025):+.4f},{np.quantile(boot,.975):+.4f}]")
for lo, hi in [(0, 257), (257, 384), (385, 512)]:
    g = per[(per.maxlen >= lo) & (per.maxlen <= hi)]
    if len(g):
        print(f"query max len [{lo},{hi}]: queries={len(g):4d} minilm={g.minilm.mean():.4f} gte={g.gte.mean():.4f} gap={g.gap.mean()-g.minilm.mean():+.4f}")
print("corr(trunc fraction, gap) = %.3f" % per[["trunc", "gap"]].corr().iloc[0, 1])
print("same-length check, queries with NO truncated rows, split by query difficulty (minilm tercile):")
none = per[per.trunc == 0].copy()
none["tercile"] = pd.qcut(none.minilm, 3, labels=["hard", "mid", "easy"])
print(none.groupby("tercile", observed=True)[["minilm", "gte", "gap"]].mean().round(4))
