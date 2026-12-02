"""Recompute saved valid predictions under the official ESCI task-1 metric: full-list nDCG, linear gains."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
run = ROOT / "results/runs"
valid = pd.read_parquet(ROOT / "data/processed/valid.parquet", columns=["example_id", "query_id", "product_id", "esci_label"])
valid["example_id"] = valid.example_id.astype(str)
gain = {"E": 1., "S": .1, "C": .01, "I": 0.}
valid["g"] = valid.esci_label.map(gain)
paths = {
    "BM25": "bm25_valid",
    "raw MiniLM L6": "b1_pretrained/valid_predictions.parquet",
    "MiniLM RankNet": "e0_3060_seed42_v2/valid_predictions.parquet",
    "MiniLM listwise": "listwise/minilm_ce/valid_predictions.parquet",
    "GTE RankNet": "cloud_a100/gte_control/tuned/predictions.parquet",
    "GTE listwise": "listwise/gte_ce/valid_predictions.parquet",
}


def find(p):
    p = run / p
    if p.is_dir():
        c = [x for x in p.glob("*.parquet") if "per_query" not in x.name]
        return c[0]
    return p


def ndcgs(frame):
    out = []
    for qid, g in frame.groupby("query_id", sort=False):
        g = g.sort_values(["score", "product_id"], ascending=[False, True])
        gains, disc = g.g.to_numpy(), 1 / np.log2(np.arange(len(g)) + 2)
        ideal = np.sort(gains)[::-1] @ disc
        if ideal <= 0:
            continue
        c = np.cumsum(gains * disc)
        best = np.cumsum(np.sort(gains)[::-1] * disc)
        at = lambda k: c[min(k, len(g)) - 1] / best[min(k, len(g)) - 1]
        out.append([at(10), at(20), c[-1] / best[-1]])
    a = np.array(out)
    return a.mean(axis=0)


rows = []
for name, p in paths.items():
    f = find(p)
    if not f.exists():
        print("missing", f)
        continue
    d = pd.read_parquet(f)
    if "score" not in d.columns:
        print("no score column", f, d.columns)
        continue
    d["example_id"] = d.example_id.astype(str)
    m = valid.merge(d[["example_id", "score"]], on="example_id", validate="one_to_one")
    assert len(m) == len(valid)
    rows.append([name, *ndcgs(m)])
print(pd.DataFrame(rows, columns=["model", "ndcg@10", "ndcg@20", "ndcg full list"]).round(4).to_string(index=False))
print("mean candidates per query: %.1f" % valid.groupby("query_id").size().mean())
