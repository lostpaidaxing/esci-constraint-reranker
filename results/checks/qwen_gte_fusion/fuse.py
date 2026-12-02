"""Zero-training fusion of GTE listwise CE and zero-shot Qwen3-Reranker-4B on valid."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from esci.metrics import paired_bootstrap
from esci.qwen_rank import evaluate_rank

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
valid = pd.read_parquet(ROOT / "data/processed/valid.parquet")
shards = [pd.read_parquet(OUT / f"qwen4b_scores_valid/{s:07d}.parquet") for s in range(0, len(valid), 4096)]
qwen = pd.concat(shards, ignore_index=True)
gte = pd.read_parquet(ROOT / "results/runs/listwise/gte_ce/valid_predictions.parquet")
assert gte.example_id.is_unique and qwen.example_id.is_unique
assert valid.example_id.is_unique and set(valid.example_id) == set(gte.example_id) == set(qwen.example_id)
qwen = valid[["example_id"]].merge(qwen, on="example_id", validate="one_to_one").score.to_numpy()
gte = valid[["example_id"]].merge(gte, on="example_id", validate="one_to_one").score.to_numpy()
q = valid.query_id.to_numpy()


def znorm(x):
    s = pd.Series(x).groupby(q)
    return ((x - s.transform("mean").to_numpy()) / s.transform("std").clip(lower=1e-8).to_numpy())


def rnorm(x):
    return pd.Series(x).groupby(q).rank().to_numpy() / pd.Series(1, index=valid.index).groupby(q).transform("size").to_numpy()


zg, zq = znorm(gte), znorm(qwen)
base_metrics, base_per = evaluate_rank(valid, pd.DataFrame({"example_id": valid.example_id, "score": gte}))
# Agreement between the two models.
top = {}
for name, s in (("gte", gte), ("qwen", qwen)):
    d = valid.assign(score=s).sort_values(["query_id", "score", "product_id"], ascending=[True, False, True])
    top[name] = d.groupby("query_id", sort=False).head(1).set_index("query_id").product_id
same_top = (top["gte"] == top["qwen"]).mean()

report = {"top1_same_product": float(same_top), "sweep": []}
best = None
for w in np.round(np.arange(0, 1.01, 0.05), 2):
    pred = pd.DataFrame({"example_id": valid.example_id, "score": (1 - w) * zg + w * zq})
    m, per = evaluate_rank(valid, pred)
    report["sweep"].append({"w_qwen": float(w), "ndcg@5": m["ndcg@5"], "ndcg@10": m["ndcg@10"],
                            "exact_at_1": m["exact_at_1"], "substitute_above_exact_rate": m["substitute_above_exact_rate"]})
    print(f"w={w:.2f} ndcg@10={m['ndcg@10']:.5f} ndcg@5={m['ndcg@5']:.5f} exact@1={m['exact_at_1']:.4f}")
    if w == 0.5:
        report["fixed_50_50"] = {"metrics": m, "vs_gte_ce": paired_bootstrap(base_per, per)}
    if best is None or m["ndcg@10"] > best[1]:
        best = (float(w), m["ndcg@10"])
report["best_w_on_valid"] = {"w_qwen": best[0], "ndcg@10": best[1]}

# Honest check: choose w on one half of the queries, score the other half.
rng = np.random.default_rng(42)
qids = valid.query_id.unique()
fold_of = pd.Series(rng.integers(0, 2, len(qids)), index=qids)
per_w = {}
for w in np.round(np.arange(0, 1.01, 0.1), 2):
    _, per = evaluate_rank(valid, pd.DataFrame({"example_id": valid.example_id, "score": (1 - w) * zg + w * zq}))
    per_w[w] = per.set_index("query_id")["ndcg@10"]
query_fold = per_w[0].index.map(fold_of)
held = []
for f in (0, 1):
    choose = per_w[0].index[query_fold == f]
    w_star = max(per_w, key=lambda w: per_w[w].loc[choose].mean())
    other = per_w[0].index[query_fold != f]
    held.append(float(per_w[w_star].loc[other].mean()))
    print(f"fold {f}: chosen w={w_star}")
report["crossfit_w"] = {"fold_w": [float(x) for x in held], "mean_ndcg@10": float(np.mean(held))}
rank_fusion = (rnorm(gte) + rnorm(qwen)) / 2
m, per = evaluate_rank(valid, pd.DataFrame({"example_id": valid.example_id, "score": rank_fusion}))
report["rank_average"] = {"metrics": m, "vs_gte_ce": paired_bootstrap(base_per, per)}
print("rank average ndcg@10", m["ndcg@10"], report["rank_average"]["vs_gte_ce"])
(OUT / "fusion_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
print(json.dumps({k: v for k, v in report.items() if k != "sweep"}, indent=2, ensure_ascii=False))
