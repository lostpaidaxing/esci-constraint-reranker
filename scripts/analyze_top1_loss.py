"""Where does NDCG@10 (2**gain-1) get lost on valid, per model?"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
run = ROOT / "results/runs"
valid = pd.read_parquet(ROOT / "data/processed/valid.parquet",
                        columns=["example_id", "query_id", "product_id", "product_text", "gain", "esci_label", "slices"])
valid["example_id"] = valid.example_id.astype(str)
models = {
    "minilm_ranknet": run / "e0_3060_seed42_v2/valid_predictions.parquet",
    "minilm_listwise": run / "listwise/minilm_ce/valid_predictions.parquet",
    "gte_ranknet": run / "cloud_a100/gte_control/tuned/predictions.parquet",
    "gte_listwise": run / "listwise/gte_ce/valid_predictions.parquet",
}
preds = {}
for name, p in models.items():
    d = pd.read_parquet(p, columns=["example_id", "score"])
    d["example_id"] = d.example_id.astype(str)
    preds[name] = d
gain_exp = {"E": 1., "S": 2 ** .1 - 1, "C": 2 ** .01 - 1, "I": 0.}
gain_lin = {"E": 1., "S": .1, "C": .01, "I": 0.}
disc = 1 / np.log2(np.arange(10) + 2)


def per_query(df, col):
    df = df.sort_values(["query_id", "score", "product_id"], ascending=[True, False, True])
    rows = []
    for qid, g in df.groupby("query_id", sort=False):
        g = g.reset_index(drop=True)
        ideal = np.sort(g[col].to_numpy())[::-1][:10]
        idcg = ideal @ disc[:len(ideal)]
        rows.append(dict(query_id=qid, ndcg=(g[col].to_numpy()[:10] * disc[:min(10, len(g))]).sum() / idcg,
                         top1=g.esci_label[0], n_e=int((g.esci_label == "E").sum()), n=len(g),
                         n_text_e=int((g.product_text.str.count("model number|model name") > 0).sum()),
                         slices=g.slices[0]))
    return pd.DataFrame(rows)


base = valid[["example_id", "query_id", "product_id", "esci_label", "slices", "product_text"]]
base["gexp"] = base.esci_label.map(gain_exp)
base["glin"] = base.esci_label.map(gain_lin)
summary = {}
for name, d in preds.items():
    for col, tag in (("gexp", "exp"), ("glin", "lin")):
        per = per_query(base.merge(d, on="example_id", validate="one_to_one"), col)
        per["loss"] = 1 - per.ndcg
        total = per.loss.sum()
        summary[(name, tag)] = per
        if tag == "exp":
            print(f"\n===== {name}: NDCG@10 exp={per.ndcg.mean():.4f}  queries={len(per)}")
            print("top-1 label share: ", per.top1.value_counts(normalize=True).round(3).to_dict())
            t = per.groupby("top1").agg(queries=("loss", "size"), mean_ndcg=("ndcg", "mean"),
                                       loss_share=("loss", lambda x: x.sum() / total))
            print(t.round(4).to_string())
            print("NDCG@10 quantiles:", per.ndcg.quantile([.05, .1, .25, .5, .75, .9]).round(3).to_dict())
            print("queries with NDCG@10 == 1: %d (%.1f%%)" % ((per.ndcg > .9999).sum(), 100 * (per.ndcg > .9999).mean()))
            print("loss share from worst 10%% of queries: %.3f" % (per.loss.sort_values(ascending=False).head(len(per) // 10).sum() / total))
            per["e_bucket"] = pd.cut(per.n_e, [0, 1, 2, 5, 1000], labels=["1 E", "2 E", "3-5 E", "6+ E"])
            print(per.groupby("e_bucket", observed=True).agg(queries=("loss", "size"), mean_ndcg=("ndcg", "mean"),
                                                              loss_share=("loss", lambda x: x.sum() / total)).round(4).to_string())
            for s in ["model_number_query", "specification_query", "accessory_query"]:
                m = per.slices.str.split("|").map(lambda x: s in x)
                print(f"  slice {s}: queries={m.sum()} ndcg={per[m].ndcg.mean():.4f}")
        else:
            print(f"{name}: NDCG@10 linear={per.ndcg.mean():.4f}")

print("\n===== agreement between the two listwise models")
a, b = summary[("minilm_listwise", "exp")], summary[("gte_listwise", "exp")]
m = a.merge(b, on="query_id", suffixes=("_mini", "_gte"))
print("corr of per-query NDCG: %.3f" % np.corrcoef(m.ndcg_mini, m.ndcg_gte)[0, 1])
print("both perfect: %d | gte perfect only: %d | mini perfect only: %d | neither: %d" % (
    ((m.ndcg_mini > .9999) & (m.ndcg_gte > .9999)).sum(), ((m.ndcg_mini <= .9999) & (m.ndcg_gte > .9999)).sum(),
    ((m.ndcg_mini > .9999) & (m.ndcg_gte <= .9999)).sum(), ((m.ndcg_mini <= .9999) & (m.ndcg_gte <= .9999)).sum()))
print("per-query best of the two (oracle pick, not a real model): %.4f" % m[["ndcg_mini", "ndcg_gte"]].max(axis=1).mean())
print("both top-1 wrong: %d (%.1f%%), mini wrong & gte right: %d, mini right & gte wrong: %d" % (
    ((m.top1_mini != "E") & (m.top1_gte != "E")).sum(), 100 * ((m.top1_mini != "E") & (m.top1_gte != "E")).mean(),
    ((m.top1_mini != "E") & (m.top1_gte == "E")).sum(), ((m.top1_mini == "E") & (m.top1_gte != "E")).sum()))
print("list length: median %d, p90 %d, max %d; candidates per query mean %.1f" % (a.n.median(), a.n.quantile(.9), a.n.max(), a.n.mean()))
