"""Build the single-table view from historical_scorecard.py's verified replay."""
import json
from pathlib import Path

REPORTS = Path(__file__).resolve().parents[1] / "results/reports"
data = json.loads((REPORTS / "historical_metrics.json").read_bytes())
archive = json.loads((REPORTS / "teacher_attribute_final.json").read_bytes())
labels = {
    "b1_pretrained": "MiniLM 原版", "e0_3060_seed42_v2": "MiniLM 普通微调",
    "e1_hard_10pct_seed42": "MiniLM 难例 10%", "e1_hard_seed42": "MiniLM 难例 50%",
    "cloud_a100/gte_control/base": "GTE 原版 · A100 复评",
    "cloud_a100/gte_control/tuned": "GTE 普通微调 · A100 复评",
    "v2_gte_zero": "GTE 原版", "v2_gte_ordinary_seed42": "GTE 普通微调",
    "v2_gte_hard50_seed42": "GTE 迁移 MiniLM 难例 50%",
    "v2_gte_self/hard10": "GTE 自挖难例 10%", "v2_gte_self/hard50": "GTE 自挖难例 50%",
    "listwise_swap_minilm/ce_control": "MiniLM 等步数 CE 对照", "listwise_swap_minilm/ce_swap": "MiniLM 固定 OOF 名次交换损失",
    "minilm_ranknet_gte_distill/ce_control": "MiniLM 普通微调后续训 CE",
    "minilm_ranknet_gte_distill/ce_gte_kl": "MiniLM 普通微调后加 GTE OOF 蒸馏",
}
for model in ["minilm", "gte"]:
    for key, label in [("ce","列表 CE"),("ce_kl","列表 CE + 同骨干 OOF")]:
        labels[f"listwise/{model}_{key}"] = f"{model.upper() if model=='gte' else 'MiniLM'} {label}"
for key, label in {"ce":"CE 父模型复评","ranknet":"RankNet 父模型复评","score_average":"分数平均","weight_average":"权重平均"}.items():
    labels[f"minilm_weight_average/{key}_predictions"] = "MiniLM "+label
for key, label in {"constraints":"约束特征","lexical":"词法特征","neural_only":"仅神经分"}.items():
    labels[f"fusion_v1/{key}_predictions"] = "MiniLM + LambdaMART "+label
for i in (0,1):
    for key,label in [(f"oof_exclude_{i}_seed42","MiniLM"),(f"v2_gte_self/exclude_{i}","GTE"),
                      (f"oof_{i}_predictions","MiniLM"),(f"v2_gte_self/fold_{i}_predictions","GTE")]:
        labels[key]=f"{label} · 留出折 {i}"
latency={
    "b1_pretrained":["results/reports/latency_3060.json"],
    "e0_3060_seed42_v2":["results/reports/latency_e0_3060.json","级联同场/mini"],
    "v2_gte_ordinary_seed42":["级联同场/gte"],
    "级联 MiniLM → GTE 前5":["级联同场/top5"],"级联 MiniLM → GTE 前10":["级联同场/top10"]
}
columns=["exp5","exp10","expfull","linear5","linear10","linearfull","exact1","irrelevant1","mrr","recall","inversion",
         "model_number_query","specification_query","accessory_query"]
header="实验|评估集|查询数|指数@5|指数@10|指数全列表|线性@5|线性@10|线性全列表|首位 E ↑|首位 I ↓|E MRR@10|E Recall@5|S/E 逆序 ↓|型号@10|规格@10|配件@10|设备 · P50/P95 (ms)|实验 ID"
lines=["# MiniLM 与 GTE 历史实验总表","","同一模型的重新评分和级联策略分别列行。首位、召回与逆序率按 0–1 记；三个切片为指数 NDCG@10。延迟每请求 20 个候选，3060 为 Laptop 版。破折号表示未测或归档缺项。固定验证集有 41,757 个候选；OOF 两折为各自训练内留出查询，只在同一评估集内比较。","","|"+header+"|","|"+"---|"*len(header.split("|"))]
# Include ranking outputs produced after the historical replay snapshot.
from historical_scorecard import metrics, COL, RUN
import pandas as pd

valid = pd.read_parquet(REPORTS.parents[1]/"data/processed/valid.parquet", columns=COL)
checks = REPORTS.parent/"checks"
bench = json.loads((checks/"qwen_gte_fusion_latency.json").read_bytes())["arms"]
fusion = checks/"qwen_gte_fusion"
for arm,title in [("ce_512","列表 CE"),("lambda_512","LambdaLoss")]:
    name = "qwen_gte/"+arm
    folder = RUN/name
    data["validation"][name] = metrics(valid,pd.read_parquet(folder/"valid_predictions.parquet"))
    labels[name] = "GTE "+title+"@512"
    source = "results/runs/"+name+"/latency.json"
    data["latency"][source] = json.loads((folder/"latency.json").read_bytes())
    name = arm+"+qwen_w50"
    data["validation"][name] = metrics(valid,pd.read_parquet(fusion/(arm+"_w50.parquet")))
    labels[name] = "GTE "+title+"@512 + Qwen（固定 50/50）"
for suffix,title in [("w40","验证选权重 0.4"),("w50","固定 50/50")]:
    name = "ce_256+qwen_"+suffix
    data["validation"][name] = metrics(valid,pd.read_parquet(fusion/("valid_predictions_"+suffix+".parquet")))
    labels[name] = "GTE CE@256 + Qwen（"+title+"）"
    if suffix=="w40":
        latency[name]=["256 fusion benchmark"]
        data["latency"]["256 fusion benchmark"]=dict(bench["fusion"],gpu="4090")
parts = sorted((REPORTS.parents[1]/"data/qwen4b_scores/valid").glob("*.parquet"))
data["validation"]["qwen_teacher"] = metrics(valid,pd.concat([pd.read_parquet(p) for p in parts]))
labels["qwen_teacher"]="Qwen3-Reranker-4B 零样本"
latency["qwen_teacher"]=["teacher benchmark"]
data["latency"]["teacher benchmark"]=dict(bench["qwen4b"],gpu="4090")

for section in ["validation","archived","oof"]:
    for key, m in data[section].items():
        if key=="bm25_valid": continue
        if section=="archived":
            slices=archive["students"][key.split()[0].lower()]["exponential"]["slices"]
            m.update({k:v["ndcg@10"] for k,v in slices.items()})
        timings=[]
        for src in latency.get(key,[f"results/runs/{key}/latency.json"]):
            if src in data["latency"]:
                x=data["latency"][src]
                device="4090" if "4090" in x.get("gpu","") else "3060"
                timings.append(f"{device} {x['p50_ms']:.1f}/{x['p95_ms']:.1f}"+("（同场）" if src.startswith("级联") else ""))
        cells=[labels.get(key,key),"训练内 OOF" if section=="oof" else "固定验证",str(m.get("queries",2089))]
        cells += ["—" if m.get(k) is None else f"{m[k]:.5f}" for k in columns]
        cells += ["；".join(timings) or "—",key]
        lines.append("|"+"|".join(cells)+"|")
file=REPORTS/"MINILM_GTE_ALL_METRICS.md"
# Regenerate historical rows from archived predictions while preserving the summary.
marker = "## 历史实验明细"
if file.exists():
    prefix, separator, _ = file.read_text(encoding="utf-8").partition(marker)
    if separator:
        lines[0] = prefix + marker
file.write_text("\n".join(lines)+"\n",encoding="utf-8")
print("Rows:",len(lines)-6)

