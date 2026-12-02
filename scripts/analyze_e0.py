"""Compare fixed validation results; generate inspectable success/failure cases."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import argparse
import pandas as pd
from esci.common import path, read_json, write_json
from esci.metrics import paired_bootstrap

ap=argparse.ArgumentParser()
ap.add_argument('--run',default='runs/e0_3060_seed42_v2')
args=ap.parse_args()
run=path(args.run)
completion=read_json(run/'completion.json')
if completion['smoke_only']:
    raise ValueError('Do not report a smoke run as a full experiment')
b=pd.read_parquet(path('runs/b1_pretrained/valid_predictions_per_query.parquet'))
e=pd.read_parquet(run/'valid_per_query.parquet')
comparison=paired_bootstrap(b,e)
write_json('reports/e0_vs_b1_valid.json',comparison)
q=b.merge(e,on='query_id',suffixes=('_b1','_e0'),validate='one_to_one')
q['delta']=q['ndcg@10_e0']-q['ndcg@10_b1']
q.sort_values('delta').to_csv(path('reports/e0_query_deltas.csv'),index=False,encoding='utf-8-sig')
f=pd.read_parquet(path('data/processed/valid.parquet'))
bp=pd.read_parquet(path('runs/b1_pretrained/valid_predictions.parquet')).rename(columns={'score':'b1_score'})
ep=pd.read_parquet(run/'valid_predictions.parquet').rename(columns={'score':'e0_score'})
f=f.merge(bp,on='example_id',validate='one_to_one').merge(ep,on='example_id',validate='one_to_one')
out=['# 第一轮 E0：验证集结果与错误分析\n',
     '这是单个随机种子的探索结果；bootstrap 区间只衡量查询采样不确定性，不包含训练随机性。最佳 checkpoint 根据同一验证集选出，最终泛化结论仍需冻结方案后的独立测试。',
     f'训练结果目录：`{args.run}`。',
     '|模型|NDCG@5|NDCG@10|','|---|---:|---:|']
for name,metrics in [('B0 BM25',read_json('runs/bm25_valid/metrics.json')),
                     ('B1 原始 MiniLM',read_json('runs/b1_pretrained/valid_predictions.json')),
                     ('E0 监督训练',read_json(run/'best_metrics.json'))]:
    out.append(f'|{name}|{metrics["ndcg@5"]:.4f}|{metrics["ndcg@10"]:.4f}|')
out += [f'\nE0−B1 的 NDCG@10 差值：{comparison["delta_b_minus_a"]:+.4f}；查询配对 bootstrap 95% CI：{comparison["ci95"]}。',
        f'完成 {completion["steps"]} 个更新，训练计时（含验证与保存）{completion["elapsed_seconds"]/60:.1f} 分钟；峰值 PyTorch allocated 显存 {completion["peak_allocated_mb"]:.1f} MiB。',
        f'查询变化：改善 {int(q.delta.gt(1e-9).sum())}，恶化 {int(q.delta.lt(-1e-9).sum())}，近似不变 {int(q.delta.abs().le(1e-9).sum())}。',
        '\n![训练损失与验证指标](e0_training_curve.png)',
        '左图是每次更新最后一个微批次损失的平滑曲线，并非整轮平均损失。右图是完整验证集指标；判断训练是否有效，不能只看左图。',
        '\n## 自动切片',
        '切片由查询正则规则产生，不能解释为人工确认的属性冲突率。',
        '|切片|查询数|B1 NDCG@10|E0 NDCG@10|','|---|---:|---:|---:|']
bm=read_json('runs/b1_pretrained/valid_predictions.json')
em=read_json(run/'best_metrics.json')
for name,info in em['slices'].items():
    out.append(f'|{name}|{info["queries"]}|{bm["slices"][name]["ndcg@10"]:.4f}|{info["ndcg@10"]:.4f}|')
cases=[]
for category, subset in [('退步最大',q.nsmallest(8,'delta')),('改善最大',q.nlargest(4,'delta'))]:
    out.append(f'\n## {category}：供人工阅读，不是训练数据')
    for row in subset.itertuples():
        # Match evaluator tie-breaking: descending score, then product_id.
        g=f[f.query_id.eq(row.query_id)].sort_values('product_id').copy()
        g['b1_rank']=g.b1_score.rank(method='first',ascending=False).astype(int)
        g['e0_rank']=g.e0_score.rank(method='first',ascending=False).astype(int)
        g=g.sort_values(['e0_score','product_id'],ascending=[False,True])
        out += [f'\n### {g["query"].iloc[0]}（query_id={row.query_id}，Δ={row.delta:+.4f}）',
                '|标签|商品标题|B1名次|E0名次|','|---|---|---:|---:|']
        for item in g.head(6).itertuples():
            title=item.product_title.replace('|','/').replace('\n',' ')[:170]
            out.append(f'|{item.esci_label}|{title}|{item.b1_rank}|{item.e0_rank}|')
        g['case_group']=category
        g['review_reason']=''
        g['review_notes']=''
        cases.append(g)
out += ['\n## 下一步如何判读',
        '先核对查询意图与商品完整描述，记录是否涉及类型混淆、型号/规格、信息缺失、截断、标注歧义或其他原因。自动选出的退步案例不证明某个原因；review_reason 留空等待人工判断。',
        '验证案例用于诊断。教师训练请求仍只能来自训练集 OOF 预测；不能把这里的验证标签/错误案例回灌训练。']
path('reports/E0_FIRST_RUN.md').write_text('\n\n'.join(out).replace('|\n\n|','|\n|'),encoding='utf-8')
pd.concat(cases).to_csv(path('reports/e0_review_cases.csv'),index=False,encoding='utf-8-sig')
print({'comparison':comparison,'best':em,'completion':completion})
