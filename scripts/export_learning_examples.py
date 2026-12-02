"""A fixed selection of validation examples for learning, never training labels."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import argparse
import pandas as pd
from esci.common import path, stable_hash

ap=argparse.ArgumentParser()
ap.add_argument('--trained-run')
args=ap.parse_args()
f=pd.read_parquet(path('data/processed/valid.parquet'))
b=pd.read_parquet(path('runs/b1_pretrained/valid_predictions.parquet')).rename(columns={'score':'b1_score'})
f=f.merge(b,on='example_id',validate='one_to_one')
if args.trained_run:
    e=pd.read_parquet(path(args.trained_run)/'valid_predictions.parquet').rename(columns={'score':'e0_score'})
    f=f.merge(e,on='example_id',validate='one_to_one')
# These six queries were chosen before E0 results; remaining four are hash-selected.
chosen=['107242','112213','109613','1346','13036','115870']
chosen += [q for q in sorted(f.query_id.unique(),key=lambda x:stable_hash(f'learn:{x}')) if q not in chosen][:4]
out=['# 十个真实搜索查询：标签与模型排序\n',
     '来源：验证集。前六个查询在看到 E0 结果前按类型选定，另四个按固定哈希抽取。仅供学习，不用于训练，也不是专门挑选的成功案例。',
     '读法：先只看 query 和商品标题，自己判断用户要什么；再看人工 E/S/C/I 标签；最后对比模型排序。文字相似不等于满足需求。',
     '表格只展示标题；判断具体型号兼容性还需要完整商品说明。标签是原始数据标注，不能从标题自动推断它一定正确。',
     '分数只用于同一模型、同一查询内部排序，B1 和 E0 的绝对分值不可直接比较。']
all_rows=[]
for qid in chosen:
    # Match evaluator tie-breaking for equal model scores.
    g=f[f.query_id.eq(qid)].sort_values('product_id').copy()
    g['b1_rank']=g.b1_score.rank(method='first',ascending=False).astype(int)
    if 'e0_score' in g:
        g['e0_rank']=g.e0_score.rank(method='first',ascending=False).astype(int)
    sort='e0_score' if 'e0_score' in g else 'b1_score'
    g=g.sort_values([sort,'product_id'],ascending=[False,True])
    out += [f'\n## query_id={qid}：{g["query"].iloc[0]}',f'候选总数：{len(g)}。下表显示前 8 个。',
            '|人工标签|商品标题|B1名次|E0名次|','|---|---|---:|---:|']
    for row in g.head(8).itertuples():
        title=row.product_title.replace('|','/').replace('\n',' ')[:170]
        out.append(f'|{row.esci_label}|{title}|{row.b1_rank}|{getattr(row,"e0_rank","待训练")}|')
    out.append('\n练习：用户明确提出了哪些条件？哪两个候选最容易混淆？如果标题证据不够，还需要看哪个字段？')
    all_rows.append(g)
path('reports/learning_examples.md').write_text('\n\n'.join(out).replace('|\n\n|','|\n|'),encoding='utf-8')
pd.concat(all_rows).to_csv(path('reports/learning_examples_full.csv'),index=False,encoding='utf-8-sig')
print('Wrote reports/learning_examples.md and full CSV')
