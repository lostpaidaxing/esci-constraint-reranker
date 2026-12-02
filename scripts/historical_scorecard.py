"""Replay saved ESCI rankings into the historical scorecard. No model inference."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'results/runs'
OUT = ROOT/'results/reports'
COL = ['example_id','product_id','query_id','gain','esci_label','slices']


def read(p):
    return json.loads(p.read_bytes())


def metrics(frame, pred):
    if set(frame.example_id) != set(pred.example_id) or not np.isfinite(pred.score).all():
        raise ValueError("Unmatched candidate IDs or invalid scores")
    d = frame.merge(pred[['example_id','score']],validate='one_to_one',on='example_id')
    d = d.sort_values(['query_id','score','product_id'],ascending=[True,False,True])
    q = d.query_id
    pos = d.groupby('query_id').cumcount()+1
    ideal = d.sort_values(['query_id','gain'],ascending=[True,False]).gain.to_numpy(float)
    out = dict(queries=q.nunique(), candidates=len(d))
    for mode in ['exp','linear']:
        base = d.gain.to_numpy(float)
        target = ideal
        if mode == 'exp':
            base, target = np.exp2(base)-1,np.exp2(target)-1
        for label, limit in [('5',5),('10',10),('full',len(d))]:
            discount = (pos<=limit)/np.log2(1+pos)
            a=(discount*base).groupby(q).sum()
            b=(discount*target).groupby(q).sum()
            per=a.div(b.where(b>0)).fillna(0)
            out[mode+label]=per.mean()
            if mode=='exp' and label=='10':
                tags=d.groupby('query_id').slices.first()
                for tag in ['model_number_query','specification_query','accessory_query']:
                    out[tag]=per[tags.str.split('|').map(lambda v:tag in v)].mean()
    first=d[pos==1].esci_label
    e=d.esci_label.eq('E')
    s=d.esci_label.eq('S')
    count=e.groupby(q).sum()
    pairs=count*s.groupby(q).sum()
    out.update(exact1=first.eq('E').mean(),irrelevant1=first.eq('I').mean(),
               mrr=((e & (pos<=10))/pos).groupby(q).max().mean(),
               recall=(e & (pos<=5)).groupby(q).sum().div(count.where(count>0)).mean(),
               inversion=(s.groupby(q).cumsum()*e).groupby(q).sum().div(pairs.where(pairs>0)).mean(),
               es_queries=int((pairs>0).sum()))
    return {k:float(v) if isinstance(v,np.floating) else int(v) if isinstance(v,np.integer) else v for k,v in out.items()}


def table(rows, fields):
    def fmt(x):
        return '—' if x is None else f'{x:.5f}'
    return ['|实验|'+'|'.join(fields.values())+'|','|'+'---|'*(1+len(fields))]+[
        '|'+name+'|'+'|'.join(fmt(vals.get(k)) for k in fields)+'|' for name,vals in rows.items()]


def main():
    valid=pd.read_parquet(ROOT/'data/processed/valid.parquet',columns=COL)
    train=pd.read_parquet(ROOT/'data/processed/train.parquet',columns=COL+['fold'])
    rows, folds={},{}
    for file in sorted(RUN.rglob('*predictions.parquet')):
        name=file.relative_to(RUN).as_posix().removesuffix('.parquet').replace('/valid_predictions','').removesuffix('/predictions')
        if 'smoke' in name: continue
        pred=pd.read_parquet(file)
        frame=valid
        target=rows
        if file.name.startswith(('fold_','oof_')):
            fold=int(file.name.split('_')[1])
            frame=train[train.fold==fold]
            target=folds
        target[name]=metrics(frame,pred)
    # Replay the original two-stage policy from its two stored parent score vectors.
    ordered=valid.merge(pd.read_parquet(RUN/'e0_3060_seed42_v2/valid_predictions.parquet')[['example_id','score']],on='example_id')
    ordered=ordered.merge(pd.read_parquet(RUN/'v2_gte_ordinary_seed42/valid_predictions.parquet')[['example_id','score']],
                          on='example_id',suffixes=('_mini','_gte'))
    ordered=ordered.sort_values(['query_id','score_mini','product_id'],ascending=[True,False,True])
    pos=ordered.groupby('query_id').cumcount()
    for k in [5,10]:
        head=pos<k
        ranked=ordered.assign(head=head,local=np.where(head,ordered.score_gte,-pos)).sort_values(
            ['query_id','head','local','product_id'],ascending=[True,False,False,True])
        pred=ranked[['example_id']].assign(score=-ranked.groupby('query_id').cumcount())
        rows[f'级联 MiniLM → GTE 前{k}']=metrics(valid,pred)
    archived={}
    for model in ['MiniLM','GTE']:
        key=model.lower()+'_teacher'
        business=read(RUN/'cloud_a100/business_metrics.json')['models'][key]
        summary=read(RUN/f'cloud_a100/{key}_shared/best_metrics.json')
        archived[model+' 属性监督（归档）']=dict(exp10=read(OUT/'teacher_attribute_final.json')['ndcg_comparisons'][model]['exponential']['teacher'],
            exp5=read(OUT/'teacher_attribute_final.json')['students'][model.lower()]['exponential']['ndcg@5'],linear5=summary['ndcg@5'],linear10=summary['ndcg@10'],exact1=business['exact_at_1'],
            irrelevant1=business['irrelevant_at_1'],mrr=business['exact_mrr10'],recall=business['exact_recall5'])
    fields=dict(exp5='指数@5',exp10='指数@10',expfull='指数全列表',linearfull='线性全列表',exact1='首位 E ↑',irrelevant1='首位 I ↓',mrr='E MRR@10',recall='E Recall@5',inversion='S/E 逆序 ↓')
    lat={}
    for p in [*sorted(RUN.rglob('latency.json')),OUT/'latency_3060.json',OUT/'latency_e0_3060.json']:
        v=read(p)
        if 'p50_ms' in v: lat[p.relative_to(ROOT).as_posix()]=v
    cascade=read(OUT/'rerank_budget_valid.json')
    for mode,v in cascade['latency'].items(): lat['级联同场/'+mode]=dict(v,gpu=cascade['gpu'])
    lines=['# ESCI 历史实验指标总表','',
        '固定美国站验证集共 2,089 个查询、41,757 个候选。主表使用原实验已保存的预测和检查点。模型目录名即实验 ID。所有比例用 0–1 表示，同分按 product_id 升序；各查询等权。','',
        '## 如何读实验名','','listwise 为完整列表 CE，ce_kl 加同骨干 OOF 蒸馏；self/hard10、hard50 为本骨干难例混采；hard50_seed42 为迁移 MiniLM 难例的 GTE。exclude 为折外模型在统一验证集的结果。weight_average 下的两个父模型为 BF16 同批次重打分。cloud_a100 的 base/tuned 为同环境重新评分。普通 MiniLM 为 e0_3060_seed42_v2，普通 GTE 为 v2_gte_ordinary_seed42。','',
        '## 固定验证集','','指数收益为 2^gain−1；线性收益直接使用 E/S/C/I = 1/0.1/0.01/0。@5 和 @10 分别看头五和头十，全列表覆盖所有候选。首位 E/I 为第一条完全匹配/无关的查询比例。MRR 衡量首个 E 出现得多早，Recall 衡量前五覆盖多少已标 E。S/E 逆序率按同时有 S 和 E 的查询宏平均。','',
        *table(rows,fields),'','## 收益口径与切片补充','','型号、规格、配件列为该查询切片内的指数 NDCG@10。','',
        *table(rows,dict(linear5='线性@5',linear10='线性@10',model_number_query='型号',specification_query='规格',accessory_query='配件')),
        '','## 训练内留出折','','折 0、折 1 分别有 9,568 和 9,231 个查询，单独报告。','',*table(folds,fields),
        '','## 已归档的属性教师实验','','逐候选预测已按归档约定移除。表内为已保存指标，缺项无法由已有均值反推。','',
        *table(archived,{**fields,'linear5':'线性@5','linear10':'线性@10'}),'','## 已实测推理延迟','','每请求 20 个候选。设备、测速批次或请求集合不同时请分别比较。','',
        '|来源 / 实验|GPU|请求数|P50 ms|P95 ms|','|---|---|---:|---:|---:|']
    for key,v in lat.items(): lines.append(f"|{key}|{v.get('gpu','—')}|{v.get('requests','—')}|{v['p50_ms']:.2f}|{v['p95_ms']:.2f}|")
    lines+=['','中断、冒烟和重载自检不作为正式模型。后续 GTE 的训练、验证和延迟测量统一为 512 token；历史实验仍按原输入长度报告。']
    pick = {
        'MiniLM 普通微调': 'e0_3060_seed42_v2', 'MiniLM 列表 CE': 'listwise/minilm_ce',
        'GTE 普通微调（A100 复评）': 'cloud_a100/gte_control/tuned',
        'GTE 列表 CE': 'listwise/gte_ce', 'GTE 列表 CE + 同骨干 OOF 蒸馏': 'listwise/gte_ce_kl'
    }
    lines[4:4] = ['## 常用对照速查','',*table({k:rows[v] for k,v in pick.items()},fields),'',
                   'GTE 的 CE + OOF 相对 CE，指数 NDCG@10 增加 0.00079，配对 95% 区间跨零；CE 的首位 E 比例更高。新一轮使用 Qwen 外部教师，结果待测。','']
    (OUT/'HISTORICAL_METRICS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (OUT/'historical_metrics.json').write_text(json.dumps(dict(validation=rows,oof=folds,archived=archived,latency=lat),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(len(rows),len(folds),len(archived),len(lat),rows['listwise/gte_ce'])

if __name__=='__main__':
    main()

