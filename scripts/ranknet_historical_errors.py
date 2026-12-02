"""Paired final-step evidence for each historical error cohort and candidate-level ranking."""
import numpy as np
import pandas as pd
from esci.common import read_json, write_json
from esci.ranknet_audit import correct
from esci.ranknet_evidence import ARMS, DATA, RESULT
from scripts.historical_scorecard import metrics
from scripts.compare_es_evidence import diff


def interval(frame, delta):
    """Resample whole queries; recompute the pair-weighted difference for each draw."""
    groups=pd.DataFrame({'q':frame.query_id.to_numpy(),'delta':delta}).groupby('q').delta.agg(['sum','size'])
    if groups.empty:
        return None
    changes,counts=groups['sum'].to_numpy(),groups['size'].to_numpy()
    rng=np.random.default_rng(42)
    draws=[]
    for _ in range(20):
        indices=rng.integers(len(groups),size=(100,len(groups)))
        draws.extend(changes[indices].sum(1)/counts[indices].sum(1))
    return np.quantile(draws,[.025,.975]).tolist()


def report():
    v=pd.read_parquet(DATA/'valid_meta.parquet')
    pairs=pd.read_parquet(RESULT/'reference/valid_audit_pairs.parquet')
    for index,key in [('pos','positive_id'),('neg','negative_id')]:
        if not np.array_equal(v.example_id.to_numpy()[pairs[index]],pairs[key]):
            raise ValueError('Validation pair candidate IDs differ from the frozen reference')
    scores={'initial':np.load(RESULT/'reference/valid_scores.npy'),'ordinary256':v.ordinary256,'old50':v.old50}
    for arm in ARMS:
        step=read_json(RESULT/arm/'completion.json')['steps']
        pred=pd.read_parquet(RESULT/arm/f'step_{step}'/'predictions.parquet').set_index('example_id')
        if not pred.index.is_unique or set(pred.index)!=set(v.example_id):
            raise ValueError('Final predictions do not match validation candidates')
        ordered=pred.loc[v.example_id]
        scores[arm]=ordered.score.to_numpy()
        if arm=='joint':
            scores['joint_main']=ordered.raw_score.to_numpy()
    flags={name:correct(v,value,pairs) for name,value in scores.items()}
    if not (np.array_equal(flags['ordinary256'],pairs.ordinary_correct)
            and np.array_equal(flags['old50'],pairs.old50_correct)
            and np.array_equal(flags['initial'],pairs.was_correct)):
        raise ValueError('Historical ordering differs from pre-training audit')
    rows=pairs[['query_id','positive_id','negative_id']].copy()
    labels=v.esci_label.to_numpy()
    rows['type']=np.char.add(labels[pairs.pos].astype(str),labels[pairs.neg].astype(str))
    for historical in ('ordinary256','old50'):
        raw_scores=np.asarray(scores[historical])
        rows[historical+'_strictly_inverted']=raw_scores[pairs.pos]<raw_scores[pairs.neg]
    for name,flag in flags.items():
        rows[name]=flag
    rows['query_slices']=v.slices.to_numpy()[pairs.pos]
    rows.to_parquet(RESULT/'historical_pair_decisions.parquet',index=False)
    # Provide text for concrete fixes and regressions without choosing examples by hand.
    from pathlib import Path
    from esci.common import path
    candidates=[Path('/data/esci/data/splits/valid.parquet'),path('data/processed/valid.parquet')]
    raw_path=next((p for p in candidates if p.is_file()),None)
    evidence_available=False
    if raw_path is not None:
        raw=pd.read_parquet(raw_path,columns=['example_id','query','product_title']).set_index('example_id')
        if raw.index.is_unique and set(raw.index)==set(v.example_id):
            groups=[]
            for key,mask in [('joint_fixed',~rows.ranknet & rows.joint),('joint_damaged',rows.ranknet & ~rows.joint)]:
                sub=rows.loc[mask].copy()
                sub['historical_error_group']=np.select(
                    [~sub.ordinary256 & ~sub.old50,~sub.ordinary256,~sub.old50],
                    ['both_wrong','ordinary_only','hard50_only'],default='both_correct')
                for _,g in sub.groupby(['type','historical_error_group'],sort=True):
                    g=g.sample(frac=1,random_state=42).drop_duplicates('query_id').head(2).copy()
                    g['change']=key
                    groups.append(g)
            if groups:
                sample=pd.concat(groups,ignore_index=True)
                sample['query']=sample.positive_id.map(raw['query'])
                sample['higher_label_title']=sample.positive_id.map(raw.product_title)
                sample['lower_label_title']=sample.negative_id.map(raw.product_title)
                sample.to_parquet(RESULT/'historical_examples.parquet',index=False)
                evidence_available=True
    a,b=~flags['ordinary256'],~flags['old50']
    cohorts={'ordinary_wrong':a,'hard50_wrong':b,'both_wrong':a&b,'ordinary_only':a&~b,
             'hard50_only':b&~a,'both_correct':~a&~b}
    cohorts['ordinary_strict']=rows.ordinary256_strictly_inverted.to_numpy()
    cohorts['hard50_strict']=rows.old50_strictly_inverted.to_numpy()
    summary={}
    for name,mask in cohorts.items():
        types=['all',*sorted(rows.type.unique())]
        for label in types:
            ix=mask if label=='all' else mask & rows.type.eq(label).to_numpy()
            if not ix.any():
                continue
            joint,control=flags['joint'][ix],flags['ranknet'][ix]
            delta=joint.astype(int)-control.astype(int)
            summary[f'{name}/{label}']=dict(n=int(ix.sum()),queries=int(rows.query_id[ix].nunique()),
                correct={model:int(flag[ix].sum()) for model,flag in flags.items()},
                joint_correct_control_wrong=int((joint&~control).sum()),control_correct_joint_wrong=int((control&~joint).sum()),
                joint_minus_control=float(delta.mean()),ci95=interval(rows[ix],delta) if label in ('all','ES') else None)
    slice_summary={}
    for key,mask in cohorts.items():
        for tag in ('model_number_query','specification_query','accessory_query'):
            use=mask & rows.query_slices.str.split('|').map(lambda parts:tag in parts).to_numpy()
            if not use.any():
                continue
            both=flags['joint'][use]
            control=flags['ranknet'][use]
            slice_summary[f'{key}/{tag}']=dict(n=int(use.sum()),control_correct=int(control.sum()),
                joint_correct=int(both.sum()),gained=int((both & ~control).sum()),lost=int((control & ~both).sum()))
    full={name:metrics(v,pd.DataFrame({'example_id':v.example_id,'score':np.asarray(value)})) for name,value in scores.items()}
    target=pd.DataFrame({'example_id':v.example_id,'score':scores['joint']})
    deltas={name:diff(v,pd.DataFrame({'example_id':v.example_id,'score':np.asarray(value)}),target)
            for name,value in scores.items() if name!='joint'}
    write_json(RESULT/'historical_error_analysis.json',dict(cohorts=summary,slices=slice_summary,examples_available=evidence_available,overall=full,joint_minus=deltas))
    return summary,full,deltas


def markdown(latency):
    summary,overall,deltas=report()
    lines=['','## 两种历史模型分别排错的验证对','',
        '每个分母由历史预测和 ESCI 标签固定。前两行有交集，下表另外给出交集和独有部分。每格为正确对数及识别率。','',
        '|范围|对数|训练前 GTE|同期纯 RankNet|joint 主头|joint 部署顺序|joint 相对同期对照（百分点及查询配对 95% 区间）|',
        '|---|---:|---:|---:|---:|---:|---:|']
    names=[('ordinary_wrong','历史普通 RankNet 错'),('hard50_wrong','历史 50% 错'),('both_wrong','两者都错'),
           ('ordinary_only','只在普通模型错'),('hard50_only','只在 50% 模型错'),('both_correct','两者原本都对')]
    names.extend([('ordinary_strict','普通模型严格逆序，剔除同分'),('hard50_strict','50% 模型严格逆序，剔除同分')])
    for key,title in names:
        for label in ('all','ES'):
            row=summary.get(f'{key}/{label}')
            if not row:
                continue
            n=row['n']
            cells=[f'{row["correct"][m]:,} ({row["correct"][m]/n:.2%})' for m in ('initial','ranknet','joint_main','joint')]
            lo,hi=row['ci95']
            lines.append(f'|{title} · {label}|{n:,}|'+ '|'.join(cells)+f'|{100*row["joint_minus_control"]:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]|')
    lines+=['','## 完整验证集与首位转移','',
            '|模型|指数 NDCG@5 / @10 / 全列表|首位 E / I|Exact MRR@10 / Recall@5|与 joint 相比的 E→I 次数¹|P50 / P95 ms|',
            '|---|---|---|---|---:|---|']
    for k,name in [('initial','训练前 GTE'),('ordinary256','历史普通 RankNet@256'),('old50','历史 50%@256'),
                   ('ranknet','同期纯 RankNet'),('joint_main','joint 主头'),('joint','joint 部署顺序')]:
        m=overall[k]
        t=latency.get(k)
        delay=f"{t['p50_ms']:.1f} / {t['p95_ms']:.1f}" if t else '—'
        flips=deltas[k]['e_to_i']['count'] if k in deltas else '—'
        lines.append(f"|{name}|{m['exp5']:.5f} / {m['exp10']:.5f} / {m['expfull']:.5f}|{m['exact1']:.2%} / {m['irrelevant1']:.2%}|{m['mrr']:.5f} / {m['recall']:.5f}|{flips}|{delay}|")
    lines+=['','¹ 从该行参考模型的首位 E 变成 joint 首位 I 的查询数。各标签组合、每对的商品 ID 和六套正确性标记见 historical_error_analysis.json 和 historical_pair_decisions.parquet。同期普通 RankNet 的长度、训练查询和步数匹配。两组的难例采样及监督均不同，差值包含这些因素的共同作用。']
    return lines
