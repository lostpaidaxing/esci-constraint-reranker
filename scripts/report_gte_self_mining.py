"""Recompute both gain conventions on the same best-checkpoint validation scores."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from esci.common import path, read_json, sha256, write_json
from esci.metrics import evaluate, paired_bootstrap


def main():
    root = path('runs/v2_gte_self')
    pool_file = root/'pool/hard_pairs.parquet'
    pool = pd.read_parquet(pool_file)
    old = pd.read_parquet(path('data/teacher/hard/hard_pairs.parquet'))
    keys = ['query_id','positive_id','negative_id']
    overlap = len(pool.merge(old[keys],on=keys,validate='one_to_one'))
    valid_path = path('data/processed/valid.parquet')
    valid = pd.read_parquet(valid_path,columns=['example_id','product_id','query_id','gain','slices'])
    exponential = valid.assign(gain=np.exp2(valid.gain)-1)
    folders = {'MiniLM': ['e0_3060_seed42_v2','e1_hard_10pct_seed42','e1_hard_seed42'],
               'GTE': ['v2_gte_ordinary_seed42','v2_gte_self/hard10','v2_gte_self/hard50']}
    runs, contrasts = {}, {}
    lines = ['# GTE 与 MiniLM 自挖困难对的两折实验','',
             '两折只用于训练集挖难例。下表是各模型在同一个验证集上的排序结果，按直接收益选最佳 checkpoint，再对相同预测复算指数收益。','',
             '|模型|混采概率|最佳步|直接 NDCG@5|直接 NDCG@10|指数 NDCG@10|相对普通微调的直接 NDCG@10 差值及 95% 区间|',
             '|---|---:|---:|---:|---:|---:|---|']
    for model, names in folders.items():
        groups = {}
        for fraction, name in zip((0,10,50),names):
            folder = path('runs')/name
            cfg = read_json(folder/'config.json')
            prov = read_json(folder/'provenance.json')
            completed = read_json(folder/'completion.json')
            best = read_json(folder/'best_metrics.json')
            if completed['steps'] != 2350 or completed['smoke_only'] or prov['valid_sha256'] != sha256(valid_path):
                raise ValueError(f'Incomplete or mismatched run: {name}')
            if model == 'GTE':
                comparable = {k:v for k,v in cfg.items() if k not in ('output_dir','hard_pairs','hard_fraction')}
                if fraction == 0:
                    reference = comparable
                elif (comparable != reference or cfg['hard_fraction'] != fraction/100 or
                      prov['hard_sha256'] != sha256(pool_file)):
                    raise ValueError('GTE arms differ in more than hard sampling')
            predictions = pd.read_parquet(folder/'valid_predictions.parquet')
            linear,per = evaluate(valid,predictions)
            expo,_ = evaluate(exponential,predictions)
            expo['gain_transform'] = '2**gain-1'
            if abs(linear['ndcg@10']-best['ndcg@10'])>1e-9:
                raise ValueError(f'Unable to reproduce best validation score in {name}')
            groups[fraction] = per
            key = f'{model}_{fraction}'
            runs[key] = dict(folder=name, step=best['step'],linear=linear,exponential=expo)
            diff_text = '参照'
            if fraction:
                c = paired_bootstrap(groups[0],per)
                contrasts[key+'_minus_ordinary'] = c
                lo,hi = c['ci95']
                diff_text = f"{c['delta_b_minus_a']:+.6f} [{lo:+.6f}, {hi:+.6f}]"
            lines.append(f"|{model}|{fraction}%|{best['step']}|{linear['ndcg@5']:.6f}|"
                         f"{linear['ndcg@10']:.6f}|{expo['ndcg@10']:.6f}|{diff_text}|")
        contrasts[model+'_50_minus_10'] = paired_bootstrap(groups[10],groups[50])
    folds = [read_json(root/f'fold_{i}_predictions.json') for i in (0,1)]
    lines += ['', f"GTE 两折共打分 {sum(m['rows'] for m in folds):,} 条训练候选。"
              f"得到 {len(pool):,} 个困难对，覆盖 {pool.query_id.nunique():,} 个查询。"
              f"其中 {overlap:,} 个与 MiniLM 的 {len(old):,} 个困难对完全相同（同查询、同一正负商品）。",'',
              '混采概率适用于有难例可抽的查询。普通采样也可能偶然抽到已挖难例。两档实验均从相同原版权重独立训练，使用同一困难池、相同种子和训练预算。'
              '区间反映查询抽样的不确定性；本轮为单种子验证实验。']
    write_json('reports/gte_self_mining.json',dict(models=runs, contrasts=contrasts,folds=folds,
               pairs=len(pool),queries=pool.query_id.nunique(),minilm_overlap=overlap,pool_sha256=sha256(pool_file)))
    path('reports/GTE_SELF_MINING.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)


if __name__ == '__main__':
    main()
