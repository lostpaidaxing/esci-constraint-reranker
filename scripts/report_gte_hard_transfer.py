"""Compare GTE checkpoints trained with ordinary pairs or MiniLM-mined hard pairs."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from esci.common import path, read_json, sha256, write_json
from esci.metrics import paired_bootstrap


def main():
    refs = path('runs/v2_gte_zero')
    per_query = {'zero': pd.read_parquet(refs/'valid_predictions_per_query.parquet')}
    metrics = {'zero': read_json(refs/'valid_predictions.json')}
    runs = {}
    curves = {}
    for name in ('ordinary','hard50'):
        folder = path(f'runs/v2_gte_{name}_seed42')
        cfg = read_json(folder/'config.json')
        completed = read_json(folder/'completion.json')
        meta = read_json(folder/'provenance.json')
        if completed['steps'] != 2350 or completed['smoke_only']:
            raise ValueError(f'Incomplete training budget for {name}')
        if meta['valid_sha256'] != metrics['zero']['data_sha256']:
            raise ValueError(f'Changed validation split for {name}')
        runs[name] = {'config': cfg, 'completion': completed, 'train_sha256': meta['train_sha256']}
        metrics[name] = read_json(folder/'best_metrics.json')
        curves[name] = {int(f.stem.split('_')[-1]): read_json(f)['ndcg@10']
                        for f in folder.glob('validation_step_*.json')}
        per_query[name] = pd.read_parquet(folder/'valid_per_query.parquet')
    ordinary, hard = (runs[name]['config'].copy() for name in ('ordinary','hard50'))
    ordinary.pop('output_dir')
    hard.pop('output_dir')
    hard_file = hard.pop('hard_pairs')
    if (hard.pop('hard_fraction') != .5 or ordinary != hard or
            runs['hard50']['train_sha256'] != runs['ordinary']['train_sha256']):
        raise ValueError('Unmatched training conditions')
    comparisons = {f'{b}_minus_{a}': paired_bootstrap(per_query[a],per_query[b])
                   for a,b in [('ordinary','hard50'),('zero','ordinary'),('zero','hard50')]}
    delta = per_query['hard50'].set_index('query_id')['ndcg@10'] - per_query['ordinary'].set_index('query_id')['ndcg@10']
    if set(curves['ordinary']) != set(curves['hard50']):
        raise ValueError('Validation checkpoints differ')
    report = dict(hard_pairs_sha256=sha256(hard_file), metrics=metrics, comparisons=comparisons, runs=runs, curves=curves,
                  improved=int((delta>1e-9).sum()), worse=int((delta < -1e-9).sum()),
                  tied=int((delta.abs()<=1e-9).sum()))
    write_json('reports/gte_hard_transfer.json',report)
    ci = comparisons['hard50_minus_ordinary']
    direction = ('稳定下降' if ci['ci95'][1] < 0 else '稳定提升' if ci['ci95'][0] > 0 else '差值区间跨过零')
    lines = ['# MiniLM 困难对迁移到 GTE 的结果','',
             '使用同一个 GTE 基础模型、同一随机种子、同一训练预算；所有结果均为验证集结果。','',
             '|配置|NDCG@5|NDCG@10|最佳步|','|---|---:|---:|---:|']
    for name,label in [('zero','原版 GTE'),('ordinary','普通 RankNet'),('hard50','50% MiniLM 难例混采')]:
        m = metrics[name]
        lines.append(f"|{label}|{m['ndcg@5']:.6f}|{m['ndcg@10']:.6f}|{m.get('step','—')}|")
    lines += ['',f"相对于普通微调，50% 混采在本次训练中{direction}。NDCG@10 差值 "
              f"{ci['delta_b_minus_a']:+.6f}，查询配对 bootstrap 95% 区间 "
              f"[{ci['ci95'][0]:+.6f}, {ci['ci95'][1]:+.6f}]。"
              f"改善 {report['improved']} 个查询，退步 {report['worse']} 个，持平 {report['tied']} 个。",'',
              '两组按同一验证集选择最佳 checkpoint。区间反映查询抽样的不确定性，训练仅一个种子。'
              '难例由 MiniLM 的训练集折外预测选出，结论限于这批商品对和此混采比例。','',
              '[分切片指标、超参数与训练记录](gte_hard_transfer.json)']
    lines += ['', '## 相同步数的验证集 NDCG@10', '',
              '|更新步|普通微调|难例混采|差值|','|---:|---:|---:|---:|']
    for step in sorted(curves['ordinary']):
        a,b = curves['ordinary'][step],curves['hard50'][step]
        lines.append(f'|{step}|{a:.6f}|{b:.6f}|{b-a:+.6f}|')
    path('reports/GTE_HARD_TRANSFER.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(comparisons['hard50_minus_ordinary'],flush=True)


if __name__ == '__main__':
    main()
