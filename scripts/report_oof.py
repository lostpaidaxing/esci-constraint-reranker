"""Verify the mined training artifacts and summarize the two-fold experiment."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from esci.common import path, read_json, sha256, write_json


def request_ids(selection, train):
    directory = path(f'data/teacher/{selection}')
    requests_file = directory / 'teacher_requests.jsonl'
    manifest = read_json(directory / 'manifest.json')
    requests = [json.loads(line) for line in requests_file.read_text(encoding='utf-8').splitlines()]
    assert manifest['requests_sha256'] == sha256(requests_file)
    assert all(set(request) == {'example_id', 'query', 'product_text'} for request in requests)
    ids = {request['example_id'] for request in requests}
    assert len(requests) == len(ids) == manifest['actual_rows']
    assert ids <= set(train.example_id)
    return ids


def main():
    train_file = path('data/processed/train.parquet')
    train = pd.read_parquet(train_file, columns=['example_id', 'query_id', 'query', 'fold', 'gain', 'esci_label', 'product_title'])
    digest = sha256(train_file)
    rows, predictions = [], []
    for fold in (0, 1):
        run = path(f'runs/oof_exclude_{fold}_seed42')
        done = read_json(run / 'completion.json')
        provenance = read_json(run / 'provenance.json')
        scores_path = path(f'runs/oof_{fold}_predictions.parquet')
        metrics = read_json(scores_path.with_suffix('.json'))
        held_out = train[train.fold.eq(fold)]
        seen = set(provenance['training_query_ids'])
        expected_seen = set(train.loc[train.fold.ne(fold), 'query_id'])
        scores = pd.read_parquet(scores_path)
        assert not done['smoke_only'] and provenance['exclude_fold'] == metrics['fold'] == fold
        assert digest == provenance['train_sha256'] == metrics['data_sha256']
        assert seen == expected_seen and not seen.intersection(held_out.query_id)
        assert set(scores.example_id) == set(held_out.example_id) and scores.example_id.is_unique
        predictions.append(scores)
        rows.append({'fold': fold, 'scored_queries': held_out.query_id.nunique(),
                     'scored_rows': len(held_out), 'training_queries': len(seen),
                     'training_updates': done['steps'], 'training_minutes': done['elapsed_seconds'] / 60,
                     'scoring_minutes': metrics['wall_seconds'] / 60, 'ndcg10': metrics['ndcg@10']})

    scored = train.merge(pd.concat(predictions), on='example_id', validate='one_to_one').set_index('example_id')
    pairs = pd.read_parquet(path('data/teacher/hard/hard_pairs.parquet'))
    pos = scored.loc[pairs.positive_id].reset_index()
    neg = scored.loc[pairs.negative_id].reset_index()
    assert pos.query_id.eq(pairs.query_id).all() and neg.query_id.eq(pairs.query_id).all()
    assert pos.gain.gt(neg.gain).all() and neg.score.ge(pos.score).all()
    assert (neg.score - pos.score).astype(float).eq(pairs.inversion).all()
    hard = request_ids('hard', train)
    random = request_ids('random', train)
    summary = {'folds': rows, 'total_scored_rows': len(scored), 'hard_pairs': len(pairs),
               'queries_with_hard_pairs': pairs.query_id.nunique(), 'requests_hard': len(hard),
               'requests_random': len(random), 'request_overlap': len(hard & random)}
    for selection, ids in [('hard', hard), ('random', random)]:
        summary[f'{selection}_label_counts'] = scored.loc[sorted(ids)].esci_label.value_counts().to_dict()
        summary[f'{selection}_fold_counts'] = scored.loc[sorted(ids)].fold.value_counts().to_dict()
    write_json('reports/oof_summary.json', summary)

    example = int(pairs.inversion.idxmax())
    example_pos, example_neg = pos.iloc[example], neg.iloc[example]
    report = [
        '# 两折打分与困难商品对',
        '',
        '将训练查询按折分开。每个模型只用另一折训练，再用保留折的全部候选计算排序。'
        '下面的 NDCG 来自训练集内部的保留部分，和首轮模型完整验证集上的指标使用不同查询。',
        '',
        '|打分折|训练查询数|打分查询数|打分行数|NDCG@10|训练分钟|打分分钟|',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for row in rows:
        report.append(f"|{row['fold']}|{row['training_queries']:,}|{row['scored_queries']:,}|{row['scored_rows']:,}|"
                      f"{row['ndcg10']:.4f}|{row['training_minutes']:.1f}|{row['scoring_minutes']:.1f}|")
    report += [
        '',
        f"已核对 {len(scored):,} 条候选各打分一次，查询所在折没有进入给它打分的模型训练。"
        f"挖出 {len(pairs):,} 个困难商品对，覆盖 {summary['queries_with_hard_pairs']:,} 个查询。"
        '每个查询保留至多两个排反幅度最大的商品对，分数相同时也计入困难样本。',
        '',
        f"下面展示分数差最大的一个反序例子，搜索词为 `{example_pos['query']}`，"
        f"query_id 为 `{example_pos.query_id}`。它是按分差选出的个例，样本原始标注与商品内容可能存在歧义。",
        '',
        '|人工等级|商品标题|打分|',
        '|---|---|---:|',
    ]
    for item in [example_pos, example_neg]:
        title = item.product_title[:200].replace('|', '/').replace('\n', ' ')
        report.append(f'|{item.esci_label}|{title}|{item.score:.3f}|')
    report += [
        '',
        f'已导出困难优先与随机两组教师输入，分别有 {len(hard):,} 和 {len(random):,} 条。'
        f'两组选入了 {len(hard & random):,} 条相同候选。每条输入含候选标识、搜索词、商品文字。'
        '属性标签需要教师实际返回并经过审核。',
    ]
    path('reports/OOF_MINING.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(summary, flush=True)


if __name__ == '__main__':
    main()
