"""Human-readable final report after the two arms and the paired latency benchmark."""
from esci.common import read_json
from scripts.ranknet_historical_errors import markdown
from esci.ranknet_evidence import RESULT, ARMS, LENGTH


def rate(record):
    total=record['pairs']
    if not total:
        return '—'
    return f"{record['after_correct']:,}/{total:,} ({record['after_accuracy']:.2%})"


def main():
    comparison=read_json(RESULT/'comparison.json')
    final=comparison['final']
    latency=read_json(RESULT/'latency.json')['models']
    rows=[f'# GTE RankNet 50% 双组对照 · {LENGTH} token','',
          '主表使用第 2,350 步。两组共用查询、初始权重、512-token 长度与优化步数。普通 RankNet 用随机异级对，联合组用 50% 难例混采和证据监督。','',
          '|模型|指数 NDCG@5 / @10 / 全列表|Exact@1|Irrelevant@1|E/S 逆序率|P50 / P95 / P99（ms）|',
          '|---|---|---:|---:|---:|---|']
    for arm in ARMS:
        m=final[arm]['metrics']['system']
        t=latency[arm]
        rows.append(f"|{arm}|{m['exp5']:.5f} / {m['exp10']:.5f} / {m['expfull']:.5f}|"
                    f"{m['exact1']:.2%}|{m['irrelevant1']:.2%}|{m['inversion']:.2%}|"
                    f"{t['p50_ms']:.1f} / {t['p95_ms']:.1f} / {t['p99_ms']:.1f}|")
    paired=final['joint_minus_ranknet']
    lo,hi=paired['ci95']
    rows+=['',f"joint 减 ranknet 的指数 NDCG@10 差 {paired['exp10_delta']:+.5f}，配对 95% 区间 [{lo:+.5f}, {hi:+.5f}]。",'',
           '|固定商品对集合|训练前原始 GTE|RankNet 训练后|joint 训练后|joint 修对 / 新错|',
           '|---|---:|---:|---:|---:|']
    pools={arm:read_json(RESULT/arm/'train_pool_accuracy.json') for arm in ARMS}
    for title,source,key in [
        ('训练挖掘池（主头）',pools,'all'),('训练挖掘池中实际被抽过（主头）',pools,'seen_during_training'),
        ('验证全部异级对',None,'all'),('验证原始 GTE 错对',None,'initial_misses'),
        ('验证原始 GTE 错对 · 仅 E/S',None,'initial_misses_ES'),
        ('历史普通 RankNet 错对',None,'ordinary_ranknet_misses'),('历史普通 RankNet 错对 · 仅 E/S',None,'ordinary_ranknet_misses_ES'),
        ('本轮纯 RankNet 错对',None,'current_ranknet_misses'),('本轮纯 RankNet 错对 · 仅 E/S',None,'current_ranknet_misses_ES'),
        ('本轮纯 RankNet 原已排对',None,'current_ranknet_correct'),('验证旧 50% 错对',None,'old50_misses'),('验证旧 50% 错对 · 仅 E/S',None,'old50_misses_ES'),
        ('验证原始 GTE 和旧 50% 均错',None,'both_missed'),('验证原始 GTE 原已排对',None,'initial_correct')]:
        source=source or {arm:final[arm]['audit'] for arm in ARMS}
        a,b=(source[arm][key] for arm in ARMS)
        before='—' if b['pairs']==0 else f"{b['before_correct']:,}/{b['pairs']:,} ({b['before_accuracy']:.2%})"
        rows.append(f"|{title}|{before}|{rate(a)}|{rate(b)}|{b['corrected']:,} / {b['newly_wrong']:,}|")
    rows+=['','识别指同一查询内将高标签商品排在低标签商品之前。同分按商品 ID 升序。训练池只比较主头；验证集使用最终可部署的完整顺序。新错是训练前排对、训练后排错的对。原模型错对子集的训练前识别率由定义为零。','',
           '逐候选预测、开关门控差异、最佳步复核、查询级首位转移、查询宏平均识别率与其他业务指标见同目录 comparison.json、两组的 step_* 目录及 latency.json。']
    rows+=['','## 各参考模型原来排错的对，joint 修回了多少','',
           '|参考模型|范围|修对数 / 该参考原错对数|修复率|新错数 / 该参考原正确对数|',
           '|---|---|---:|---:|---:|']
    for ref,title in [('historical_ordinary_ranknet','历史普通 RankNet'),('historical_hard50_ranknet','历史难例 50% RankNet'),
                      ('current_ordinary_ranknet','本轮普通 RankNet'),('initial_gte','本轮训练前原始 GTE')]:
        for key in ('all','ES'):
            v=final['repairs_by_reference'][ref]['joint'][key]
            rate_text='—' if v['repair_rate'] is None else f"{v['repair_rate']:.2%}"
            rows.append(f"|{title}|{key}|{v['fixed']:,} / {v['wrong_before']:,}|{rate_text}|"
                        f"{v['newly_wrong']:,} / {v['correct_before']:,}|")
    rows+=markdown(latency)
    dest=RESULT/'REPORT.md'
    tmp=dest.with_suffix('.tmp')
    tmp.write_text('\n'.join(rows)+'\n',encoding='utf8')
    tmp.replace(dest)


if __name__=='__main__':
    main()
