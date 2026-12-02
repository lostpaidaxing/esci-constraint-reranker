import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import json
import shutil
import pandas as pd
from esci.common import path, read_json, write_json
from esci.metrics import paired_bootstrap

data = read_json('reports/data_audit.json')
cpu = read_json('runs/smoke_cpu/completion.json')
gpu = read_json('runs/smoke_3060/completion.json')
bm25 = read_json('runs/bm25_valid/metrics.json')
pretrained = read_json('runs/b1_pretrained/valid_predictions.json')
latency = read_json('reports/latency_3060.json')
tests = path('logs/console/logs-tests.txt').read_text(encoding='utf-8-sig')
if '9 passed' not in tests or 'failed' in tests:
    raise ValueError('Expected current validation suite to pass')
report = {'stage': 'preparation_complete_not_research_complete', 'tests': tests.strip(),
          'data': data['splits'], 'cpu_smoke':cpu, 'gpu_smoke':gpu,
          'bm25_valid':bm25,'pretrained_valid':pretrained,'latency':latency,
          'not_done':['Full E0 supervised training','OOF training and mining','Real teacher annotation/review',
                      'E1/E2/E3 experiments','Final test scoring','4090/A100 runtime validation'],
          'storage_root':str(path('.'))}
write_json('reports/preparation_summary.json', report)
for source, target in [('runs/smoke_cpu/completion.json','reports/cpu_smoke.json'),
                       ('runs/smoke_3060/completion.json','reports/gpu_smoke.json'),
                       ('runs/bm25_valid/metrics.json','reports/bm25_valid.json'),
                       ('runs/b1_pretrained/valid_predictions.json','reports/pretrained_valid.json')]:
    shutil.copyfile(path(source),path(target))
a = pd.read_parquet(path('runs/bm25_valid/per_query.parquet'))
b = pd.read_parquet(path('runs/b1_pretrained/valid_predictions_per_query.parquet'))
write_json('reports/bm25_vs_pretrained_valid.json',paired_bootstrap(a,b))
status = f'''# 准备工作状态

**准备工作已完成，可以开始正式监督训练。当前不是完整研究结果。**

## 已完成并实际验证

- 官方数据约 1.16GB，按 Git LFS SHA256 与文件大小校验；元数据无缺失连接，查询划分无规范化同名重叠。
- 训练：{data['splits']['train']['queries']:,} queries / {data['splits']['train']['rows']:,} pairs。
- 验证：{data['splits']['valid']['queries']:,} queries / {data['splits']['valid']['rows']:,} pairs。
- 官方测试：{data['splits']['test']['queries']:,} queries / {data['splits']['test']['rows']:,} pairs，仅做结构审计，未做模型效果评测。
- MiniLM 权重已下载并固定 revision。
- 9 项测试通过，包括含属性损失的合成微型训练和 checkpoint 重新加载。
- 实际 ESCI 数据上 CPU 2 步、RTX 3060 Laptop 6GB 上 GPU 10 步训练/验证通过。
- 3060 冒烟峰值 **PyTorch allocated** 显存 {gpu['peak_allocated_mb']:.1f} MiB；不是整机显卡总占用，也不是完整训练显存上界。
- 完整验证集 B0 BM25 NDCG@10 **{bm25['ndcg@10']:.4f}**；B1 原始 MiniLM **{pretrained['ndcg@10']:.4f}**。
- 30 个单请求、每请求 20 候选、长度 256 的本机延迟：P50 {latency['p50_ms']:.1f}ms / P95 {latency['p95_ms']:.1f}ms。包含分词，不包含网络；不是生产并发压测。

## 已准备但尚未开展

RankNet 正式训练、OOF 防泄漏评分和困难样本挖掘、教师输入导出、人工审核后的属性标签导入、属性辅助训练、配对 bootstrap 及最终 test 入口均有代码与配置。

还没有真实教师标注，没有付费 API 调用，没有正式 E0/E1/E2/E3 训练，没有兼容性人工金标准。当前自动切片只说明 query 含某类词形，不能用来声称兼容性判断准确率。

4090/A100 的配置已准备，尚未在这些硬件验证。Windows 本机 .venv 继承已有 E 盘 Anaconda 环境包；云端须新建 Linux 环境。

## 下一步

**建议先在现有 3060 上尝试第一轮 E0，暂不急着租 A100。** 当前小模型的显存需求很低。完整训练速度还需实际运行确认，若耗时不合适再迁移 4090。

```powershell
# 从项目根目录执行
. .\\scripts\\env.ps1
& .\\.venv\\Scripts\\python.exe -u -m esci.train --config configs/baseline_3060.yaml
```

完整流程见 `docs/GPU_RUNBOOK.md`。运行包 `dist/esci-gpu-ready.zip` 包含代码、处理好的数据、初始模型、配置及报告，不包含 .venv、缓存、原始大文件和 API 密钥。

## 当前观察

2000 条训练样本抽查中，256 token 下约 35.3% 的商品文本会截断。代码已屏蔽截断后不可见证据的 match/conflict 辅助标签。未来应将 384/512 长度作为对照，而非仅给改进模型增加上下文。

规格/配件自动切片在验证集中分别只有 65/59 个 query，统计不确定性较大，需报告样本量并逐步建立独立人工审查集。
'''
path('PREPARATION_STATUS.md').write_text(status,encoding='utf-8')
print('Wrote PREPARATION_STATUS.md and reports/preparation_summary.json')
