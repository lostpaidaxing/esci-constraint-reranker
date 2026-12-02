import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from esci.common import path,read_json,write_json

run='runs/e0_3060_seed42_v2'
done=read_json(path(run)/'completion.json')
best=read_json(path(run)/'best_metrics.json')
base=read_json('runs/b1_pretrained/valid_predictions.json')
delta=read_json('reports/e0_vs_b1_valid.json')
text=f'''# 当前进度：第一轮监督训练已完成

## 建议阅读顺序

1. [学习路线与补课清单](docs/LEARNING_ROADMAP.md)：业务、执行顺序、阶段验收与可复制到新会话的学习提问。
2. [一个真实商品对的训练计算](reports/ONE_PAIR_WALKTHROUGH.md)：token、分数、损失和梯度。
3. [十个真实查询的排序对照](reports/learning_examples.md)：B1 与 E0 的差别。
4. [E0 结果与待审查案例](reports/E0_FIRST_RUN.md)。

## 实际完成

- RTX 3060 Laptop 6GB 上完成 2 个 epoch，共 {done['steps']} 次参数更新。
- 计时（含验证与保存）{done['elapsed_seconds']/60:.1f} 分钟；峰值 PyTorch allocated 显存 {done['peak_allocated_mb']:.1f} MiB。
- B1 原始 MiniLM 验证集 NDCG@10：{base['ndcg@10']:.4f}。
- E0 最佳验证集 NDCG@10：**{best['ndcg@10']:.4f}**，step={best['step']}。
- 差值 {delta['delta_b_minus_a']:+.4f}；查询配对 bootstrap 95% CI=[{delta['ci95'][0]:.4f}, {delta['ci95'][1]:.4f}]。
- 这是单种子、使用验证集选 checkpoint 的探索结果；不替代多种子复核和最终测试。
- 正式模型为 `results/{run}/best`。预测和 provenance 在该实验结果目录，逐步日志在 `logs/{run}/train_log.jsonl`。

## 发现与修复

首次运行 `runs/e0_3060_seed42` 因取样瓶颈在早期停止，不参与效果比较。改用预先生成的记录与数组后，正式训练可在本机完成。回归测试确认相同 seed 的取样 ID 一致，当前 10 项测试通过。

训练集中发现“不可充电无线鼠标”查询下有可充电商品被标为 E 的疑点，见 `reports/TRAIN_LABEL_AUDIT.md`。没有改写原标签。案例册包含改善和退步样本，具体失败原因待人工核查。

## 后续顺序

1. 人工阅读失败案例，区分模型问题、截断与标注疑点。
2. 两折 OOF 训练与评分，从训练分区挖掘困难样本。
3. 教师试标和审查，确定服务与预算后扩量。
4. E1/E2/E3 对照，检查收益来自哪里。

本轮没有付费 API 调用、真实教师标注或最终测试集效果评测。4090/A100 尚未实测；现有 3060 已能完成第一阶段。

准备阶段历史见 PREPARATION_STATUS.md，运行说明见 docs/GPU_RUNBOOK.md。
'''
path('CURRENT_STATUS.md').write_text(text,encoding='utf-8')
write_json('reports/e0_stage_summary.json',{'run':run,'completion':done,'best':best,'comparison':delta})
print('Updated CURRENT_STATUS.md')
