# Qwen3-Reranker-4B → GTE-ModernBERT 商品搜索精排实验

执行结果：四个候选训练组中，CE@512 与 LambdaLoss@512 已完成，两个 Qwen 蒸馏组未启动。已实现的推理融合和完整结果见[项目带读](PROJECT_GUIDE.md)与[实验总览](EXPERIMENT_SUMMARY.md)。下文保留启动时的设计及复现说明。

## 这个实验要回答什么

每个查询有一组固定候选商品。Qwen 按同一条英文购物搜索指令给各候选生成一个连续相关性分数。GTE 对每个查询的完整候选列表学习两类信号：人工 ESCI 标签给出的排序，以及 Qwen 在同一列表中分配的相对偏好。部署和学生测速只运行 GTE。

项目复盘见 results/reports/ESCI_PAPER_COMPARISON.md。旧 MiniLM 的首位非 E 查询占约 26%，贡献约 53% 的 @10 损失；这是为新 GTE 实验提出首位诊断的依据。旧分析也发现 256 截断与骨干间差距相关。主实验统一用学生长度 512，新跑同长度 CE 作对照。历史 GTE CE@256 的指数 NDCG@10 为 0.799500。已用同一份已保存预测复算，GTE CE@256 全列表线性 NDCG 为 0.885107，全列表指数 NDCG 为 0.880123；同时含 E/S 的 1808 个查询上，E/S 逆序率为 26.47%。不同数据划分、语言和收益定义的论文结果仅作背景。

## 教师是否需要先微调

首轮使用已训练好的 Qwen3-Reranker-4B 原版。先比较冻结教师与现有 GTE 在验证集的整体排序、首位命中和 E/S 逆序，再决定全量打分。若教师明显偏向泛相关替代品，可单设 ESCI 领域微调教师对照；用训练查询做两折交叉拟合，每个训练查询的软标签由未用该查询微调的教师生成。独立验证集用于比较教师版本，测试集保持锁定。教师微调是后续单独实验，需额外计算两折成本。

## 服务器准备记录

持久盘权重目录为 /data/Qwen--Qwen3-Reranker-4B/snapshots/master，增量包已部署到 /data/esci/qwen-gte-v1。比对 Qwen 官方仓库 revision 22e683669bc0f0bd69640a1354a6d0aebcfeede5 的 LFS SHA-256，两个分片和 tokenizer.json 逐字节一致。索引与两片 safetensors 的 398 个张量名完全匹配，合计 4,021,784,576 个参数。已在服务器离线加载 Qwen3ForCausalLM 并完成一次 BF16 yes/no 前向；探针仅验证加载路径。训练和验证划分、GTE 初始权重、RankNet 参照预测均通过已有清单的指纹核验。训练分词缓存已写入 data/gte_tokens/bec9e330978deb36-2aea6ff4701d063e-512/ids.npy，形状为 377896 × 512。下次直接在已解压的运行目录执行。

|文件|SHA-256|
|---|---|
|model-00001-of-00002.safetensors|cf2e87cbf71fa628961532232e04dd6c19702a0a057f5e2aff95ea1aca4fd488|
|model-00002-of-00002.safetensors|78946d22b7f6456ea7a5358dbdf3982de36c5bac1f166a5fd58e18e31db8048a|
|tokenizer.json|aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4|

历史结果见 [统一验证集指标总表](../results/reports/HISTORICAL_METRICS.md)。

## 先做教师验证

冻结教师权重与购物指令，输入已有 query、product_text，教师长度上限 1024（含提示），左填充，保留回答前缀。取最后位置 yes 与 no 的原始 logit 差；同一查询内用温度 softmax 生成蒸馏分布。训练信号只读 train 的教师输出。valid 的独立目录仅用于验证教师排序质量和相对 GTE 的配对区间。锁定 test 不参与。教师和学生能见到的文本长度不同，蒸馏对照衡量这整套教师信号。

先读 teacher_valid/metrics.json，比较整体 NDCG、Exact@1、E/S 逆序与规格等切片。如果教师整体更弱且关键切片也无优势，优先只跑 CE 与 Lambda，省下 377,896 条训练候选的打分费用。有互补信号再跑 teacher-train。教师每 4096 行原子保存一份分数；重启时核对模型文件、配置、划分、行号与有限值。全量完成后各个 KD 组共读这一份分片，不复制商品文本。教师评分方式参考 [Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen3-Reranker-4B)。

## 学生四组对照

|运行名|人工标签损失|Qwen 分数|
|---|---|---|
|ce|列表 CE|无|
|ce_kd|列表 CE|KL|
|lambda|在线名次 LambdaLoss@10|无|
|lambda_kd|在线名次 LambdaLoss@10|KL|

四组均从同一 GTE 原始权重开始。seed=42，完整训练列表，16 查询一次更新，2 个 epoch、2350 步、学习率 2e-5，按指数 NDCG@10 选最佳验证检查点。训练输入预分词缓存跨组复用。每 250 步及验证点保存续训状态。不要同时在同一张卡上给多个学生测延迟。

- CE 将 E/S/C/I 的 1、0.1、0.01、0 经指数收益转换，再按列表归一化。
- LambdaLoss 每次前向按当前学生分数排位，同分按 product_id。只对不同收益且交换会改变 NDCG@10 的候选对施加 pairwise logistic loss。权重取绝对交换差，每查询按其有效权重之和归一化，再对查询取平均；无有效对的查询硬损失为零。可训练 E/I 对。
- KD 项为 0.25 × T² × KL(教师分布 || 学生分布)，T=2，按完整查询计算，包括 I。温度和系数是首轮预设，尚未调优。
- ce_kd 对 ce 检验蒸馏；lambda 对 ce 检验损失；lambda_kd 分别对 lambda 和 ce_kd 检验组合的边际收益。ce 对历史 ce@256 提供长度参考；历史训练实现与批处理也有变化，该对照仅作参考。

## 租卡后运行

将 qwen-gte-v1.zip 放在 /data/esci。复用既有 data/splits、models、listwise-v1、results/listwise/gte_ce 及原云端 Python 环境。Qwen 权重留在 /data 下原位置。默认自动匹配同级目录；若实际目录名不同或目录下还有 snapshots 层，用 QWEN_MODEL 指向实际含 config.json、分词器及 safetensors 的目录。调用 bash 无需设置脚本可执行位。

```bash
cd /data/esci
unzip -o qwen-gte-v1.zip
cd qwen-gte-v1
bash run.sh teacher-valid 0
# 在另一张卡的独立终端可同时启动 ce
bash run.sh ce 1
# 查看 /data/esci/results/qwen_gte/teacher_valid/metrics.json 后决定是否全量打分
bash run.sh teacher-train 0
bash run.sh lambda 1
# 教师训练集打分完成后
bash run.sh ce_kd 0
bash run.sh lambda_kd 1
```

单卡时均指定 0 并顺序运行。两卡时各组在独立终端运行；长任务用 tmux 或 nohup。先完成 ce，再启动后续学生组以复用分词缓存。为了使组合对照的结果文件包含两个单方法，最后完成 lambda_kd。

## 成果位置与解释

- data/qwen4b_scores/{train,valid} 分开保存教师分数和来源指纹；data/gte_tokens 保存学生缓存。
- results/qwen_gte 保存逐候选预测、逐查询 NDCG、最佳步、配对 bootstrap 差值和推理性能。models/qwen_gte 保存最佳权重和断点。logs/qwen_gte 按阶段记录。
- 主指标指数 NDCG@10，同时报告指数 @5、全列表线性及指数 NDCG、Exact@1、Irrelevant@1、Exact MRR@10、候选内 Exact Recall@5、切片和 E/S 逆序率。后者按查询计算排在 E 前面的 S/E 对占比，再对同时含 E 和 S 的查询宏平均；同分沿用商品 ID 决胜。P50/P95 使用同一固定查询抽样，每请求 20 个候选，包含分词。
- 查询级配对 bootstrap 2000 次反映验证集查询抽样波动。单种子验证后再决定是否复核多种子，以及冻结方案做一次独立测试。训练集、软标签及未知测试表现均不得写成效果提升。

