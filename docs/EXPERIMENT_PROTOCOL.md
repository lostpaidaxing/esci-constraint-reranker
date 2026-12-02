# 实验协议（v1）

历史协议：本页记录 v1 的预设，包括普通微调和属性监督。最终列表训练、验证指标与预算方案以[端到端项目带读](PROJECT_GUIDE.md)和对应运行 JSON 为准。

研究问题：在固定候选商品列表中，离线大模型提供的属性约束监督，能否改善小模型在型号、规格、商品类型等查询上的排序？

## 数据与评测

- 官方 Amazon ESCI，US，small_version=1。测试集保留官方候选和全部记录。
- 官方训练集按规范化查询（HTML 清理、合并空白、casefold）划出约 10% 验证集。碰到训练与测试同名查询时隔离训练记录。实际本次无此重叠。
- 只保证上述同名查询无泄漏；语义近重复尚未全面人工审查，不声称完成语义去重。
- 商品跨划分出现是此任务的允许设置；这不是商品冷启动评测。
- 本项目以论文第 3.1 节列出的 E=1、S=0.1、C=0.01、I=0 作为 DCG 的直接收益。赛题页的指数公式及两种算法的实测对照见下文。
- NDCG@5/10 按 query_id 宏平均；相同分数按 product_id 字典序打破平局；零 IDCG 查询计 0，并报告个数。当前三份数据均无零 IDCG 查询。
- 本项目固定 @10 与官方公布的其他 cut-off/评测口径不保证直接可比。
- 所有输出必须恰好覆盖该评测分区的候选 ID。测试需要显式 --allow-test，仅在验证集选完模型后使用。
- BM25 的 IDF 只使用训练分区去重商品，不使用验证或测试商品统计。

## DCG 公式与验证集对照

AIcrowd 赛题页用 `2^rel_i − 1` 作为公式分子，同一节也把 E/S/C/I 对应的 `1/0.1/0.01/0` 称作 gain。Amazon 论文第 3.1 节给出相同的四个 gain。若将它们视为公式中的 `rel`，指数变换后的收益依次为 `1/0.071773/0.006956/0`。E 对 S 的收益比从 10 倍上升到约 13.93 倍，E 与 I 的收益差仍为 1。两种算法都按位置除以 `log₂(i+1)`，再用同口径的理想排序归一化。 [AIcrowd 赛题说明](https://www.aicrowd.com/challenges/esci-challenge-for-improving-product-search#task-1-query-product-ranking) · [ESCI 论文 §3.1](https://arxiv.org/html/2206.06588#S3.SS1)

公开 GitHub 基线调用 `trec_eval` 的自定义 gain 参数，`trec_eval` 将参数直接代入 DCG。此外，基线导出脚本编码 `S=2、C=3`，执行脚本却指定 `2=0.01、3=0.1`，两处合起来会把论文中的 S 和 C 收益对调。我们以论文的标签顺序及直接收益作为项目主口径，指数版本用于检查结论对该选择是否敏感。AIcrowd 私有评测器的实际实现未核实。 [基线导出脚本](https://github.com/amazon-science/esci-data/blob/main/ranking/prepare_trec_eval_files.py#L42-L47) · [基线执行脚本](https://github.com/amazon-science/esci-data/blob/main/ranking/launch-predictions-task1.sh#L44-L51) · [trec_eval 实现](https://github.com/usnistgov/trec_eval/blob/main/m_ndcg.c#L38-L52)

用 2,089 个验证查询的同一批已保存预测复算，同一行只改变收益定义。先用直接收益重算，并核对 NDCG@5/10 与原报告一致。

|模型|直接收益 NDCG@10|指数收益 NDCG@10|
|---|---:|---:|
|BM25|0.700839|0.693113|
|原始 MiniLM|0.743789|0.737079|
|E0 普通监督训练|0.774893|0.768721|
|E1 增加困难样本|0.501506|0.487767|
|E1 10% 混采对照|0.772241|0.766016|

两种口径均得出 E0 高于原始 MiniLM、E1 明显低于 E0。指数一列使用按直接收益选出的同一份 checkpoint，评价的是收益定义对已保存排序的影响。

## 固定输入与切片

product_title、brand、color、bullet_point、description 有固定单词预算，之后 WordPiece 以 max_length=256 截断商品侧，query 至多 48 token。长文本处理的 384/512 实验必须对基线和改进模型同时进行。

三个自动切片只是 query 的正则特征：model_number_query、specification_query、accessory_query。它们不是真实兼容性/冲突标签，不用其指标声称“约束违反率”。真正的约束违反率需要另行人工标注冻结评测集。

## 实验矩阵

|实验|排序样本|教师属性监督|
|---|---|---|
|B0|BM25，无训练|无|
|B1|原始 MiniLM，无领域训练|无|
|E0|均匀同查询异等级 pairs|无|
|E1|同一批 OOF 困难 pairs，50% 混采|无|
|E2|与 E0 完全相同|困难+随机混合选样，人工审查后|
|E3|与 E0 完全相同|相同预算随机选样，人工审查后|

在 50% 与 10% 混采验证对照后，E2/E3 选择沿用 E0 的普通排序采样。E2 对 E0 衡量属性标签的贡献，E2 对 E3 比较教师样本选择。审查后按实际标注数和训练中见到的属性监督量报告差异。见 [困难样本训练复盘](../results/reports/E1_HARD_SAMPLING.md)。

- 所有实验从同一个基础权重开始，seed、epoch、有效 pair batch=64、pairs_per_query=4 保持一致。
- 3060/4090/A100 的 micro-batch 不同，但有效 pair batch 一致。精度存在 fp16/bf16 差异，关键对照优先在同一硬件运行。
- 两折 OOF：用 fold!=k 训练，用该模型对 fold==k 的完整候选打分。数据哈希、分区和训练查询成员必须通过检查。
- 不把验证/测试错误拿去生成训练标注。验证集用于超参数和 checkpoint 选择。
- 学生 loss=RankNet+lambda*属性 CE，起始 lambda=.2；unknown 是第三类，不适用为 -100。
- match/conflict 必须保留输入原文证据；若学生输入被截断导致证据不可见，该辅助标签屏蔽。unknown/不适用不伪造成冲突。
- 教师提供的 JSON 中不接收其自报 confidence 作为概率，不覆盖 ESCI 人工标签。
- JSON 结构/证据子串校验只能保证形式有效，仍需人工质量审查。

实际训练样本发现属性约束与 ESCI 标签可能冲突（见 results/reports/TRAIN_LABEL_AUDIT.md）。保留原始基准标签；若后续人工约束评测与 NDCG 趋势不一致，分别报告，不能悄悄改写测试标签。此个例不用于推断全数据噪声比例。

## 报告

核心 E0/E1/E2 对比建议 3 个种子，报告 query 配对 bootstrap 95% CI。相同分区的 per_query parquet 可用 esci.metrics 比较。

同时报告标注调用费用、接受率、属性类型分布、样本重复率、实际被看到的属性监督量、GPU 时间、显存、固定候选数下延迟。

不得把离线 NDCG 或模拟改进描述为点击率、转化率、GMV 的线上提升。CPU/GPU 冒烟分数不作为模型效果结论。
