# 完整候选列表训练与折外自蒸馏

MiniLM 和 GTE 各自从原始权重训练两组。第一组只用列表交叉熵，第二组在同一目标上加入本骨干的折外分数。旧属性监督实验已归档。各组复用固定的美国站 ESCI 划分。本包用于已有 test-esci 文件系统。

## 训练口径

每个查询使用全部候选。硬目标为 `p_i=(2^gain_i−1)/Σ_j(2^gain_j−1)`，其中 E/S/C/I 的 gain 分别为 1、0.1、0.01、0；学生的预测分布为同查询全部 logits 的 softmax。对 I 的负对数概率系数为 0，但 I 仍参与归一化。多个 E 均分各自对应的目标质量。全零列表的硬损失为零。每个查询对总损失的权重相同。

软目标是本骨干未见该查询的折外模型分数经温度 T=2 的查询内 softmax。软损失为 T² × KL(OOF 分布 || 学生分布)，包含 I。β=0 与 0.25 分别对应纯列表训练和融合训练；这两个超参数值是首轮预设。交叉编码器分别编码每个“查询、商品”对，完整列表共同计算一次损失。超过 24 个候选时分块前向并在反向重算，保留同一个列表分母。训练集列表有 8–188 个候选。

两组共用 seed 42、BF16、长度 256、学习率 2e-5、16 个查询累积一次更新、2 个 epoch，每组 2,350 步。历史 RankNet 与新实验的训练步数相同，实际编码候选次数及计算量不同。每 500 步及每个 epoch 末评估，按验证集指数 NDCG@10 选权重。历史 RankNet 当时按直接收益选模，MiniLM 历史预测为 FP16；融合效果优先比较同环境、同选模规则的 CE 与 CE+KL。测试集不参与训练、调参或选模。

## 上传和启动

只需上传 E 盘 ESCI-upload 文件夹中的 listwise-v1.zip 到持久盘 /data/esci。已有 data/splits、models/minilm-base、models/gte-base。增量包带一份共享 OOF 表（example_id、fold、minilm、gte）、两套 RankNet 验证预测、代码、数据指纹及启动脚本。准备时核验每折训练查询与打分查询互斥、预测逐条覆盖训练集、两个来源对应相同训练划分。启动时再次核验包内文件、训练/验证集和起始权重。

在服务器执行：

```bash
cd /data/esci
unzip -n listwise-v1.zip
cd listwise-v1
nvidia-smi -L
bash run.sh minilm 0 smoke
bash run.sh gte 1 smoke
nohup bash run.sh minilm 0 > /data/esci/logs/listwise-minilm-launch.log 2>&1 </dev/null &
nohup bash run.sh gte 1 > /data/esci/logs/listwise-gte-launch.log 2>&1 </dev/null &
```

同一台双卡机中 0 与 1 对应不同显卡。若租两台单卡机，两台均挂载 test-esci，各自在本机使用编号 0，分别运行 minilm 和 gte。每张卡先训练纯 CE，再训练 CE+KL。默认复用 /data/esci/esci-gte-v2-server/.gte-venv/bin/python；新镜像需有 CUDA PyTorch，可用独立环境安装包内 requirements-cloud-gte.txt 并设置 PYTHON 为解释器绝对路径。smoke 含最短及最长训练查询、3 个验证查询，结果目录有独立后缀。

## 产物与指标

- /data/esci/results/listwise/ 保存最佳验证指标、逐查询分数、完整验证预测和完成标记。主指标为指数收益 NDCG@10，同时给出 NDCG@5、型号/规格/配件查询切片。按查询配对 bootstrap 2,000 次计算 NDCG@10 差值区间。
- Exact@1 与 Irrelevant@1 分别回答首位商品完全匹配或无关的查询比例。Exact MRR@10 衡量前十中用户多早遇到第一个 Exact；未遇到记零。Exact Recall@5 衡量前五覆盖给定候选中多少 Exact，在有 Exact 的查询上宏平均并报告分母。
- latency.json 使用选中的权重，同卡对最多 100 个固定查询各取 20 个候选，预热后测串行 P50/P95、每秒查询数和峰值已分配显存，含分词、推理及结果返回 CPU。该实验衡量重排阶段，线上点击率和成交率需要线上数据。
- /data/esci/models/listwise/ 存最佳权重与续训状态，/data/esci/logs/listwise/ 存日志。每 250 步及验证点原子写续训文件，使用相同启动命令会从最近断点继续。两卡同时运行时请保留至少 10 GiB 可用持久盘空间。
