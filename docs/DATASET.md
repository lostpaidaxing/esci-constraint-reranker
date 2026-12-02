# 项目数据集说明

我们使用 Amazon Shopping Queries Dataset（ESCI）的美国站点 `product_locale=us`，以及商品排序任务标记 `small_version=1`。**一行对应一个搜索词和一个候选商品，附有人工相关性标签。** 同一搜索词会出现多次，每次对应一个不同的候选。完整数据集还含有其他站点和任务版本。见 [官方数据说明的本地副本](../data/raw/upstream_README.md)。

## 处理前的两张表

|本地文件|全站点原始行数|一行表示什么|主要字段|
|---|---:|---|---|
|`data/raw/shopping_queries_dataset_examples.parquet`|2,621,288|对一个搜索词和一个候选商品的人工判断|`example_id`、`query_id`、`query`、`product_id`、`product_locale`、`esci_label`、`small_version`、`large_version`、`split`|
|`data/raw/shopping_queries_dataset_products.parquet`|1,814,924|某个站点的一件商品资料|`product_locale`、`product_id`、`product_title`、`product_brand`、`product_color`、`product_bullet_point`、`product_description`|

以真实验证查询 **`baofeng usb charger`**（宝锋对讲机 USB 充电器）举例。它有 16 个候选。下表各选一个候选示范四种原始标签，标题用中文缩写，编号可在文件中查到。

|候选商品|`product_id`|`esci_label`|含义|项目增益 `gain`|
|---|---|---|---|---:|
|宝锋 UV-82 系列 USB 充电线|`B06W9DPB34`|E|Exact，准确匹配|1.00|
|兼容宝锋 UV-5R 的车载电源适配器|`B00DGW6ODG`|S|Substitute，替代品|0.10|
|宝锋 UV-5R 对讲机加大容量电池|`B00ATTVKFQ`|C|Complement，配套品|0.01|
|适配宝锋对讲机的 Nagoya 天线|`B00KC4PWQQ`|I|Irrelevant，与购买 USB 充电器的需求无关|0.00|

人工标签针对的是**搜索词和商品的关系**。同一件电池在搜索充电器时是配套品，在搜索对应电池时可能是准确匹配。`gain` 是项目评测为不同等级规定的分值，训练时也用它来确定商品对的先后。

## 一条记录怎样变成模型输入

跟踪上表的电池。在原始样本表里，`example_id=278065` 这一行记录 `query_id=13036`、`product_id=B00ATTVKFQ`、`product_locale=us`、`esci_label=C`，官方 `split=train`。它的标题、品牌 `ExpertPower`、颜色 `Black` 和详细介绍来自商品表中同站点同商品 ID 的记录。

1. 从样本表筛出美国站点的排序样本。按 `(product_locale, product_id)` 左连接商品表，多条标注可以连接到同一商品记录。
2. 清理文本里的 HTML 标签和多余空白，把缺失文本转成空字符串，ID 转成字符串。保留清理后的商品字段。商品要点里的换行在这里被合并为空格。
3. 按标题、品牌、颜色、要点、描述的顺序拼成 `product_text`。各字段最多保留 100、20、15、120、150 个按空白分隔的词，空字段略过。
4. 从官方训练集按规范化搜索词划出约 10% 作为验证集。同一个搜索词的所有候选一起分配。官方测试集按原划分保留。电池这一行跟随查询 13036 进入本项目的 `valid.parquet`。
5. 模型打分时，将 `query` 和 `product_text` 作为两段文本送入对应学生模型的分词器。查询最多 48 个 token，主模型 GTE CE@256 的两段合计最多 256 个 token（含分隔符）。分词和截断在训练或评分时发生，Parquet 仍保留文字。

处理后这条记录可以这样读。商品要点和描述在这里缩短展示。

```text
example_id  278065
query_id    13036
query       baofeng usb charger
product_id  B00ATTVKFQ
esci_label  C
gain        0.01
split       valid
query_key   baofeng usb charger
fold        1
slices      accessory_query

product_text
  product_title: Baofeng ExpertPower UV-5R Extended True Capacity Battery (Model: BL-5L, 3800 mAh, Black) DM-5R
  product_brand: ExpertPower
  product_color: Black
  product_bullet_point: Compatibility - A detailed list of compatible radios is listed in the description. …
  product_description: …
```

|处理后的字段|用途|
|---|---|
|`example_id`、`query_id`、`product_id`|定位标注行、把同一查询的候选分在一起、连接商品和预测结果|
|`query`、`product_text`|给模型打分的两个文本输入|
|`esci_label`、`gain`|原始人工等级、项目使用的数值增益|
|`product_title`、`product_brand` 等商品字段|查阅单独字段和原文证据|
|`split`、`query_key`、`fold`|划分结果、规范化查询、两折编号。两折训练只使用 `split=train` 内的折号|
|`slices`|按查询文字匹配型号、规格和配件关键词，用于分组观察 NDCG|
|`product_locale`、`small_version`、`large_version`|保留来源站点和任务版本标记|

## 三份处理后的数据

|文件|搜索词数|候选标注行数|E|S|C|I|用途|
|---|---:|---:|---:|---:|---:|---:|---|
|`train.parquet`|18,799|377,896|163,662|132,992|17,114|64,128|训练和挖掘困难样本|
|`valid.parquet`|2,089|41,757|18,157|14,636|1,976|6,988|选模型、比较结果、阅读案例|
|`test.parquet`|8,956|181,701|79,708|63,563|8,099|30,331|方案确定后的最终评测|
|合计|29,844|601,354|261,527|211,191|27,189|101,447|美国站点排序子集|

训练集和验证集每个查询的候选数中位数均为 16。不同查询的候选数会变化，这两份文件中分别观察到 8–188 和 8–98 个候选。所有样本都找到了对应的商品记录，有一条训练行的商品标题为空。规范化后同名查询没有跨分区。表里还可能出现语义相近的不同查询，以及同一商品出现在不同查询和分区。具体数量、标签分布和文件哈希见 [处理清单](../data/processed/manifest.json)。

训练时会临时从同一查询的候选行中抽取不同等级的**商品比较对**。例如在训练查询中找到一行 E、另一行 C，模型分别打分，损失推动 E 的分数高于 C。一个比较对需要两行数据。上面的充电器查询属于验证集，供这里讲解和评测。可继续对照 [真实训练商品对](../results/reports/ONE_PAIR_WALKTHROUGH.md)。

想看更多数据，可以打开 [50 个验证查询的候选表](../data/processed/audit_valid_50_queries.csv)。表中同一个 `query_id` 下的行组成一组候选。另有 [十个查询的候选与排序对照](../results/reports/learning_examples.md)。

## 找到困难样本后会生成什么

|产物|一条记录是什么|字段举例|
|---|---|---|
|两折预测 Parquet|一个训练候选的保留折分数|`example_id`、`score`|
|困难商品对 Parquet|同一查询中一对等级不同、被排反或打平的商品|`query_id`、`positive_id`、`negative_id`、`inversion`。两个 ID 指向样本表的 `example_id`，较高等级在 `positive_id`|
|教师请求 JSONL|交给教师的一件候选商品及其查询|`example_id`、`query`、`product_text`。请求只提供待判断的文字和标识|
|审核后的属性标签 JSON|同一候选的四项属性标签及证据|`example_id`、`labels`、`evidence`、教师标识和提示词版本|

一次 rank loss 需要两个候选的原始等级关系。辅助属性损失跟随每个候选，只在该候选有可用的审核标签时参与更新。旧方法的汇总见[最终指标](../results/reports/teacher_attribute_final.json)。

已生成的两折预测覆盖全部 377,896 条训练候选。困难商品对表含 35,974 行，困难优先和随机选样各导出 1,000 条教师请求，其中 202 条重合。请求引用的是训练候选，此处是旧属性监督流程。新方案的冻结 Qwen 排序分数按 example_id 与候选连接，用于验证集融合回放。见 [挖掘报告](../results/reports/OOF_MINING.md)。
