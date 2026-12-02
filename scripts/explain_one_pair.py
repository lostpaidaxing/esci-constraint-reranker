"""Read one real TRAIN pair and explain forward/loss/gradients without updating weights."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import pandas as pd
import torch
import torch.nn.functional as F
from esci.common import path, write_json
from esci.model import Ranker, load_tokenizer, tokenize

torch.set_num_threads(2)
manifest=pd.read_parquet(path('data/processed/query_manifest.parquet'))
for qid in sorted(manifest.loc[manifest.split.eq('train'),'query_id'].unique()):
    group=pd.read_parquet(path('data/processed/train.parquet'),filters=[('query_id','==',qid)])
    if group.gain.nunique()>1:
        break
positive=group.sort_values(['gain','product_id'],ascending=[False,True]).iloc[0]
negative=group.sort_values(['gain','product_id'],ascending=[True,True]).iloc[0]
tokenizer=load_tokenizer(path('models/minilm-base'))
model=Ranker(path('models/minilm-base'))
model.eval()
tokens=tokenize(tokenizer,[positive['query'],negative['query']],
                [positive.product_text,negative.product_text],256,torch.device('cpu'))
scores,_=model(tokens)
scores.retain_grad()
loss=F.softplus(-(scores[0]-scores[1]))
loss.backward()
record={'query_id':qid,'query':positive['query'],
        'positive':{'example_id':positive.example_id,'label':positive.esci_label,'title':positive.product_title,
                    'score':float(scores[0].detach()),'d_loss_d_score':float(scores.grad[0])},
        'negative':{'example_id':negative.example_id,'label':negative.esci_label,'title':negative.product_title,
                    'score':float(scores[1].detach()),'d_loss_d_score':float(scores.grad[1])},
        'input_ids_shape':list(tokens['input_ids'].shape),'first_32_tokens':tokenizer.convert_ids_to_tokens(tokens['input_ids'][0][:32]),
        'ranknet_loss':float(loss.detach()),'classifier_gradient_norm':float(model.encoder.classifier.weight.grad.norm()),
        'device':'cpu','model':'original MiniLM','weights_updated':False,
        'note':'eval mode used to remove dropout for a readable example; formal training uses train mode.'}
write_json('reports/one_pair_trace.json',record)
out=f'''# 跟着一个真实样本走完一次训练计算

这份记录来自训练集中的一个真实查询。仅做 CPU 前向、损失、反向传播；**没有执行 optimizer.step，没有修改已保存模型，也不属于 E0 的训练结果**。为了便于复核关闭了 dropout；正式训练会开启训练模式。

## 1. 原始数据

- query_id：`{qid}`
- 查询：**{positive['query']}**
- 商品 A：{positive.product_title}
- A 的人工相关性：**{positive.esci_label}**
- 商品 B：{negative.product_title}
- B 的人工相关性：**{negative.esci_label}**

A 的等级高于 B。这两个商品构成一个比较 pair；模型实际处理两个 query-product 文本对。

## 2. 分词

文本变成整数 token ID。这里 input_ids 的形状是 `{record['input_ids_shape']}`：第一维是两个文本对，第二维是 padding 后的 token 长度，上限 256。

第一个输入的前 32 个 token：

```text
{' '.join(record['first_32_tokens'])}
```

特殊 token 帮助模型区分开头、query 与 product。attention_mask 区分实际 token 和 padding；token_type_ids 区分 query 和 product 两段。

## 3. 模型打分

原始 MiniLM 给 A：**{record['positive']['score']:.6f}**，给 B：**{record['negative']['score']:.6f}**。

只比较相对高低。它们不是概率，也不必落在 0～1。

## 4. 计算排序损失

`loss = log(1 + exp(-(score_A-score_B))) = {record['ranknet_loss']:.6f}`。

当 A 比 B 高很多时，loss 接近 0；排反时 loss 更大。即使已经排对，通常仍存在小的梯度。

## 5. 反向传播

实际计算得到：

- `d loss / d score_A = {record['positive']['d_loss_d_score']:.6f}`
- `d loss / d score_B = {record['negative']['d_loss_d_score']:.6f}`

梯度下降朝梯度的反方向走。因此这个损失倾向于提高 A 的分数、降低 B 的分数。实际优化更新的是产生这些分数的共享模型参数，其他样本会同时影响更新方向，不能保证每一步所有 pair 都改善。

分类/打分头权重的梯度范数为 `{record['classifier_gradient_norm']:.6f}`，说明梯度已经传到了模型参数。

## 6. 正式训练还会多做什么

正式训练将多个 pair 的梯度累积，再由 AdamW 更新参数，并清空梯度。反复处理新样本，每隔一段时间检查完整验证集 NDCG。

本例对应代码：`esci/model.py` 的 tokenize/forward，`esci/train.py` 的 softplus、backward、optimizer 更新部分。可重跑 `python scripts/explain_one_pair.py` 生成这份记录。
'''
path('reports/ONE_PAIR_WALKTHROUGH.md').write_text(out,encoding='utf-8')
print('Wrote ONE_PAIR_WALKTHROUGH.md; no weights updated.')
