# 注意力机制对Seq2Seq机器翻译性能的影响研究与实践

## 1. 数据与设置

数据采用 PyTorch 官方 Seq2Seq 教程对应的 eng-fra 平行语料，下载地址：https://download.pytorch.org/tutorial/data.zip，获取日期为 2026-12-06。原始文件保存在 data/eng-fra.txt，原始压缩包保存在 data/data.zip。PyTorch 教程说明来源链路为 Tatoeba/ManyThings；具体许可应以原始分发页为准，通常按 CC BY 条款使用并保留署名信息。

原始 135,842 行；规范化 Unicode、统一小写、空格化标点、去除重复句对，并限制法语/英语句长不超过 20 token 后保留 134,630 对。固定 seed=42，完整划分为训练 107,704、验证 13,463、测试 13,463，比例 80%/10%/10%。词表只从训练集建立，并包含 PAD、UNK、SOS、EOS。

首轮完整数据观察显示，注意力模型在完整训练集上单 epoch 超过 8 分钟。为完成三种子、两模型的可复查课程实验，正式运行使用固定划分文件前 20,000/2,000/2,000 条，最多 3 epoch；这一调整已记录在 README 和 configs/formal.json 中。

## 2. 模型与超参数

两模型均使用 embedding=64、GRU hidden=128、1层、dropout=0.1、Adam 学习率 0.001、batch size=64、teacher forcing ratio=0.5、梯度裁剪 1.0、验证损失早停 patience=2。验证/测试阶段均自回归生成，不输入真实目标词；PAD 不参与损失；attention mask 屏蔽源序列 padding。

baseline 参数量 5,307,890；Bahdanau attention 参数量 8,230,642。参数量差异需要在解释结果时保留，不能把全部差异都归因于注意力机制。

## 3. 单次结果

|模型|seed|最佳epoch|测试BLEU|测试chrF|测试损失|参数量|训练秒数|
|---|---:|---:|---:|---:|---:|---:|---:|
|baseline|42|3|0.782|7.308|5.038|5,307,890|41.8|
|attention|42|3|5.306|14.227|4.365|8,230,642|63.3|
|baseline|1234|3|0.408|7.779|5.010|5,307,890|41.6|
|attention|1234|3|4.871|12.742|4.377|8,230,642|63.5|
|baseline|2026|3|1.763|9.183|5.014|5,307,890|42.0|
|attention|2026|3|5.997|14.902|4.465|8,230,642|63.2|

SacreBLEU 完整 signature：nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0。

## 4. 均值与标准差

- baseline：BLEU 0.985±0.572；chrF 8.090±0.796；测试损失 5.021±0.012。
- attention：BLEU 5.391±0.464；chrF 13.957±0.902；测试损失 4.403±0.045。

## 5. 句长分析（seed 42）

|模型|源句长度|样本数|BLEU|chrF|
|---|---|---:|---:|---:|
|baseline|1–5|361|0.273|4.817|
|baseline|6–10|1340|0.636|7.299|
|baseline|11–15|270|1.395|8.533|
|baseline|16+|29|0.739|8.167|
|attention|1–5|361|2.643|10.052|
|attention|6–10|1340|5.628|14.550|
|attention|11–15|270|5.480|15.340|
|attention|16+|29|4.312|14.775|

## 6. 结论与限制

在本实验的固定数据子集、三种子和短训练预算下，加入 Bahdanau 注意力后 BLEU、chrF 和测试损失均改善，支持 RQ1；各源句长度组的结果也均高于 baseline，初步支持 RQ2。注意力热力图和 8 个真实测试案例可帮助分析译文生成时的对齐模式，支持 RQ3 的分析用途，但注意力权重不等同于因果解释。

BLEU 是语料级重叠指标，不是逐句正确率。由于正式实验使用固定子集、仅 3 epoch，且 attention 参数更多，不能据此推出完整语料、长训练或普遍场景下的因果结论。正式结果已从保存的逐句预测重新计算，复核文件为 results/recomputed_metrics.csv。

案例：results/examples.md；训练曲线、句长图和注意力热力图：figures/。
