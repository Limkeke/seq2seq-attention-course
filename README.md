# 注意力机制对 Seq2Seq 机器翻译性能的影响研究与实践

本项目是《人工智能应用与实践》课程实验，比较两种法语到英语的神经机器翻译模型：

- GRU Seq2Seq Encoder–Decoder baseline：不使用注意力；
- GRU Seq2Seq + Bahdanau additive attention：使用加性注意力。

## 研究问题

1. 加入Bahdanau注意力后，测试集翻译质量是否提高？
2. 两种模型在不同源句长度下的表现有何差异？
3. 注意力热力图能否辅助分析译文和对齐模式？注意力权重不直接等同于因果解释。

## 项目结构

- src/：数据处理、模型、训练和正式实验代码
- configs/：实验配置
- data/：词表、统计信息和固定划分说明
- figures/：训练曲线、句长分析图和注意力热力图
- logs/：训练日志
- predictions/：逐句测试预测
- results/：单次结果、均值标准差、句长分析和案例
- checkpoints/：模型checkpoint（本地保存，不上传GitHub）
- README.md：项目说明
- EXPERIMENT_REPORT.md：中文实验总结
- environment.txt：运行环境记录
- requirements.txt：Python依赖

## 数据

数据采用PyTorch官方Seq2Seq教程对应的eng-fra平行语料：

https://download.pytorch.org/tutorial/data.zip

原始语料约135,842行。经过Unicode规范化、统一小写、标点处理、重复句对清理和长度过滤后，保留134,630个句对。

完整固定划分：

- 训练集：107,704
- 验证集：13,463
- 测试集：13,463

正式课程实验为控制计算成本，使用固定划分中的可复现子集：

- 训练集：20,000
- 验证集：2,000
- 测试集：2,000

正式实验使用随机种子：42、1234、2026。

## 环境

- Python 3.12.3
- PyTorch 2.5.1+cu124
- NVIDIA GeForce RTX 4080 SUPER
- GPU显存约31.48 GB
- SacreBLEU 2.6.0
- matplotlib

安装依赖：

~~~bash
pip install -r requirements.txt
~~~

## 主要超参数

两个模型使用相同的主要训练配置：

- embedding dimension：64
- GRU hidden dimension：128
- GRU layers：1
- dropout：0.1
- optimizer：Adam
- learning rate：0.001
- batch size：64
- teacher forcing ratio：0.5
- gradient clipping：1.0
- maximum epochs：3
- early stopping patience：2

测试阶段使用自回归生成，不输入真实目标词；PAD不参与损失，注意力模型使用源序列padding mask。

## 运行方式

准备数据：

~~~bash
python src/experiment.py --prepare
~~~

运行smoke test：

~~~bash
python src/experiment.py --smoke
python src/experiment.py --smoke --attn
~~~

运行正式实验：

~~~bash
nohup python src/formal.py > logs/formal_stdout.log 2>&1 &
~~~

## 主要结果

三种随机种子的平均结果如下：

| Model | BLEU | chrF | Test loss |
|---|---:|---:|---:|
| Baseline | 0.985 ± 0.572 | 8.090 ± 0.796 | 5.021 ± 0.012 |
| Attention | 5.391 ± 0.464 | 13.957 ± 0.902 | 4.403 ± 0.045 |

SacreBLEU signature：

~~~text
nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0
~~~

完整结果见：

- results/all_runs.csv
- results/summary.csv
- results/length_analysis.csv
- results/recomputed_metrics.csv
- results/examples.md

## 可复现性说明

实验保存了固定数据划分、训练配置、词表、训练日志、checkpoint、逐句预测和重新计算指标。正式结果使用保存的预测文件重新计算BLEU和chrF，以减少手工录入错误。

由于attention模型在完整语料上的训练成本较高，正式实验采用固定的20,000/2,000/2,000子集，并在实验报告中记录了这一计算预算调整。结果只支持当前实验条件下的比较结论，不能直接外推到完整语料、长训练或其他机器翻译任务。

## 文件上传说明

为了避免GitHub单文件大小限制和不必要的数据公开，以下内容默认不提交：

- 原始数据和数据压缩包；
- 模型权重（*.pt、*.pth）；
- 大型实验压缩包；
- 日志、预测文件、图表和结果目录。

这些文件保存在服务器项目目录中，需要时可单独归档或使用Git LFS管理。
