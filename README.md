# 注意力机制对Seq2Seq机器翻译性能的影响研'EOF'

echo '=== hostname / pwd / nvidia-smi ==='`/root/autodl-tmp/seq2seq_attention_course`

## 数据与划分
- 数据：PyTorch官方Seq2Seq教程使用的 eng-fra 平行语料，下载地址 `https://download.pytorch.org/tutorial/data.zip`。
- 获取日期：2026-12-06；原始文件保存在 `data/eng-fra.txt`，原始压缩包保存在 `data/data.zip`。
- 预处理：Unicode NFKC、统一小写、空格化常见标点；去重；法语和英语句长上限20 token。
- 划分：固定随机种子42，80%/10%/10%，词表只由训练集建立。

## 实验状态
- 环境检查：完成。
- smoke test：完成；两模型均完成训练、保存/加载、自回归推理、BLEU/chrF和注意力图流程。
- 正式实验：待运行。

## 运行记录
 `environment.txt`、`configs/`、`logs/` 和 `results/`。

## 正式规模调整记录
'EOF''EOF' smoke/性能观察表明，attention 在 107,704 条训练集上单 epoch 超过 8 分钟。为完成三种子、两模型的可复查对照实验，正式运行固定使用划分文件前 20,000/2,000/2,000 条作为 train/valid/test，运行 3 epoch，仍使用相同数据、词表、模型结构、优化器和随机种子；该调整仅为课程实验的计算预算控制，已显式记录。
