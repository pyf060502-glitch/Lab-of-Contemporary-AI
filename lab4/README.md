# 实验四：Seq2Seq 模型的设计与实现

本实验使用 Multi30k 数据集完成德语到英语的翻译任务。在同一块 **NVIDIA L4** 上训练六组模型，每组 30 轮。A、B、C 组比较 LSTM 的 Teacher Forcing 策略，D、E、F 组比较 Transformer 的学习率预热与标签平滑设置。按验证集 BLEU-4 选出 **A 组和 F 组**，在同一测试集上比较翻译质量与推理速度。

## 目录结构

```text
lab4/
├── README.md
├── environment.yml                  # Conda 环境 ai-lab4
├── requirements.txt                 # Python 依赖
├── code/
│   ├── download_data.py             # 下载并校验 Multi30k
│   ├── dataset.py                   # 分词、构建词表、动态填充
│   ├── check_code.py                # 基础模型与掩码检查
│   ├── train.py                     # 训练、验证、计时与保存权重
│   ├── evaluate.py                  # 贪心解码、逐句预测与句长分桶
│   ├── metrics.py                   # BLEU、ROUGE-L、BERTScore
│   ├── plot_results.py              # 单组训练曲线
│   ├── compare_results.py           # 基础模型对比与翻译案例
│   ├── paired_analysis.py           # 逐句配对、错误迁移与 Bootstrap
│   ├── repeat_ablation.py           # 重复阻断消融
│   ├── plot_paired.py               # 基础模型配对分析图
│   ├── bonus.py                     # 改进模型的训练、选参与评估入口
│   ├── check_bonus.py               # 注意力、梯度与解码一致性检查
│   ├── decoding.py                  # 束搜索、重复阻断与源词对齐
│   ├── evaluate_bonus.py            # 验证集搜索与测试集评估
│   ├── diagnostics.py               # 源词遮挡、推理测速与缓存核验
│   ├── analyze_bonus.py             # 注意力、梯度与生成过程分析
│   ├── summarize_bonus.py           # 架构消融与多随机种子汇总
│   ├── resume_training.py           # 保存与恢复每轮训练状态
│   ├── continue_bonus.py            # 分组续训与结果归档
│   ├── utils.py                     # 配置解析、随机种子与权重加载
│   ├── configs/
│   │   ├── rnn.yaml                 # A：LSTM 基线
│   │   ├── transformer.yaml         # D：Transformer 基线
│   │   ├── tuning/
│   │   │   ├── rnn_no_tf.yaml                    # B：关闭 Teacher Forcing
│   │   │   ├── rnn_scheduled_tf.yaml             # C：线性降低 Teacher Forcing 概率
│   │   │   ├── transformer_no_warmup.yaml        # E：取消预热
│   │   │   └── transformer_label_smoothing.yaml  # F：标签平滑
│   │   ├── rnn_attention.yaml       # G1：Luong 注意力
│   │   └── bonus/                   # G0、G2、五组自定义 Transformer 与四组种子对照
│   └── models/
│       ├── __init__.py              # 创建模型、统计可训练参数
│       ├── rnn.py                   # 双层 LSTM 编码器与解码器
│       ├── attention.py             # 固定上下文、Luong 与 Bahdanau 注意力
│       ├── transformer.py           # 正弦位置编码与 nn.Transformer
│       └── custom_transformer.py    # 归一化、位置编码、前馈层与 KV 缓存
├── data/
│   ├── raw/                         # train.jsonl、val.jsonl、test.jsonl
│   └── processed/                   # vocab_de.json、vocab_en.json、dataset_stats.json
├── checkpoints/<实验名>/best.pt     # 验证集最佳权重
└── result/
    ├── <实验名>/                    # 单组配置、训练记录、曲线与评估结果
    ├── comparison/                  # A～F 调参汇总与 A、F 测试对比
    ├── paired_analysis/             # A、F 逐句对照、重复消融与遮挡结果
    ├── bonus_decoding/              # 解码搜索、逐句预测与配对统计
    ├── bonus_analysis/              # 推理基准、缓存核验与分析图
    └── bonus_comparison/            # 架构消融与多随机种子对照
```

每组结果目录包含 `config.yaml`、`metadata.json`、`history.csv` 和 `figures/`。A、F 两组另有 `metrics.json`、`predictions.jsonl` 和 `length_buckets.json`。数据、权重和运行结果由脚本生成，已在 `.gitignore` 中排除。

## 1. 准备环境

以下命令以 **lab4 为工作目录**，使用 PowerShell 执行。

```powershell
conda env create -f environment.yml
conda activate ai-lab4
```

已有环境可用 `conda env update -n ai-lab4 -f environment.yml` 更新。若已准备好 Python 3.13 环境，也可直接运行 `python -m pip install -r requirements.txt`。

本次六组实验使用 Python 3.13.18、PyTorch 2.14.1+cu130、CUDA 13.0 和 **NVIDIA L4**。`environment.yml` 指定 Python 版本，并通过 `requirements.txt` 安装本次训练和评估使用的主要依赖。

检查依赖和 GPU。最后一条命令在 CPU 上用合成样本检查前向传播、梯度、填充掩码、因果掩码和解码终止条件。

```powershell
python -m pip check
python -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.is_available())"
python code/check_code.py
```

## 2. 基础 RNN 和 Transformer Seq2Seq 模型的实现

### 2.1. 下载数据并构建词表

```powershell
python code/download_data.py
python code/dataset.py
```

保留 Multi30k 原始划分，训练集 29,000 对、验证集 1,014 对、测试集 1,000 对。下载脚本校验样本数和双语字段，已有完整文件时跳过下载。

德语和英语统一做 Unicode NFC 规范化、转小写和分词。分别统计训练集中出现至少两次的词，加入四个特殊符号后，德语词表有 **7,881** 项，英语词表有 **5,948** 项。每句首尾加入 `<sos>` 和 `<eos>`，按批次内最长序列动态填充。训练时忽略 `<pad>` 对损失的贡献。

### 2.2. RNN Seq2Seq 模型

[编码器和解码器](code/models/rnn.py)均采用双层单向 LSTM，词嵌入维度为 256，隐藏维度为 360，Dropout 为 0.3。编码器用 `pack_padded_sequence` 跳过填充位置，将各层最终的隐藏状态和细胞状态传给解码器。解码器仅通过这些初始状态接收源句信息，不使用注意力机制。

训练时，Teacher Forcing 概率决定下一步输入采用真实目标词还是模型上一步的预测词。A 组固定为 0.5，B 组固定为 0，C 组从 0.7 线性降至 0.3。三组初始学习率均为 0.001。

```powershell
python code/train.py --config code/configs/rnn.yaml --device cuda
python code/train.py --config code/configs/tuning/rnn_no_tf.yaml --device cuda
python code/train.py --config code/configs/tuning/rnn_scheduled_tf.yaml --device cuda
```

### 2.3. Transformer Seq2Seq 模型

[Transformer](code/models/transformer.py) 使用 `torch.nn.Transformer`，编码器与解码器各 3 层，模型维度为 256，注意力头数为 8，前馈层维度为 512，Dropout 为 0.1。词嵌入乘以 √256 后加上正弦位置编码。解码器通过因果掩码屏蔽未来词，源端和目标端均使用填充掩码。

D 组用 3 轮将学习率预热至 0.0005，随后按余弦曲线衰减。E 组仅取消预热，F 组保留预热并将标签平滑系数设为 0.1。

```powershell
python code/train.py --config code/configs/transformer.yaml --device cuda
python code/train.py --config code/configs/tuning/transformer_no_warmup.yaml --device cuda
python code/train.py --config code/configs/tuning/transformer_label_smoothing.yaml --device cuda
```

### 2.4. 对齐参数量并选择最佳权重

两种模型都将目标词嵌入与输出层权重绑定，共享参数只统计一次。LSTM 有 7,497,788 个可训练参数，Transformer 有 7,500,860 个，相差 3,072 个，约占较大模型的 **0.041%**。

六组均使用 AdamW、批大小 128、权重衰减 0.0001、梯度裁剪阈值 1.0 和随机种子 42。每轮记录训练损失、验证损失、困惑度、学习率、验证集 BLEU-4 和耗时。训练脚本按验证集 BLEU-4 最高保存 `best.pt`，并列时选未平滑验证损失较低的一轮。同名实验目录已有输出时，重新训练前先移走对应的权重和结果目录。

```powershell
$experiments = @(
    "result/rnn_base_seed42",
    "result/rnn_no_tf_seed42",
    "result/rnn_scheduled_tf_seed42",
    "result/transformer_base_seed42",
    "result/transformer_no_warmup_seed42",
    "result/transformer_label_smoothing_seed42"
)
foreach ($dir in $experiments) {
    python code/plot_results.py --result $dir
}
python code/compare_results.py --results $experiments
```

| 组别 | 训练设置 | 最佳轮次 | 验证集 BLEU-4 | 验证损失 | 平均训练耗时（秒/轮） |
|---|---|---:|---:|---:|---:|
| A | LSTM，固定 0.5 | 28 | **25.46** | 2.3513 | 18.23 |
| B | LSTM，关闭 Teacher Forcing | 29 | 19.21 | 3.3667 | 18.53 |
| C | LSTM，0.7 降至 0.3 | 23 | 24.99 | 2.3582 | 18.20 |
| D | Transformer，预热 3 轮 | 22 | 41.03 | 1.6069 | 8.71 |
| E | Transformer，无预热 | 18 | 40.93 | 1.5570 | 8.72 |
| F | Transformer，标签平滑 0.1 | 21 | **41.35** | 1.5235 | 9.19 |

表中验证损失与最佳轮次对应，单轮训练耗时不含验证时间。A 组比 B 组高 6.25 个 BLEU-4 分，F 组比 D 组高 0.32 分。按同一规则在各架构内选出 A、F 两组，使用第 28 轮和第 21 轮的权重进行测试。

### 2.5. 测试集评估与结果展示

两组均从 `<sos>` 开始贪心解码，遇到 `<eos>` 结束，最多生成 50 个词元。首次评估会下载 BERTScore 使用的 `microsoft/deberta-large-mnli`。以下命令使用本次入选的两组权重。

```powershell
python code/evaluate.py --checkpoint checkpoints/rnn_base_seed42/best.pt --device cuda
python code/evaluate.py --checkpoint checkpoints/transformer_label_smoothing_seed42/best.pt --device cuda
python code/compare_results.py --results result/rnn_base_seed42 result/transformer_label_smoothing_seed42 --test
python code/dataset.py --include-test
```

| 模型 | BLEU-1 | BLEU-2 | BLEU-4 | ROUGE-L | BERTScore F1 |
|---|---:|---:|---:|---:|---:|
| A · LSTM | 59.59 | 44.24 | 26.09 | 0.5862 | 0.7244 |
| F · Transformer | 70.84 | 58.38 | 40.43 | 0.7138 | 0.8491 |

BLEU 按语料级计算，不加平滑，结果乘以 100。ROUGE-L 使用英文词干化，取逐句 F1 均值。BERTScore 使用默认参数和 `lang="en"`，取全部 1,000 句的平均 F1。

Transformer 平均每轮训练用时约为 LSTM 的一半。贪心解码时，LSTM 每秒处理约 2,519 句，Transformer 约 584 句。当前实现中，LSTM 每步沿用上一步的状态，Transformer 每步重新计算整个目标前缀。

按德语源句长度分桶，最短一组（≤10 个词元，384 句）到最长一组（≥19 个词元，78 句），LSTM 的 BLEU-4 从 29.54 降至 18.16，Transformer 从 42.48 降至 32.72。测试样本 896 中，LSTM 连续生成三次 `selling`，Transformer 的译文与小写化后的参考译文一致。

汇总结果保存在 `result/comparison/`。其中 `tuning_ablation.csv` 记录六组验证结果，`summary_metrics.csv` 记录两组测试指标，`length_buckets.csv` 和 `cases.md` 分别给出句长分桶结果和翻译案例。收敛曲线、指标对比图和分桶图均在 `figures/` 下提供 PNG 与 PDF 两种格式。

## 3. 改进 Seq2Seq 模型

### 3.1. 分析重复生成与未知词

完成第 2 节后，继续在 `lab4/` 下使用同一环境。原始数据每行是一对译文，`de` 为德语源句，`en` 为英语参考译文。以下命令读取 A、F 的最佳权重和测试预测，按样本编号配对，按源句长度和是否含词表外词（OOV）分桶，并对 F 组做源词遮挡实验。

```powershell
python code/paired_analysis.py
python code/repeat_ablation.py
python code/diagnostics.py
python code/plot_paired.py
```

第 2.5 节的样本 896 中，`selling selling selling` 只构成一个三元组。A 组有 71 句连续生成同一单词至少三次，其中 37 句没有重复三元组。因此分别评估三元组阻断、连续同词限制及两者的组合。结果见 `result/paired_analysis/diagnostics.png`。

### 3.2. 引入注意力机制与改进 Transformer

[注意力 LSTM](code/models/attention.py) 采用双层单向 LSTM，隐藏维度为 349，三组共用相同的上下文融合方式。G0 固定读取源句末尾的编码器状态，G1 和 G2 分别用 Luong 乘性注意力和 Bahdanau 加性注意力，在每个解码步计算上下文。

[自定义 Transformer](code/models/custom_transformer.py) 沿用 F 组的层数、模型维度、头数和标签平滑设置。从 Classic 开始，依次改用 Pre-LN、RMSNorm 和旋转位置编码（RoPE）。Modern 在 RoPE 基础上引入 SwiGLU，将前馈层维度从 512 调至 344，并调整偏置，使各组参数量接近。

### 3.3. 训练、验证与测试

在本地 NVIDIA L4 上依次执行以下命令。训练前自动检查梯度、注意力掩码、束宽为 1 时与贪心解码的一致性，以及 KV 缓存开关前后的输出。八组架构检查通过后分别打印 `OK`。

```powershell
python code/bonus.py train
python code/bonus.py select
python code/bonus.py test
```

- **训练**：八组架构使用种子 42，另用种子 123、2026 各重复 D、F 两组，共新增 12 组。每组训练 30 轮，批大小 128，权重选择规则同第 2.4 节。已完成且通过校验的组会跳过。若某组训练中断，先移走该组的权重和结果目录，再执行 `train`。
- **选参**：按验证集 BLEU-4 分别选出注意力 LSTM 和自定义 Transformer，另保留 A、Classic 和 Modern 作为对照。先搜索束宽 1、3、5、8、12 和长度惩罚系数 0、0.6、1，再比较重复阻断与注意力引导的未知词复制。所选参数和权重哈希写入 `result/bonus_decoding/selection.json`。
- **测试**：校验权重与验证集记录后，评估贪心解码、选定策略和复制消融。贪心预测保存在 `result/<实验名>/predictions.jsonl`，选定策略的预测保存在 `result/bonus_decoding/<实验名>/selected/predictions.jsonl`。每份文件共 1,000 行，每行包含编号 `idx`、源句 `src`、参考译文 `ref`、模型译文 `hyp` 和逐句指标。

### 3.4. 结果展示与对照分析

```powershell
python code/bonus.py analyze
python code/summarize_bonus.py
```

本次验证集搜索共评估 106 种模型与解码配置，19 组测试结果汇总在 `result/bonus_decoding/summary.csv`。下表中“—”表示该组仅评估贪心解码。

| 组别 | 模型 | 验证 BLEU-4 | 测试 BLEU-4（贪心） | 测试 BLEU-4（选定策略） |
|---|---|---:|---:|---:|
| G0 | 固定上下文 | 26.10 | 26.01 | — |
| G1 | Luong | 36.23 | 35.89 | — |
| G2 | Bahdanau | 36.45 | 36.12 | 37.13 |
| H1 | Classic | 40.85 | 40.61 | 41.90 |
| H2 | Pre-LN | 40.99 | 40.29 | — |
| H2a | RMSNorm | 41.30 | 40.57 | — |
| H2b | RoPE | 41.45 | 40.88 | 41.75 |
| H3 | Modern | 41.44 | 40.87 | 42.12 |

贪心解码下，Bahdanau 比固定上下文高 10.12 分。按验证集选出的 Transformer 为 RoPE，束宽为 5。Modern 在已测试的解码配置中得分最高，束宽为 12。三组随机种子下，F 相对 D 的验证 BLEU-4 平均提高 0.48 分，配对差值的样本标准差为 0.23 分。

推理测速统一采用批大小 32、最大生成长度 50，预热 3 次后取 5 次计时的中位数。五组自定义 Transformer 的 `cache_check.csv` 均记录 1,000 句、0 处差异。RoPE 开启 KV 缓存后，贪心解码吞吐量从每秒 151.46 句提高到 176.33 句。

`result/bonus_analysis/figures/` 保存注意力对齐、梯度、解码速度和生成过程图。`result/bonus_comparison/` 下的 `architecture.csv` 和 `seed_summary.csv` 分别汇总架构对照和多种子结果。各对照目录中的 `bootstrap.csv` 给出 2,000 次逐句配对重采样的 95% 置信区间。
