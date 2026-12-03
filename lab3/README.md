# 实验三：图像分类

本目录在 GPU 上完成 CIFAR-10 的五组对比实验，各训练 30 轮。A 为基础 CNN＋固定学习率，B 为基础 CNN＋余弦退火，C 为残差 CNN＋余弦退火。三组按 A、B、C 的顺序执行，A/B/C 详细分析模型依据验证集选择为 **B 组**；D/E 比较预训练与随机初始化 ResNet-18。

## 目录结构

```text
lab3/
├── README.md
├── environment.yml                 # ai-lab3，CUDA 版 PyTorch
├── 当代人工智能作业三.pdf
├── report.ipynb                     # 五页实验报告，图片已嵌入
├── report.pdf                       # A4 打印预览
├── configs/
│   ├── baseline.yaml                # A：基础 CNN＋固定学习率
│   ├── baseline_cosine.yaml         # B：基础 CNN＋余弦退火
│   ├── resnet18_pretrained.yaml      # D：ImageNet 预训练 ResNet-18
│   ├── resnet18_random.yaml          # E：随机初始化 ResNet-18
│   └── residual_cosine.yaml         # C：残差 CNN＋余弦退火
├── code/
│   ├── download_data.py
│   ├── dataset.py                   # 共用划分、增强和归一化
│   ├── train.py                     # 按配置选择模型、学习率策略
│   ├── evaluate.py                  # 最佳权重的 GPU 测试
│   ├── plot_results.py              # 单组图表
│   ├── compare_transfer.py          # D/E 对照汇总与图表
│   ├── compare_results.py           # 三组汇总与对比图
│   ├── grad_cam.py                  # A 与验证选定模型的真实类别关注区域
│   └── models/
│       ├── __init__.py              # 模型工厂 create_model
│       ├── cnn.py                   # BaselineCNN
│       └── improved_cnn.py          # ResidualCNN
├── data/
│   ├── cifar-10-python.tar.gz
│   ├── cifar-10-batches-py/
│   ├── pretrained/checkpoints/resnet18-f37072fd.pth
│   └── splits/seed42.npz
├── checkpoints/
│   ├── baseline_seed42/best.pt
│   ├── baseline_cosine_seed42/best.pt
│   ├── resnet18_pretrained_seed42/best.pt
│   ├── resnet18_random_seed42/best.pt
│   └── residual_cosine_seed42/best.pt
└── result/
    ├── baseline_seed42/
    ├── baseline_cosine_seed42/
    ├── residual_cosine_seed42/
    ├── resnet18_pretrained_seed42/
    ├── resnet18_random_seed42/
    └── comparison/                  # 三组对比、Grad-CAM
```

每组结果目录包含 config.yaml、metadata.json、history.csv、metrics.json、per_class.csv、predictions.csv 及 figures/。data/、checkpoints/ 已在 .gitignore 中排除，迁移时需准备对应数据和权重。

## 1. 准备环境

以下命令以 **lab3 为工作目录**，使用 PowerShell 执行。

```powershell
conda env create -f environment.yml
conda activate ai-lab3
```

已有环境更新时执行 `conda env update -n ai-lab3 -f environment.yml`。环境指定 Python 3.13、torch==2.15.0+cu132、torchvision==0.29.2+cu132，PyTorch 通过官方 CUDA 13.2 源安装。另包含 NumPy、pandas、scikit-learn、Pillow、Matplotlib、seaborn、PyYAML 和 Notebook 工具。

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
python -m pip check
```

本轮实际环境为 Python 3.13.16、PyTorch 2.15.0+cu132、torchvision 0.29.2+cu132，GPU 为 **NVIDIA GeForce RTX 4060 Laptop GPU**。三组均使用 FP32、关闭 TF32、固定随机种子，配置中的 device 为 cuda，CUDA 不可用时会报错。

## 2. 训练一个基本的 CNN 模型

### 2.1. 划分数据并做预处理

```powershell
python code/download_data.py
python code/dataset.py
```

下载脚本支持服务器允许时的断点续传，校验 MD5 后解压到 data/cifar-10-batches-py/。后续数据加载设置 download=False。

使用 `train_test_split(test_size=5000, stratify=labels, random_state=42)`，从官方训练集划分训练、验证索引，保存至 data/splits/seed42.npz，字段为 train_indices 和 val_indices。三组共用该文件，metadata.json 中记录其 SHA-256。

- 训练集共 45,000 张，每类 4,500 张，用于更新参数，预处理为随机裁剪、水平翻转、转张量、归一化。

- 验证集共 5,000 张，每类 500 张，用于选模，预处理为转张量、归一化。

- 测试集共 10,000 张，每类 1,000 张，用于最终评估，预处理为转张量、归一化。

训练使用 RandomCrop(32, padding=4) 和 RandomHorizontalFlip(p=0.5)。三个通道的归一化均值、标准差均为 0.5，像素范围为 [−1,1]。训练、验证分别创建 CIFAR10(train=True) 实例，再用 Subset 绑定各自索引和 transform。增强在读取时动态执行。

### 2.2. 设计适合 32×32 图片的 CNN

BaselineCNN 位于 code/models/cnn.py。

- 输入采用RGB，输出形状为 `3×32×32`。

- 块1采用两次 Conv→BN→ReLU，再池化，输出形状为 `32×16×16`。

- 块2采用两次 Conv→BN→ReLU，再池化，输出形状为 `64×8×8`。

- 块3采用两次 Conv→BN→ReLU，再池化，输出形状为 `128×4×4`。

- 分类头采用全局平均池化→展平→Dropout(0.3)→Linear，输出形状为 `10`。

卷积核 3×3、步长 1、填充 1，最大池化核 2×2、步长 2。直接输出 logits，使用 CrossEntropyLoss，预测取 argmax。

### 2.3. 训练模型并保存最佳权重

A 组参数为种子 42、批大小 128、30 轮、AdamW、学习率 0.001、权重衰减 0.0001、num_workers=0、device=cuda、scheduler=none。

```powershell
python code/train.py --config configs/baseline.yaml
```

每轮先 model.train() 训练，再 model.eval()、torch.no_grad() 验证。history.csv 保存 epoch、train_loss、val_loss、train_acc、val_acc、learning_rate、epoch_seconds。loss 按样本数加权，accuracy 为正确数/总数。验证准确率严格提高时更新 best.pt，包含权重、优化器、调度器、最佳轮次、最佳验证准确率和配置。同分保留先达到该值的轮次。

A 组最佳轮次为 **30**，验证准确率为 **87.42%**。训练记录保存在 [history.csv](result/baseline_seed42/history.csv)。首次训练使用新的 result_dir、checkpoint_dir；已有实验通过 `--resume` 载入 last.pt 继续训练。

### 2.4. 输出测试结果和报告图表

```powershell
python code/evaluate.py --config configs/baseline.yaml
python code/plot_results.py --config configs/baseline.yaml
```

评估加载最佳权重，在 GPU 上以 eval/no_grad 运行，测试 shuffle=False，索引按 0–9,999 保存。绘图读取结果和本地原始图片，可独立重跑。

- [metrics.json](result/baseline_seed42/metrics.json) 保存最佳轮次、验证准确率、测试正确数/总数/准确率。

- [per_class.csv](result/baseline_seed42/per_class.csv) 保存每类真实样本数、正确数、准确率。

- [predictions.csv](result/baseline_seed42/predictions.csv) 保存原始样本索引、真实及预测类别。

- [learning_curves.png](result/baseline_seed42/figures/learning_curves.png) 保存训练、验证曲线与最佳轮次。

- [confusion_matrix.png](result/baseline_seed42/figures/confusion_matrix.png) 保存行为真实、列为预测的计数矩阵。

- [misclassified.png](result/baseline_seed42/figures/misclassified.png) 保存常见混淆方向的错例。

A 组正确 **8639 / 10,000** 张，测试总准确率 **86.39%**。混淆矩阵总和为 10,000，对角线之和等于正确数；每行之和为 1,000，对角元素/行和与 per_class.csv 一致。各组绘图和对比脚本都会执行这些一致性检查。

- airplane 正确数为 900 / 1000，准确率为 90.00%。

- automobile 正确数为 946 / 1000，准确率为 94.60%。

- bird 正确数为 835 / 1000，准确率为 83.50%。

- cat 正确数为 739 / 1000，准确率为 73.90%。

- deer 正确数为 846 / 1000，准确率为 84.60%。

- dog 正确数为 802 / 1000，准确率为 80.20%。

- frog 正确数为 857 / 1000，准确率为 85.70%。

- horse 正确数为 884 / 1000，准确率为 88.40%。

- ship 正确数为 941 / 1000，准确率为 94.10%。

- truck 正确数为 889 / 1000，准确率为 88.90%。

## 3. 改进 CNN 模型

### 3.1. 学习率调度与残差结构

B 使用 BaselineCNN 和余弦退火，C 使用 ResidualCNN 和相同余弦退火。CosineAnnealingLR 的 T_max=30、eta_min=0.000001，每轮训练和验证结束后调用 step()。history.csv 记录该轮使用的学习率。

ResidualCNN 位于 code/models/improved_cnn.py，每块主支路是 Conv→BN→ReLU→Conv→BN，捷径支路为 1×1 Conv→BN。两支路相加后 ReLU、最大池化。三块通道数、输出尺寸和分类头与基础模型一致。BN 前卷积关闭偏置，投影支路带来额外参数。A/B 控制模型结构，B/C 控制学习率策略，其余数据、增强、种子、批大小、轮数、精度与硬件一致。

### 3.2. 训练、验证与测试

实际训练顺序为 A、B、C，各组从头初始化。使用相同入口，仅切换配置。

```powershell
python code/train.py --config configs/baseline.yaml
python code/train.py --config configs/baseline_cosine.yaml
python code/train.py --config configs/residual_cosine.yaml
```

三组训练完成后分别测试和绘图：

```powershell
foreach ($config in @('baseline', 'baseline_cosine', 'residual_cosine')) {
    python code/evaluate.py --config "configs/$config.yaml"
    python code/plot_results.py --config "configs/$config.yaml"
}
python code/compare_results.py
python code/grad_cam.py
python code/grad_cam.py --report-cases
```

### 3.3. 结果展示与对照分析

- A 组采用基础 CNN和固定学习率，最佳轮次为第 30 轮，验证准确率为 87.42%，测试准确率为 86.39%，训练耗时 7.24 分钟。

- B 组采用基础 CNN和余弦学习率，最佳轮次为第 28 轮，验证准确率为 88.30%，测试准确率为 87.08%，训练耗时 6.94 分钟。

- C 组采用残差 CNN和余弦学习率，最佳轮次为第 28 轮，验证准确率为 87.60%，测试准确率为 87.48%，训练耗时 7.28 分钟。

B 相对 A 的验证准确率变化为 **+0.88 个百分点**，测试变化为 **+0.69 个百分点**。C 相对 B 的验证变化为 **-0.70 个百分点**，测试变化为 **+0.40 个百分点**。按验证准确率选择 **B 组**用于与 A 的详细可视化对比，selection.json 记录规则及选择结果。

C 相对 B 的验证准确率降低 0.70 个百分点，测试准确率提高 0.40 个百分点。残差块在猫、鸟、狗上分别多判对 35、17、17 张，收益集中在动物类别。

A/B/C 对照中验证准确率最高为 B，测试准确率最高为 C。B 用于与 A 的详细可视化比较，各组测试均加载本组验证准确率最高的权重。

训练时间包含训练、验证及最佳权重写入，排除数据初次加载、最终测试；峰值显存为 PyTorch max_memory_allocated，参数量及环境记录见各组 metadata.json。各组结果对应固定种子 42。残差结构的差异也包含投影参数和 BN 前偏置设置。

- [summary.csv](result/comparison/summary.csv) 保存三组准确率、最佳轮次、参数量、时间、显存和猫狗混淆数。

- [learning_curves.png](result/comparison/learning_curves.png) 保存验证曲线和学习率对照。

- [accuracy_comparison.png](result/comparison/accuracy_comparison.png) 保存验证/测试准确率及训练耗时。

- [per_class_comparison.png](result/comparison/per_class_comparison.png) 保存三组每类准确率。

- [confusion_comparison.png](result/comparison/confusion_comparison.png) 保存A 与验证选定模型的混淆矩阵。

- [grad_cam_comparison.png](result/comparison/grad_cam_comparison.png) 保存同一批猫狗错例的关注区域。

- [grad_cam_samples.json](result/comparison/grad_cam_samples.json) 保存样本选择规则、索引和实际预测。

- [error_case_comparison.png](result/comparison/error_case_comparison.png) 对应报告图 8，展示纠正旧错例、持续误分与新增误分。

- [error_case_samples.json](result/comparison/error_case_samples.json) 保存图 8 的固定样本索引、错误类型、真实标签和 A/B/C 预测。

- `result/comparison/error_case_arrays.npz` 保存图 8 的原图、真实类别 Grad-CAM、预测标签和类别信息，供独立绘图使用。

报告图 8 由 `python code/grad_cam.py --report-cases` 生成。四列按顺序展示纠正旧错例 #245、持续误分 #78、新增误分 #224 和 #312；三行依次为原图、A 组和 B 组的真实类别 Grad-CAM。脚本读取本地测试集、A/B 的最佳权重和 A/B/C 的测试预测，逐项检查样本顺序、真实标签、错误类型及模型预测，再保存图像、样本说明和数组。

调整图 8 排版时，可执行 `python code/grad_cam.py --report-cases --render`，从已保存的数组重新绘图。普通 `python code/grad_cam.py` 生成猫狗成功纠错对照图 `grad_cam_comparison.png`。

A 组猫→狗 100 张、狗→猫 104 张；B 组猫→狗 128 张、狗→猫 105 张；C 组猫→狗 110 张、狗→猫 95 张。Grad-CAM 从 A 的猫狗错误中各选两张，优先展示被验证选定模型纠正的样本，对真实类别 logit 求梯度。热力图来自最后 4×4 特征，分别归一化后插值到 32×32，颜色展示各图内部的相对响应，样本索引与预测结果保存在对应结果文件中。

### 3.4. ResNet-18 全网络微调与随机初始化对照

**D/E 组：预训练权重对照。**两组均采用 ResNet-18，分类头改为 Linear(512,10)，全部参数参与更新。D 加载 ImageNet-1K V1 权重，E 随机初始化。两组共用原划分、种子42、批大小32、30轮 AdamW、学习率0.0001、权重衰减0.0001及余弦退火。训练先随机裁剪和翻转32×32原图，再按官方权重将短边缩放至256、中心裁剪224×224，均值为(0.485,0.456,0.406)，标准差为(0.229,0.224,0.225)；验证、测试采用同样的确定性缩放裁剪与归一化。D/E仅改变初始化，分别按验证准确率选最佳轮次。

官方权重通过 Torchvision 下载到 `data/pretrained/checkpoints/`，文件名含 SHA-256 前缀，加载时校验。模型工厂先创建 ResNet-18，再替换分类头，D/E 使用同种子初始化的新分类层。输入预处理由 `ResNet18_Weights.DEFAULT.transforms()` 提供。

```powershell
foreach ($config in @('resnet18_pretrained', 'resnet18_random')) {
    python code/train.py --config "configs/$config.yaml"
    python code/evaluate.py --config "configs/$config.yaml"
    python code/plot_results.py --config "configs/$config.yaml"
}
python code/compare_transfer.py
```

- D 组采用ImageNet初始化，最佳轮次为第 22 轮，验证准确率为 96.52%，测试准确率为 96.19%，训练耗时 137.14 分钟。

- E 组采用随机初始化，最佳轮次为第 27 轮，验证准确率为 91.88%，测试准确率为 91.17%，训练耗时 100.06 分钟。

**预训练贡献。**D/E验证准确率相差+4.64个百分点，测试相差+5.02个百分点，对应净增加502张正确预测。D测试正确9619/10,000张，E为9117/10,000张。第1轮验证准确率分别为92.16%、60.78%，体现预训练的特征起点优势。两组结构和输入处理一致，这一差值衡量本次30轮预算下预训练初始化的收益；D与B的比较还包含结构、输入分辨率和优化参数的变化。D纠正E的634张错例，新增132张错误，两组共同误分249张。这些计数将总准确率差值落实到同一批测试样本的预测变化。

两组目录分别为 `result/resnet18_pretrained_seed42/` 和 `result/resnet18_random_seed42/`，均包含完整训练日志、元数据、测试预测、每类指标和三张报告图。对照汇总见 [transfer_summary.csv](result/comparison/transfer_summary.csv)。

训练每轮保存 `last.pt`，包含当前轮次、模型、优化器、调度器及 Python、NumPy、PyTorch、CUDA、数据加载器的随机数状态。中途继续可运行 `python code/train.py --config configs/resnet18_pretrained.yaml --resume`；指定 `--pause-after 15` 可在第15轮结束后保存并暂停。`best.pt` 继续由验证准确率选择，最终测试加载它。
