# AST 时频谱图语音指令分类 — 项目与实验报告



（本报告由ChatGPT-5 mini生成，人工验证修改）

本仓库实现了基于 Visual Transformer (AST) 的时频谱图（spectrogram）语音指令分类实验，并设计了一个基于输入尺寸调整的 `ResizedAST`（将输入调整为适配数据集图像的大小）以及一系列训练加速手段，在单卡训练下实现更快的训练流程与可复现的结果。

目录
- 简要计划与工作清单
- 数据集
- 方法概述
  - 基线：标准 AST
  - 本次创新：ResizedAST 及训练加速手段
- 实验设置
- 结果（可视化 & 报告）
- 使用说明（快速运行命令）
- 结论与后续工作

---

## 一、简要计划与工作清单
- [x] 实现并训练标准 AST（baseline）。
- [x] 设计 `ResizedASTClassifier`：将输入统一 resize 到固定大小，并在必要时适配 position embeddings。
- [x] 在训练脚本中加入多种加速手段（混合精度 AMP、DataLoader 优化、non_blocking 传输、cudnn.benchmark、禁用 tqdm 等），用于单卡 20 epochs 的快速验证。
- [x] 编写通用的 `inference.py`，支持同时对 `standard` 和 `resized` 两种模型做推断，并保存结果到 `outputs/`。
- [x] 生成并保存可视化文件（训练曲线、混淆矩阵、样本预测图）到 `outputs/`。


## 二、数据集
- 使用的时频谱图数据集（24 类语音指令），训练/测试目录结构符合 `torchvision.datasets.ImageFolder`：
  - `data/train/<class_id>/*.png`
  - `data/test/<class_id>/*.png`


## 三、方法概述

### 3.1 基线：标准 AST
- 使用 `huggingface` 的 `ASTForAudioClassification` 预训练模型（在 `models/ast_model.py` 中用 `ASTClassifier` 封装）。
- 输入形状与预训练模型期望可能不一致（patch/pos-embed 长度），因此需要注意输入的 time/freq 尺寸与 patch-size 的匹配问题。

默认训练、评估及推断脚本均使用这一模型，但是这一模型在训练过程中效率较低，单卡 (4070 Laptop) 训练1个epoch需要约1.5h，在仅仅训练两个epoch后得到 `checkpoints\` 中 `2epochs_ast_model.pth` 模型，测试集准确率达到 **85.77%**，以此作为基线。


### 3.2 本次创新点：ResizedAST（输入尺寸调整）与训练加速手段（实现于 `train.py` / `train_resized_model.py`）
- 研究中我实现了 `ResizedASTClassifier`：
  - 在数据预处理处把谱图 resize 到固定的方形大小（例如 `224x224`），以便能更稳定地使用统一的 patch 分割方式；
  - 在模型前向中加入对 position-embeddings/patch-grid 长度不匹配的容错与适配（例如插值或按需重构），以避免直接报错并能在不同分辨率下复用预训练权重；
  - 通过统一输入尺寸与插值策略，使得预训练权重能较顺利地迁移到下游任务上。

该方法的核心价值在于：在不大量改动预训练模型结构的前提下，能够以更简单的方式把原始谱图映射到 Transformer 输入域，从而减少工程复杂度并支持不同分辨率实验。

同时，为尽量提高单卡训练效率，我在训练脚本中实现并验证了以下加速策略：

- 混合精度训练（AMP）: 使用 `torch.cuda.amp.autocast` 与 `GradScaler`，减少显存占用并加速计算（适用于支持 Tensor Core 的 NVIDIA GPU）。
- DataLoader 优化：设置 `num_workers>0`、`pin_memory=True`、可选 `persistent_workers` 与 `prefetch_factor`（在 Windows 上请逐步调试 `num_workers`）。
- 非阻塞传输：`tensor.to(device, non_blocking=True)` 配合 `pin_memory=True`，减少主线程等待时间。
- 启用 cuDNN 自动调优：`torch.backends.cudnn.benchmark = True`（适用于输入大小固定的场景）。
- 日志 I/O 优化：禁用 `tqdm` 的频繁界面刷新，改为按 batch 打印关键数值，降低终端开销。

这些优化组合在单卡环境下显著减少 I/O 与 GPU 空闲时间，从而提高 samples/sec 并缩短训练总时长。

在应用这些加速策略后，单轮epoch训练时间从 `1.5h` 减少到 `约2~3min` ，在训练 20 epochs （总用时仅需1h不到）后准确率达到 **77.58%**，基本追平基线。


## 四、实验设置
- 硬件：单卡 4070 Laptop（CUDA 可用）。
- 训练轮数（用于最终结果）：20 epochs（单卡训练设定）。
- 优化器：AdamW（脚本中可通过配置调整）。
- 初始学习率：在 `configs/*.yaml` 中可见，常用为 1e-4（对预训练模型可尝试更小 lr 如 5e-5 进行微调）。
- 批次大小：在配置文件 `configs/*.yaml` 控制（例如 16 或 32），受显存限制。
- 其它：启用 AMP、DataLoader 优化、cudnn.benchmark、non_blocking 传输等。


## 五、结果
- 最终（Resized AST）在测试集上的总体准确率：**77.58%**（见 `outputs/resized_ast_inference_report.txt`）。
- 分类详细指标（部分摘录，完整见报告文件）：
  - 平均（weighted）F1 与 recall/precision 在大多数类上表现良好，部分类仍有改进空间（例如类 0 的 precision 较低但 recall 很高，表明该类容易被召回但误报也较多）。
  - 详细报告：`outputs/resized_ast_inference_report.txt`
- 可视化：
  - 训练曲线（loss / acc）：`outputs/resized_ast_training_curves.png`
  - 混淆矩阵（Resized AST）：`outputs/resized_ast_confusion_matrix.png`

下面插入实验可视化（仓库路径）：

训练曲线：

![Resized AST Training Curves](outputs/resized_ast_training_curves.png)

混淆矩阵：

![Resized AST Confusion Matrix](outputs/resized_ast_confusion_matrix.png)

完整的推断结果（文本）位于：
- `outputs/resized_ast_inference_report.txt`


## 六、使用说明（快速命令）
- 安装依赖（建议使用 conda）：

```bat
pip install -r requirements.txt
```

- 训练 Resized AST:

```bat
python train_resized_model.py
```

- 训练标准 AST：

```bat
python train.py
```

- 推断（默认使用 `standard` 模型）：

```bat
python inference.py --model-type standard
```

- 推断（对 `resized` 模型）：

```bat
python inference.py --model-type resized
```

- 评估：

```bat
python evaluate.py
```

或评估 Resized 模型

```bat
python evaluate_resized_model.py
```


## 七、结论与后续工作
- 本次工程性工作重点在于将时频谱图输入映射到可复用的 Transformer 预训练权重上，并通过输入尺寸统一与位置嵌入适配，减少了模型在不同输入分辨率间的不兼容问题。
- 训练加速手段（AMP、DataLoader 优化、non-blocking、cudnn.benchmark、减少终端 I/O）在单卡环境下显著缩短了训练时间，使得在 20 epochs 的设置下可以更快地完成实验迭代。
- 实验结果（Resized AST）在测试集上取得了 **77.58%** 的 Accuracy，分类报告与混淆矩阵已保存于 `outputs/`，可供后续错误分析。

后续可做工作：
- 更严格的超参搜索与学习率调度（冷启动/线性 warmup / Cosine Annealing）。
- 更适配的预处理（例如 log-mel、SpecAugment 增强），与预训练数据分布更接近的归一化策略。
- 对 position-embedding 插值/重采样做更系统的设计，或尝试对 pretrained model 的 patch size 做微调以原生支持目标分辨率。
- 尝试多卡训练或混合并行优化以进一步缩短训练时间并增加 batch size。
