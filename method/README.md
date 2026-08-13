# MSAF-FSC：AI 生成图像检测方法源码

本目录提供论文方法 **MSAF-FSC（Multi-Scale Adaptive Fusion with Few-Shot Calibration）** 的核心实现。代码面向真实图像与 AI 生成图像二分类，包含多分支检测器、质量感知自适应融合、少样本校准、训练与评估入口，以及论文实验配置。

## 1. 方法概述

MSAF-FSC 从三类互补证据判断图像真伪：

- **语义分支**：使用视觉骨干提取高层语义特征；论文主模型采用 RINE 风格的冻结 MAE 中间层残差表示。
- **多尺度局部分支**：从不同尺度图像块中选取信息丰富和信息贫乏区域，学习局部生成痕迹。
- **多尺度频谱分支**：提取多个输入尺度下的频域特征，捕获空间域中不明显的生成伪影。
- **质量感知自适应融合（MSAF）**：根据输入质量特征，动态分配三个分支的融合权重。
- **少样本校准（FSC）**：使用目标域 support set 更新类别原型、温度和偏置，再对 query set 进行校准预测。

模型统一输出最终 logit、各分支 logit、融合权重和分支嵌入。训练使用二元交叉熵，并可加入分支一致性损失与多样性损失。

## 2. 目录结构

```text
.
├── train.py                         # 训练入口
├── eval.py                          # 标准评估与少样本校准入口
├── pyproject.toml                   # Python 版本与依赖
├── configs/
│   ├── fusion/                      # MSAF 主模型及变体
│   ├── calibration/                 # FSC 配置
│   ├── ablation/                    # 消融实验配置
│   └── baseline/                    # 基础模型与对比方法配置
└── src/
    ├── models/
    │   ├── detector.py              # MSAF-FSC 与基础检测器
    │   ├── branches.py              # 语义、局部和频谱分支
    │   ├── fusion.py                # 质量估计与自适应融合
    │   └── sota_baselines.py        # 对比方法工程封装
    ├── calibration/
    │   ├── prototype.py             # 类别原型与原型 logit
    │   ├── temperature_bias.py      # 温度和偏置校准
    │   └── fewshot_calibrator.py    # FSC 校准器
    ├── datasets/                    # manifest、文件夹和 Parquet 数据集
    ├── engine/                      # 训练、评估和少样本流程
    ├── losses/multi_branch.py       # 多分支辅助损失
    └── utils/                        # 配置、随机种子、指标和可视化
```

## 3. 环境安装

建议使用 Python 3.10 及支持 CUDA 的 PyTorch 环境。在本目录执行：

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -e .
```

Windows PowerShell 激活环境：

```powershell
.venv\Scripts\Activate.ps1
```

Linux/macOS 激活环境：

```bash
source .venv/bin/activate
```

`pyproject.toml` 声明了 PyTorch、torchvision、timm、OpenCLIP、Kornia、scikit-learn、Pandas 和 Matplotlib 等依赖。首次使用预训练骨干时可能需要下载权重；离线运行应提前缓存权重，或在配置中将 `semantic_pretrained` 设为 `false`。

## 4. 数据准备

### 4.1 CSV manifest

CSV 至少包含 `path` 和 `label`，可选 `generator`：

```csv
path,label,generator
/data/images/real_0001.png,0,real
/data/images/fake_0001.png,1,stable-diffusion
```

`0` 表示真实图像，`1` 表示 AI 生成图像。配置示例：

```yaml
data:
  format: manifest
  train_manifest: /data/splits/train.csv
  val_manifest: /data/splits/val.csv
  test_manifest: /data/splits/test.csv
  image_size: 224
  num_workers: 4
```

### 4.2 两级文件夹

`folder_two_level` 和 `folder_two_level_augmented` 使用以下结构：

```text
dataset_root/
├── generator_a/
│   ├── 0_real/
│   └── 1_fake/
└── generator_b/
    ├── 0_real/
    └── 1_fake/
```

训练配置通过 `data.roots.train` 和 `data.roots.val` 指定根目录。增强版本仅对训练集应用 JPEG 压缩和模糊增强。

### 4.3 Hugging Face Parquet

当 `data.format: hf_parquet` 时，可从本地缓存目录或 `repo_id` 读取 Parquet 分片，并使用 `hf_splits`、`hf_slice` 和 `hf_shuffle_seed` 控制切分与抽样。

## 5. 配置说明

所有实验由 YAML 控制。运行前必须检查：

- `experiment.output_dir`：权重、指标和预测结果的保存目录。
- `data.*`：本机数据路径、数据格式和切分。
- `model.checkpoint`：评估时读取的 `best.pth`。
- `model.semantic_pretrained`：是否加载预训练骨干。
- `data.num_workers`：Windows 或调试环境可先设为 `0`。

部分配置保留了原实验服务器的 `/root/autodl-tmp/...` 绝对路径，不能在其他机器直接运行。复现实验时应复制对应 YAML 并替换为本机路径。

论文主方法基础配置为：

```text
configs/fusion/msaf_rine_v2.yaml
```

该配置启用 RINE 风格 MAE 语义分支、局部分支、频谱分支、自适应融合、一致性约束和多样性约束。`msaf_rine_v2_seed123.yaml` 与 `msaf_rine_v2_seed777.yaml` 用于不同随机种子的重复实验。

## 6. 模型训练

设置训练集、验证集和输出目录后执行：

```bash
python train.py --config configs/fusion/msaf_rine_v2.yaml
```

程序自动选择 CUDA 或 CPU，并在 `experiment.output_dir` 中生成：

```text
history.csv          # 每轮损失、验证指标与耗时
best.pth             # 按验证 AUC 保存的最佳权重及完整配置
best_metrics.csv     # 最佳轮次验证指标
```

主要指标包括 AUC、Accuracy、F1 和 AP。类别不均衡时可设置 `loss.pos_weight: auto`，程序会根据训练标签计算正类权重。

## 7. 标准评估

评估配置必须包含测试数据和权重路径，例如：

```yaml
experiment:
  output_dir: outputs/msaf_rine_v2_test

data:
  format: manifest
  test_manifest: /data/splits/test.csv
  image_size: 224
  num_workers: 4

model:
  checkpoint: outputs/msaf_rine_v2_train/best.pth

eval:
  threshold: 0.5
  save_logits: true
```

执行：

```bash
python eval.py --config path/to/eval_config.yaml --mode standard
```

输出包括 `eval_metrics.csv`；当 `eval.save_logits: true` 时还会生成 `predictions.csv`，保存样本路径、标签、logit 和生成器名称。

## 8. 少样本校准

FSC 使用带标签的 support set 校准模型，并在独立 query set 上评估：

```yaml
experiment:
  output_dir: outputs/fewshot_target

data:
  support_manifest: /data/target/support.csv
  query_manifest: /data/target/query.csv
  image_size: 224
  num_workers: 4

model:
  checkpoint: outputs/msaf_rine_v2_train/best.pth

eval:
  threshold: 0.5
  save_logits: true
```

```bash
python eval.py --config path/to/fewshot_config.yaml --mode fewshot
```

`eval.py` 会提取 support set 的三个分支嵌入，拟合 FSC 校准器，并把 query set 指标写入 `eval_metrics.csv`。support set 应同时含真实类和生成类样本，且不能与 query set 重叠。

## 9. 消融与对比实验

`configs/ablation/` 包含无频谱分支、无自适应融合、无一致性损失和无多样性损失等设置，调用方式与主模型相同：

```bash
python train.py --config configs/ablation/crossshard_msaf_no_spectral.yaml
```

`configs/baseline/` 包含基础模型和若干对比方法配置。`src/models/sota_baselines.py` 中的模型是统一训练接口下的工程封装，不等同于各方法作者发布的完整官方仓库。论文级公平比较仍需核对预训练权重、预处理、训练协议和官方实现。

## 10. 复现建议

1. 从最接近的配置复制新 YAML，并替换数据与输出路径。
2. 固定 `experiment.seed`，记录数据切分和代码版本。
3. 为每组实验设置独立的 `experiment.output_dir`，避免覆盖结果。
4. 先用少量数据和 `data.num_workers: 0` 跑通训练、保存、加载和评估。
5. 正式实验运行多个随机种子，并报告均值与标准差。

## 11. 当前代码边界

- 本目录不包含论文数据集、训练权重和完整实验输出。
- 多个配置含原服务器绝对路径，迁移后必须修改。
- `train.py` 可构建 MSAF-FSC 及配置中列出的多种基线；当前 `eval.py` 的权重重建主要面向 `BaselineDetector` 和 `MSAFFSCDetector`，不能直接评估所有 `sota_baselines.py` 模型。
- `configs/calibration/fewshot_proto_temp.yaml` 中的 `calibration.shots` 等字段记录实验设定，但当前 `eval.py` 不会自动循环不同 shot 数；需预先生成各 shot 的 support manifest 并分别运行。
- 本目录没有自动生成 smoke 数据的脚本，示例数据或正式数据需自行准备。

## 12. 快速自检

修改配置和路径后，可按以下顺序检查流程：

```bash
python -m compileall train.py eval.py src
python train.py --config path/to/train_config.yaml
python eval.py --config path/to/eval_config.yaml --mode standard
python eval.py --config path/to/fewshot_config.yaml --mode fewshot
```

若生成 `best.pth`、`best_metrics.csv`、`eval_metrics.csv` 和所需的 `predictions.csv`，说明训练、标准评估与少样本校准链路已经跑通。
