# 🥔 Potato Project (Alpha MVP)

> **原生 64×64 像素空间生成模型 —— 基于 pMF (Pixel Mean Flow) 的 Latent-free 实现，为像素画而生。**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Paper: pMF (He et al.)](https://img.shields.io/badge/Paper-pMF%20(He%20et%20al.)-b31b1b.svg)](https://arxiv.org/pdf/2601.22158v1)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Status: Alpha MVP](https://img.shields.io/badge/Status-Alpha%20MVP-orange.svg)](./README.md)

## 👋 关于本项目

**Potato** 从零训练 **64×64 原生像素画**，基于 **MIT 何恺明团队 pMF 论文**，完全在像素空间训练（无 VAE），**单步生成**，结构锐利，专为游戏开发设计。代码由我借助 LLM 完成，目前由我个人维护。因为本人是本科生，能力有限，回复可能较慢，但会认真对待每一个 Issue 和 PR。

**当前版本 (Alpha MVP)**  
- ✅ pMF 核心复现（x-prediction + Flow Matching + 单步采样）  
- ✅ 无条件 64×64 生成，线稿质量优异  
- ✅ 后处理量化 ≤16 色（CPU 2‑3 秒/张）

### ⚠️ 当前局限
- 颜色脏，需后处理量化  
- 无条件生成  
- 色彩过渡生硬  
- 模型容量有限  
- 后处理 CPU 速度慢（下一步将集成端到端上色模型）

### ✨ 核心特色
- **⚡ 真·单步生成**：1-NFE，极速推理  
- **🖼️ 原生像素空间**：无压缩失真，线条绝对锐利  
- **🎯 像素画专用**：输出 ≤16 色，未来版本无需后处理  
- **🧪 轻量可复现**：<4M 参数，显存 <1GB，适合笔记本实验  

## 🛠️ 安装指南

### 1️⃣ 创建虚拟环境（推荐）
使用 conda 或 venv 隔离环境，避免依赖冲突。

```bash
# Conda
conda create -n potato python=3.10
conda activate potato

# 或 venv
python -m venv potato
# Windows
potato\Scripts\activate
# Linux/Mac
source potato/bin/activate
```

### 2️⃣ 安装 PyTorch
根据你的显卡和驱动选择合适的版本。  
详见：[https://pytorch.org/](https://pytorch.org/)

### 3️⃣ 安装项目依赖
激活环境后，运行下面的命令：

```bash
pip install -r requirements.txt
```

### ✅ 完成
现在你可以开始使用 Potato 了！

## 🚀 快速开始

### 1️⃣ 准备数据
将任意图片放入 `data/debug/`，可使用 `tools/prepare_single.py` 脚本处理成 64×64 分辨率。

### 2️⃣ 训练模型
```bash
python train/train.py
```
- 实时显示 Loss 和生成预览  
- 最佳模型自动保存至 `checkpoints/Potato_Alpha_MVP_best.pth`  
- 可随时中断，再次运行自动续训

### 3️⃣ 推理生成
```bash
python tools/generate.py --weights checkpoints/Potato_Alpha_MVP_best.pth --count 5
```
参数说明：
- `--weights`：权重路径
- `--count`：生成数量（默认 5）
- `--steps`：步数（默认 1，即单步生成）
- `--quantize`：量化颜色数（默认 16）
- `--output`：输出路径前缀

生成图片保存在 `output/` 目录。

## 🗂️ 项目结构
```
Potato/
├── data/                 # 训练数据（debug/ 放图片）
├── tools/                # 工具脚本
│   ├── check_color_count.py
│   ├── generate.py
│   ├── postprocess_adapter.py
│   ├── prepare_batch.py
│   └── prepare_single.py
├── train/                # 训练模块
│   ├── outputs_PMF/      # 训练预览图
│   ├── check_params.py
│   ├── config.py         # ⭐ 核心配置
│   ├── dataset.py
│   ├── model.py
│   └── train.py
├── checkpoints/          # 模型保存
├── LICENSE
├── README.md
├── README_EN.md
├── README_RU.md
└── requirements.txt
```

## 🔧 工具脚本使用指南

以下是 Potato 项目五个工具脚本的详细使用指南，以表格形式呈现，方便查阅。

### 1. `prepare_single.py` —— 单图预处理
| 项目 | 说明 |
|------|------|
| **功能** | 将任意单张图像调整为指定分辨率（默认 64×64）并量化至目标颜色数（默认 16 色），输出可直接用于训练的像素图。 |
| **命令格式** | `python tools/prepare_single.py <输入路径> <输出路径> [--colors N] [--size S]` |
| **必选参数** | `输入路径`：源图片路径<br>`输出路径`：处理后图片保存路径（含文件名） |
| **可选参数** | `--colors N`：目标颜色数（默认 16）<br>`--size S`：输出分辨率（默认 64） |
| **示例** | `python tools/prepare_single.py my_artwork.png output/processed.png --colors 16 --size 64` |
| **备注** | 输出目录若不存在会自动创建；量化使用 K‑Means 聚类。 |

### 2. `prepare_batch.py` —— 批量预处理
| 项目 | 说明 |
|------|------|
| **功能** | 批量处理指定文件夹内所有图像，统一调整为指定分辨率并量化至目标颜色数，保存至输出文件夹。 |
| **命令格式** | `python tools/prepare_batch.py <输入文件夹> <输出文件夹> [--colors N] [--size S]` |
| **必选参数** | `输入文件夹`：源图片所在目录<br>`输出文件夹`：处理后图片保存目录 |
| **可选参数** | `--colors N`：目标颜色数（默认 16）<br>`--size S`：输出分辨率（默认 64） |
| **示例** | `python tools/prepare_batch.py data/raw data/processed --colors 16 --size 64` |
| **备注** | 支持格式：png, jpg, jpeg, bmp, webp；自动跳过颜色数已符合要求的图像以节省时间。 |

### 3. `generate.py` —— 模型推理生成
| 项目 | 说明 |
|------|------|
| **功能** | 使用训练好的模型生成像素画，支持一步生成和多步 ODE 采样，并可选择后处理量化。 |
| **命令格式** | `python tools/generate.py --weights <权重路径> [--output <前缀>] [--resolution N] [--steps N] [--quantize N] [--count N]` |
| **必选参数** | `--weights`：模型权重文件路径（如 `checkpoints/Potato_Alpha_MVP_best.pth`） |
| **可选参数** | `--output`：输出文件前缀（默认 `output/potato`，实际文件名为 `前缀_编号_参数.png`）<br>`--resolution`：生成分辨率（默认 64）<br>`--steps`：采样步数（1=一步生成，>1 为多步 ODE，默认 1）<br>`--quantize`：量化颜色数（0=不量化，默认 16）<br>`--count`：生成数量（默认 5） |
| **示例** | `python tools/generate.py --weights checkpoints/Potato_Alpha_MVP_best.pth --count 10 --steps 50 --quantize 16` |
| **备注** | 脚本会自动定位项目根目录；输出目录自动创建；支持 GPU 显存监控。 |

### 4. `postprocess_adapter.py` —— 后处理适配器（开发中）
| 项目 | 说明 |
|------|------|
| **功能** | 对生成图像进行后处理，主要提供颜色量化（K‑Means）以降低“脏”感。当前仅 `minimal` 模式稳定，其他模式仍在探索中。 |
| **命令格式** | `python tools/postprocess_adapter.py <输入图> <输出图> [模式] [--colors N]` |
| **必选参数** | `输入图`：待处理图片路径<br>`输出图`：处理后保存路径 |
| **可选参数** | `模式`：处理模式，可选 `auto`, `portrait`, `scene`, `item`, `ui`, `pixel_art`, `clean`, `detail`, `minimal`（默认 `auto`）<br>`--colors N`：自定义量化颜色数（覆盖模式默认值） |
| **示例** | `python tools/postprocess_adapter.py output/potato_000_1step.png output/cleaned.png minimal --colors 16` |
| **备注** | **建议仅使用 `minimal` 模式**，该模式仅执行颜色量化，其余模式可能产生不可预期效果。 |

### 5. `check_color_count.py` —— 颜色数检测
| 项目 | 说明 |
|------|------|
| **功能** | 检测当前文件夹下所有图像的颜色数量，并输出统计信息（文件名、颜色数、尺寸）。 |
| **命令格式** | 将该脚本**复制到目标文件夹**后直接运行：`python check_color_count.py`（无需参数） |
| **示例** | 进入存放图片的目录，执行 `python /path/to/check_color_count.py` 即可。 |
| **备注** | 支持格式：png, jpg, jpeg, bmp, tiff；自动忽略透明通道；结果按颜色数排序并统计 ≤16 色的图片比例。 |

---

以上指南覆盖了 Potato Alpha MVP 版本中所有工具脚本的常见用法。如有问题或建议，欢迎提交 Issue。

## 🤝 贡献指南
欢迎 Issue 和 PR！
- Fork 仓库 → 创建特性分支 → 提交更改 → 推送到分支 → 发起 PR
- 保持代码风格一致，添加必要注释
- 提交代码即表示同意 [MIT License](LICENSE)

### 愿景
成为独立游戏开发者“像素完美、即生成即用”的素材生产工具。🥔

## 📚 引用
```bibtex
@article{he2026pMF,
  title={One-step Latent-free Image Generation with Pixel Mean Flows},
  author={He, Kaiming and others},
  journal={arXiv preprint arXiv:2601.22158},
  year={2026}
}
```

---

**项目发起人：** [Hardarov](https://github.com/Hardarov)  
维护者：Hardarov（个人），欢迎贡献！