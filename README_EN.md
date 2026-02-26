# 🥔 Potato Project (Alpha MVP)

> **Native 64×64 Pixel-Space Generation Model – A Latent-free Implementation Based on pMF (Pixel Mean Flow), Built for Pixel Art.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Paper: pMF (He et al.)](https://img.shields.io/badge/Paper-pMF%20(He%20et%20al.)-b31b1b.svg)](https://arxiv.org/pdf/2601.22158v1)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Status: Alpha MVP](https://img.shields.io/badge/Status-Alpha%20MVP-orange.svg)](./README.md)

## 👋 About

**Potato** is a **64×64 native pixel art generation model** trained from scratch, based on the pMF paper by **MIT's Kaiming He team**. It is trained entirely in pixel space (no VAE), uses **single-step generation**, and produces sharp, well-structured outputs tailored for game development. The code was written with the assistance of LLMs and is currently maintained by me personally. As an undergraduate student, my time is limited and responses may be slow, but I will carefully address every Issue and PR.

> **Note:** All source code comments in this repository are currently in Chinese, as the project originated from a Chinese-speaking developer. However, this documentation and all user-facing guides are provided in English. If you encounter any difficulties understanding the code due to language, please feel free to open an Issue or submit a PR with translations – contributions are highly appreciated!

**Current Version (Alpha MVP)**  
- ✅ pMF core implementation (x-prediction + Flow Matching + single-step sampling)  
- ✅ Unconditional 64×64 generation, high-quality line art  
- ✅ Post-processing quantization to ≤16 colors (CPU, 2‑3 sec/image)

### ⚠️ Current Limitations
- Colors are “dirty” and require post‑processing quantization  
- No text conditioning (unconditional only)  
- Color transitions are often harsh  
- Limited model capacity (<4M parameters)  
- Post‑processing runs on CPU, slow (next step: integrate an end‑to‑end colorization model)

### ✨ Key Features
- **⚡ True single‑step generation**: 1‑NFE, extremely fast inference  
- **🖼️ Native pixel space**: no compression artifacts, absolutely sharp lines  
- **🎯 Designed for pixel art**: outputs ≤16 colors; future versions will eliminate post‑processing  
- **🧪 Lightweight & reproducible**: <4M params, <1GB VRAM, suitable for laptop experiments  

## 🛠️ Installation Guide

### 1️⃣ Create a virtual environment (recommended)
Use conda or venv to isolate dependencies.

```bash
# Conda
conda create -n potato python=3.10
conda activate potato

# or venv
python -m venv potato
# Windows
potato\Scripts\activate
# Linux/Mac
source potato/bin/activate
```

### 2️⃣ Install PyTorch
Choose the appropriate version for your GPU and driver.  
See: [https://pytorch.org/](https://pytorch.org/)

### 3️⃣ Install project dependencies
With the environment activated, run:

```bash
pip install -r requirements.txt
```

### ✅ Done
Now you're ready to use Potato!

## 🚀 Quick Start

### 1️⃣ Prepare data
Put any image into `data/debug/`. You can use `tools/prepare_single.py` to resize and quantize it to 64×64.

### 2️⃣ Train the model
```bash
python train/train.py
```
- Real‑time display of loss and generated previews  
- Best model automatically saved to `checkpoints/Potato_Alpha_MVP_best.pth`  
- You can interrupt training at any time; restarting will resume automatically  

### 3️⃣ Generate images
```bash
python tools/generate.py --weights checkpoints/Potato_Alpha_MVP_best.pth --count 5
```
Arguments:
- `--weights`: path to model weights
- `--count`: number of images to generate (default 5)
- `--steps`: sampling steps (default 1, i.e. single-step; >1 enables multi-step ODE)
- `--quantize`: target color count for quantization (default 16; 0 disables quantization)
- `--output`: output filename prefix

Generated images are saved in the `output/` directory.

## 🗂️ Project Structure
```
Potato/
├── data/                 # Training data (put images in debug/)
├── tools/                # Utility scripts
│   ├── check_color_count.py
│   ├── generate.py
│   ├── postprocess_adapter.py
│   ├── prepare_batch.py
│   └── prepare_single.py
├── train/                # Training modules
│   ├── outputs_PMF/      # Training previews
│   ├── check_params.py
│   ├── config.py         # ⭐ Core configuration
│   ├── dataset.py
│   ├── model.py
│   └── train.py
├── checkpoints/          # Saved models
├── LICENSE
├── README.md
├── README_EN.md
├── README_RU.md
└── requirements.txt
```

## 🔧 Tool Scripts Usage Guide

Below is a detailed guide for the five utility scripts, presented in tables for easy reference.

### 1. `prepare_single.py` – Single‑image preprocessing
| Item | Description |
|------|-------------|
| **Function** | Resize a single arbitrary image to a specified resolution (default 64×64) and quantize to a target color count (default 16), producing a pixel‑art image ready for training. |
| **Command** | `python tools/prepare_single.py <input_path> <output_path> [--colors N] [--size S]` |
| **Required** | `input_path`: source image path<br>`output_path`: output path (including filename) |
| **Options** | `--colors N`: target color count (default 16)<br>`--size S`: output resolution (default 64) |
| **Example** | `python tools/prepare_single.py my_artwork.png output/processed.png --colors 16 --size 64` |
| **Note** | Output directory is created automatically if it doesn't exist; quantization uses K‑Means clustering. |

### 2. `prepare_batch.py` – Batch preprocessing
| Item | Description |
|------|-------------|
| **Function** | Batch process all images in a given folder: resize to a specified resolution and quantize to a target color count, saving results to an output folder. |
| **Command** | `python tools/prepare_batch.py <input_dir> <output_dir> [--colors N] [--size S]` |
| **Required** | `input_dir`: source image directory<br>`output_dir`: output directory |
| **Options** | `--colors N`: target color count (default 16)<br>`--size S`: output resolution (default 64) |
| **Example** | `python tools/prepare_batch.py data/raw data/processed --colors 16 --size 64` |
| **Note** | Supported formats: png, jpg, jpeg, bmp, webp; automatically skips images that already meet the color count requirement. |

### 3. `generate.py` – Model inference
| Item | Description |
|------|-------------|
| **Function** | Generate pixel art using a trained model. Supports single‑step and multi‑step ODE sampling, with optional quantization. |
| **Command** | `python tools/generate.py --weights <weights_path> [--output <prefix>] [--resolution N] [--steps N] [--quantize N] [--count N]` |
| **Required** | `--weights`: path to model weights (e.g., `checkpoints/Potato_Alpha_MVP_best.pth`) |
| **Options** | `--output`: output file prefix (default `output/potato`; actual files become `prefix_000_suffix.png`)<br>`--resolution`: generation resolution (default 64)<br>`--steps`: sampling steps (1 = single-step, >1 = multi-step ODE, default 1)<br>`--quantize`: target color count (0 = no quantization, default 16)<br>`--count`: number of images (default 5) |
| **Example** | `python tools/generate.py --weights checkpoints/Potato_Alpha_MVP_best.pth --count 10 --steps 50 --quantize 16` |
| **Note** | The script automatically locates the project root; output directories are created automatically; GPU memory monitoring is included. |

### 4. `postprocess_adapter.py` – Post‑processing adapter (under development)
| Item | Description |
|------|-------------|
| **Function** | Post‑process generated images, mainly to perform K‑Means quantization to reduce “dirty” colors. Currently only `minimal` mode is stable; other modes are experimental. |
| **Command** | `python tools/postprocess_adapter.py <input_image> <output_image> [mode] [--colors N]` |
| **Required** | `input_image`: path to input image<br>`output_image`: path to save processed image |
| **Options** | `mode`: processing mode; options: `auto`, `portrait`, `scene`, `item`, `ui`, `pixel_art`, `clean`, `detail`, `minimal` (default `auto`)<br>`--colors N`: custom quantization color count (overrides mode default) |
| **Example** | `python tools/postprocess_adapter.py output/potato_000_1step.png output/cleaned.png minimal --colors 16` |
| **Note** | **It is recommended to use only `minimal` mode**, which simply performs color quantization. Other modes may produce unpredictable results. |

### 5. `check_color_count.py` – Color count checker
| Item | Description |
|------|-------------|
| **Function** | Check the number of colors in all images in the current folder and output statistics (filename, color count, dimensions). |
| **Command** | Copy this script **into the target folder** and run it directly: `python check_color_count.py` (no arguments) |
| **Example** | Navigate to the folder containing your images and run `python /path/to/check_color_count.py`. |
| **Note** | Supported formats: png, jpg, jpeg, bmp, tiff; automatically ignores alpha channel; results are sorted by color count and include percentage of images with ≤16 colors. |

---

The above covers common usage of all five utility scripts in the Potato Alpha MVP release. For issues or suggestions, please open an Issue.

## 🤝 Contribution Guide
Issues and PRs are welcome!
- Fork the repo → create a feature branch → commit changes → push to your branch → open a Pull Request
- Keep code style consistent and add necessary comments
- By submitting code, you agree to the [MIT License](LICENSE)

### Vision
To become a “pixel‑perfect, generate‑and‑use” asset production tool for indie game developers. 🥔

## 📚 Citation
```bibtex
@article{he2026pMF,
  title={One-step Latent-free Image Generation with Pixel Mean Flows},
  author={He, Kaiming and others},
  journal={arXiv preprint arXiv:2601.22158},
  year={2026}
}
```

---

**Project initiated by:** [Hardarov](https://github.com/Hardarov)  
Maintainer: Hardarov (personal project), contributions welcome!