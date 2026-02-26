# tools/prepare_single.py
# 🥔 Potato Alpha.MVP - 单图预处理工具 (含自适应量化)
# 用法：python tools\prepare_single.py <输入路径> <输出路径> [--colors N] [--size S]

import os
import sys
import argparse
from PIL import Image
import numpy as np
from sklearn.cluster import KMeans


# ==============================================================================
# 核心功能：自适应颜色量化 (K-Means)
# ==============================================================================

def adaptive_quantize(img_np, num_colors=16):
    """使用 K-Means 将图像量化为指定颜色数"""
    if num_colors is None or num_colors >= 256:
        return img_np

    h, w, _ = img_np.shape
    pixels = img_np.reshape(-1, 3)

    print(f"🎨 正在执行 K-Means 聚类 ({num_colors} 色)...")
    kmeans = KMeans(n_clusters=num_colors, random_state=42, n_init=10, max_iter=100)
    kmeans.fit(pixels)

    centers = kmeans.cluster_centers_.astype(np.uint8)
    labels = kmeans.labels_
    quantized = centers[labels].reshape(h, w, 3)

    return quantized


# ==============================================================================
# 路径格式化 (Windows 风格 \ )
# ==============================================================================

def fmt_path(path):
    """将路径格式化为 Windows 风格 (使用 \ 分隔符)"""
    return os.path.normpath(path).replace('/', '\\')


# ==============================================================================
# 主流程
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description='🥔 Potato 单图预处理工具')
    parser.add_argument('input', type=str, help='输入图片路径')
    parser.add_argument('output', type=str, help='输出图片路径 (包含文件名)')
    parser.add_argument('--colors', type=int, default=16, help='目标颜色数 (默认：16)')
    parser.add_argument('--size', type=int, default=64, help='输出分辨率 (默认：64)')

    args = parser.parse_args()

    # 检查输入文件
    if not os.path.exists(args.input):
        print(f"❌ 文件不存在：{fmt_path(args.input)}")
        sys.exit(1)

    # 加载图像
    print(f"📂 加载图像：{fmt_path(args.input)}")
    try:
        img = Image.open(args.input).convert('RGB')
    except Exception as e:
        print(f"❌ 无法加载图像：{e}")
        sys.exit(1)

    # 调整分辨率
    target_size = (args.size, args.size)
    print(f"📐 调整分辨率至：{args.size}x{args.size}")
    img_resized = img.resize(target_size, Image.Resampling.LANCZOS)
    img_np = np.array(img_resized)

    # 执行量化
    img_quantized = adaptive_quantize(img_np, num_colors=args.colors)

    # 自动创建输出目录 (如果输出路径包含目录)
    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        print(f"📁 输出目录：{fmt_path(output_dir)}")

    # 保存
    Image.fromarray(img_quantized).save(args.output)
    print(f"✅ 处理完成！已保存至：{fmt_path(args.output)}")


if __name__ == "__main__":
    main()