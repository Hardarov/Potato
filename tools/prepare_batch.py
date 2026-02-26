# tools/prepare_batch.py
# 🥔 Potato Alpha.MVP - 批量预处理工具 (含自适应量化)
# 用法：python tools\prepare_batch.py <输入文件夹> <输出文件夹> [--colors N] [--size S]

import os
import sys
import argparse
from PIL import Image
import numpy as np
from sklearn.cluster import KMeans
from tqdm import tqdm


# ==============================================================================
# 核心功能：自适应颜色量化 (K-Means)
# ==============================================================================

def adaptive_quantize(img_np, num_colors=16):
    """使用 K-Means 将图像量化为指定颜色数"""
    if num_colors is None or num_colors >= 256:
        return img_np

    h, w, _ = img_np.shape
    pixels = img_np.reshape(-1, 3)

    unique_colors = len(set(map(tuple, pixels)))
    if unique_colors <= num_colors:
        return img_np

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
    parser = argparse.ArgumentParser(description='🥔 Potato 批量预处理工具')
    parser.add_argument('input_dir', type=str, help='输入文件夹路径')
    parser.add_argument('output_dir', type=str, help='输出文件夹路径')
    parser.add_argument('--colors', type=int, default=16, help='目标颜色数 (默认：16)')
    parser.add_argument('--size', type=int, default=64, help='输出分辨率 (默认：64)')

    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        print(f"❌ 输入目录不存在：{fmt_path(args.input_dir)}")
        sys.exit(1)

    # 自动创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 获取所有图片文件
    valid_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.webp']
    files = [f for f in os.listdir(args.input_dir) if os.path.splitext(f)[1].lower() in valid_extensions]

    if not files:
        print(f"⚠️ 目录中未找到图片文件：{fmt_path(args.input_dir)}")
        sys.exit(1)

    print(f"📂 发现 {len(files)} 张图片")
    print(f"🎨 目标颜色数：{args.colors}")
    print(f"📐 目标分辨率：{args.size}x{args.size}")
    print(f"📁 输出目录：{fmt_path(args.output_dir)}")
    print("=" * 60)

    # 批量处理
    for filename in tqdm(files, desc="处理中"):
        try:
            input_path = os.path.join(args.input_dir, filename)

            img = Image.open(input_path).convert('RGB')

            target_size = (args.size, args.size)
            img_resized = img.resize(target_size, Image.Resampling.LANCZOS)
            img_np = np.array(img_resized)

            img_quantized = adaptive_quantize(img_np, num_colors=args.colors)

            name, ext = os.path.splitext(filename)
            output_filename = f"{name}_q{args.colors}_{args.size}{ext}"
            output_path = os.path.join(args.output_dir, output_filename)

            Image.fromarray(img_quantized).save(output_path)

        except Exception as e:
            print(f"\n❌ 处理失败 {filename}: {e}")

    print("=" * 60)
    print(f"✅ 批量处理完成！共处理 {len(files)} 张图片")
    print(f"📁 结果保存在：{fmt_path(args.output_dir)}")


if __name__ == "__main__":
    main()