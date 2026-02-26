#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量检查当前文件夹下所有图像的颜色数量
支持格式: PNG, JPG, JPEG, BMP, TIFF
输出: 文件名 + 颜色数 + 尺寸
"""

import os
from PIL import Image

# 支持的图像扩展名（不区分大小写）
IMG_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif'}


def count_colors_in_image(image_path):
    """统计图像中的唯一颜色数量"""
    try:
        with Image.open(image_path) as img:
            # 转为 RGB（处理 RGBA/P 模式）
            if img.mode in ('RGBA', 'LA', 'P'):
                # 透明图：用白色背景合成
                background = Image.new('RGB', img.size, (255, 255, 255))
                if img.mode == 'P':
                    img = img.convert('RGBA')
                background.paste(img, mask=img.split()[-1] if img.mode == 'RGBA' else None)
                img = background
            elif img.mode != 'RGB':
                img = img.convert('RGB')

            colors = set(img.getdata())
            return len(colors), img.size
    except Exception as e:
        return None, str(e)


def main():
    # 获取脚本所在目录（即当前文件夹）
    folder = os.path.dirname(os.path.abspath(__file__))

    # 列出所有图像文件
    image_files = [
        f for f in os.listdir(folder)
        if os.path.isfile(os.path.join(folder, f)) and
           os.path.splitext(f)[1].lower() in IMG_EXTENSIONS
    ]

    if not image_files:
        print("❌ 当前文件夹中未找到支持的图像文件（PNG/JPG/BMP/TIFF）")
        input("\n按回车键退出...")
        return

    print(f"🔍 在 '{os.path.basename(folder)}' 中找到 {len(image_files)} 张图像\n")
    print(f"{'文件名':<30} {'颜色数':<8} {'尺寸'}")
    print("-" * 60)

    results = []
    for filename in sorted(image_files):
        filepath = os.path.join(folder, filename)
        color_count, info = count_colors_in_image(filepath)

        if color_count is not None:
            w, h = info
            line = f"{filename:<30} {color_count:<8} {w}×{h}"
            results.append((color_count, line))
            print(line)
        else:
            print(f"{filename:<30} ❌ 错误: {info}")

    # 按颜色数排序（可选）
    if results:
        print("\n📊 按颜色数排序（高→低）:")
        print("-" * 60)
        for _, line in sorted(results, key=lambda x: x[0], reverse=True):
            print(line)

    # 统计摘要
    valid_counts = [c for c, _ in results]
    if valid_counts:
        print(f"\n✅ 总结: 共 {len(valid_counts)} 张有效图像")
        print(f"   • 最少颜色: {min(valid_counts)}")
        print(f"   • 最多颜色: {max(valid_counts)}")
        under_16 = sum(1 for c in valid_counts if c <= 16)
        print(f"   • ≤16 色: {under_16} 张 ({under_16 / len(valid_counts) * 100:.1f}%)")

    input("\n按回车键退出...")


if __name__ == "__main__":
    main()