# tools\postprocess_adapter.py
# 通用素材（独立游戏）后处理适配器
# 支持多种模式：人物、场景、道具、UI、像素画 等等

import numpy as np
from PIL import Image,ImageFilter
import os
import sys
from enum import Enum

# ================== 处理模式定义 ==================
class ProcessMode(Enum):
    """处理模式枚举"""
    AUTO = "auto"
    PORTRAIT = "portrait"
    SCENE = "scene"
    ITEM = "item"
    UI = "ui"
    PIXEL_ART = "pixel_art"
    CLEAN = "clean"
    DETAIL = "detail"
    MINIMAL = "minimal"

# 各模式的默认参数配置
MODE_CONFIGS = {
    ProcessMode.AUTO: {
        "name": "自动检测",
        "smooth_radius": 0,
        "smooth_strength": 0.0,
        "quantize_colors": None,
        "description": "根据图像特征自动选择最佳模式"
    },

    ProcessMode.PORTRAIT: {
        "name": "人物/角色",
        "smooth_radius": 1,
        "smooth_strength": 0.4,
        "quantize_colors": None,  # 不量化，保持连续
        "description": "保留细腻颜色过渡，轻微平滑噪点"
    },

    ProcessMode.SCENE: {
        "name": "场景/背景",
        "smooth_radius": 2,
        "smooth_strength": 0.6,
        "quantize_colors": 256,  # 量化到256色
        "description": "统一大面积色块，去除天空/地面噪点"
    },

    ProcessMode.ITEM: {
        "name": "道具/物品",
        "smooth_radius": 0,
        "smooth_strength": 0.2,
        "quantize_colors": 64,  # 量化到64色
        "description": "保护硬边缘，统一道具颜色"
    },

    ProcessMode.UI: {
        "name": "UI元素",
        "smooth_radius": 0,
        "smooth_strength": 0.1,
        "quantize_colors": 32,  # 量化到32色
        "description": "几何形状锐利，颜色简洁"
    },

    ProcessMode.PIXEL_ART: {
        "name": "传统像素画",
        "smooth_radius": 0,
        "smooth_strength": 0.0,
        "quantize_colors": 16,  # 量化到16色
        "description": "硬边缘，有限调色板"
    },

    ProcessMode.CLEAN: {
        "name": "极度清洁",
        "smooth_radius": 1,
        "smooth_strength": 0.2,
        "quantize_colors": None,  # 无量化
        "description": "最小干预，仅去除明显噪点"
    },

    ProcessMode.DETAIL: {
        "name": "保细节",
        "smooth_radius": 0,
        "smooth_strength": 0.0,
        "quantize_colors": None,  # 无量化
        "description": "只去孤立噪点，绝对保护五官边缘"
    },

    ProcessMode.MINIMAL: {
        "name": "最小干预",
        "smooth_radius": 0,
        "smooth_strength": 0.0,
        "quantize_colors": 16,      # 默认 16 色
        "description": "纯颜色量化"
    },
}

# ================== 核心处理函数 ==================
def gaussian_smooth(img_np,radius=1,strength=0.5):
     """
     高斯平滑 + 原图混合
     """
     img_pil = Image.fromarray(img_np)
     smoothed_pil = img_pil.filter(ImageFilter.GaussianBlur(radius=radius))
     smoothed_np = np.array(smoothed_pil).astype(np.float32)

     # 混合
     result = img_np.astype(np.float32) * (1 - strength) + smoothed_np * strength
     return np.clip(result,0,255).astype(np.uint8)


def enhance_colors(img_np, saturation=1.2, contrast=1.1):
    """
    颜色增强：提升饱和度和对比度
    解决生成图颜色偏淡问题
    """
    import cv2

    # 转 float32
    img = img_np.astype(np.float32) / 255.0

    # 转 HSV 空间调整饱和度
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    s = np.clip(s * saturation, 0, 1)
    hsv = cv2.merge([h, s, v])
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    # 调整对比度
    img = np.clip((img - 0.5) * contrast + 0.5, 0, 1)

    return (img * 255).astype(np.uint8)

def adaptive_quantize(img_np,num_colors=128):
    """
    自适应颜色量化(K-Means)
    """
    from sklearn.cluster import KMeans

    h,w,_ = img_np.shape
    pixels = img_np.reshape(-1,3)

    # K-Means类聚
    kmeans = KMeans(n_clusters=num_colors, random_state=42,n_init=10,max_iter=100)
    kmeans.fit(pixels)

    # 替换为聚类中心
    centers = kmeans.cluster_centers_.astype(np.uint8)
    labels = kmeans.labels_
    quantized = centers[labels].reshape(h,w,3)

    return quantized


def color_coherence_filter(img_np, threshold=15):
    """
    颜色一致性滤波：将小区域的颜色合并到邻近大区域
    去除孤立噪点像素
    """
    from scipy import ndimage

    result = img_np.copy()

    # 对每个颜色通道处理
    for c in range(3):
        channel = img_np[:, :, c]
        # 使用 ndimage.median_filter
        filtered = ndimage.median_filter(channel, size=3)

        # 只替换差异大的像素
        mask = np.abs(channel.astype(np.int16) - filtered.astype(np.int16)) > threshold
        result[:, :, c][mask] = filtered[mask]

    return result

def analyze_image_features(img_np):
    """
    分析图像特征，用于自动模式选择
    """
    h,w,_ = img_np.shape

    # 1.颜色数量统计
    pixels = img_np.reshape(-1,3)
    unique_colors = len(set(map(tuple,pixels)))
    color_ratio = unique_colors/(h*w)

    # 2.边缘密度检测
    gray = img_np.mean(axis=2).astype(np.float32)/255.0
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])

    from scipy import ndimage
    edge_x = ndimage.convolve(gray,sobel_x)
    edge_y = ndimage.convolve(gray,sobel_y)
    edge_magnitude = np.sqrt(edge_x**2 + edge_y**2)
    edge_density = (edge_magnitude > 0.1).sum()/(h*w)

    return {
        "unique_colors": unique_colors,
        "color_ratio": color_ratio,
        "edge_density": edge_density,
        "resolution": (h,w),
    }

def auto_select_mode(features):
    """
    根据图像特征自动选择处理模式
    """
    color_ratio = features["color_ratio"]
    edge_density = features["edge_density"]

    if color_ratio < 0.01 and edge_density > 0.3:
        return ProcessMode.PIXEL_ART
    elif color_ratio > 0.5 and edge_density <0.2:
        return ProcessMode.PORTRAIT
    elif color_ratio > 0.3:
        return ProcessMode.SCENE
    elif edge_density > 0.4:
        return ProcessMode.ITEM
    else:
        return ProcessMode.CLEAN

def process_image(img_np,mode=ProcessMode.CLEAN,custom_config=None):
    """
    统一处理接口

    :param img_np: 输入图像numpy数组[H,W,3]uint8
    :param mode: 处理模式
    :param custom_config: 自定义配置字典（可选）
    :return: result_np: 处理后图像
             info: 处理信息字典
    """
    # 获取配置
    if mode == ProcessMode.AUTO:
        features = analyze_image_features(img_np)
        mode = auto_select_mode(features)
        auto_detected = True
    else:
        auto_detected = False

    config = MODE_CONFIGS[mode].copy()
    if custom_config:
        config.update(custom_config)

    info = {
        "mode": mode.value,
        "mode_name": config["name"],
        "auto_detected": auto_detected,
        "steps": [],
    }

    result = img_np.copy()

    # # 步骤1：平滑处理  <-  已禁用，只保留量化
    # if config["smooth_radius"]>0 and config["smooth_strength"]>0:
    #     result = gaussian_smooth(
    #         result,
    #         radius=config["smooth_radius"],
    #         strength=config["smooth_strength"]
    #     )
    #     info["steps"].append(f"高斯平滑 (r={config['smooth_radius']}, s={config['smooth_strength']})")

    # # 步骤2：颜色一致性滤波  <-  已禁用，只保留量化
    # if mode in [ProcessMode.SCENE, ProcessMode.PORTRAIT, ProcessMode.CLEAN, ProcessMode.DETAIL]:
    #     result = color_coherence_filter(result, threshold=15)
    #     info["steps"].append("颜色一致性滤波")

    # 步骤3：颜色量化
    if config["quantize_colors"] is not None:
        result = adaptive_quantize(result, num_colors=config["quantize_colors"])
        info["steps"].append(f"颜色量化 ({config['quantize_colors']}色)")

    # 步骤4：颜色增强
    if config.get("enhance_saturation", 1.0) != 1.0 or config.get("enhance_contrast", 1.0) != 1.0:
        result = enhance_colors(
            result,
            saturation=config.get("enhance_saturation", 1.0),
            contrast=config.get("enhance_contrast", 1.0)
        )
        info["steps"].append(
            f"颜色增强 (s={config.get('enhance_saturation', 1.0)}, c={config.get('enhance_contrast', 1.0)})")

    info["output_colors"] = len(set(map(tuple, result.reshape(-1, 3))))

    return result, info

# ================== 命令行接口 ==================
def main():
    if len(sys.argv) < 3:
        print("=" * 60)
        print("🥔 Potato Postprocess Adapter v1.0")
        print("=" * 60)
        print("\n用法:")
        print("  python postprocess_adapter.py <输入图> <输出图> [模式] [参数]")
        print("\n可用模式:")
        for m in ProcessMode:
            config = MODE_CONFIGS[m]
            print(f"  {m.value:12s} - {config['name']:10s} : {config['description']}")
        print("\n示例:")
        print("  python postprocess_adapter.py input.png output.png auto")
        print("  python postprocess_adapter.py input.png output.png portrait")
        print("  python postprocess_adapter.py input.png output.png scene")
        print("  python postprocess_adapter.py input.png output.png item --colors 64")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]
    mode_name = sys.argv[3] if len(sys.argv) > 3 else "auto"

    # 解析模式
    mode_name = mode_name.strip().lower()  # ← 新增：去除空格并转小写

    # 手动映射，避免枚举解析问题
    mode_map = {
        "auto": ProcessMode.AUTO,
        "portrait": ProcessMode.PORTRAIT,
        "scene": ProcessMode.SCENE,
        "item": ProcessMode.ITEM,
        "ui": ProcessMode.UI,
        "pixel_art": ProcessMode.PIXEL_ART,
        "clean": ProcessMode.CLEAN,
        "detail": ProcessMode.DETAIL,
        "minimal": ProcessMode.MINIMAL
    }

    if mode_name not in mode_map:
        print(f"❌ 未知模式：{mode_name}")
        print(f"可用模式：{list(mode_map.keys())}")
        sys.exit(1)

    mode = mode_map[mode_name]

    # 解析自定义参数
    custom_config = {}
    if "--colors" in sys.argv:
        idx = sys.argv.index("--colors")
        custom_config["quantize_colors"] = int(sys.argv[idx + 1])
    if "--smooth" in sys.argv:
        idx = sys.argv.index("--smooth")
        custom_config["smooth_strength"] = float(sys.argv[idx + 1])

    # 处理图像
    img = Image.open(input_path).convert('RGB')
    img_np = np.array(img)

    result_np, info = process_image(img_np, mode, custom_config)

    Image.fromarray(result_np).save(output_path)

    print("=" * 60)
    print(f"✅ 处理完成！")
    print(f"   输入：{input_path}")
    print(f"   输出：{output_path}")
    print(f"   模式：{info['mode_name']} ({'自动检测' if info['auto_detected'] else '手动指定'})")
    print(f"   步骤：{' → '.join(info['steps']) if info['steps'] else '无'}")
    print(f"   输出颜色数：{info['output_colors']}")
    print("=" * 60)

if __name__ == "__main__":
    main()