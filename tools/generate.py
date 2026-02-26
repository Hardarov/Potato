# tools/generate.py
# 🥔 Potato Alpha.MVP - 增强版推理脚本
# 功能：智能路径解析、自动输出目录、生成计时、显存监控

import torch
import torch.nn.functional as F
import sys
import os
import time
import argparse
from PIL import Image
import numpy as np

# ==============================================================================
# 1. 路径与环境配置
# ==============================================================================

# 获取项目根目录 (Potato/)
# 逻辑：当前文件 (tools) 的父目录 -> 根目录
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# 将根目录加入系统路径，以便导入 train 模块
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 导入模型和配置
from train.model import SimpleUNet
# 注意：我们只导入 config 用于获取默认输出目录，不强制依赖其模型文件名
import train.config as config


# ==============================================================================
# 2. 辅助函数：显存监控
# ==============================================================================

def get_gpu_memory_info():
    """返回当前 GPU 显存占用信息 (MB)"""
    if not torch.cuda.is_available():
        return None

    allocated = torch.cuda.memory_allocated() / 1024 / 1024
    reserved = torch.cuda.memory_reserved() / 1024 / 1024
    return {
        "allocated": allocated,
        "reserved": reserved
    }


def print_gpu_status(label=""):
    """打印显存状态"""
    info = get_gpu_memory_info()
    if info:
        prefix = f"[{label}] " if label else ""
        print(f"💾 {prefix}GPU 显存占用: {info['allocated']:.2f} MB (分配) / {info['reserved']:.2f} MB (预留)")
    else:
        if label:
            print(f"ℹ️ [{label}] 未检测到 CUDA 设备，使用 CPU 运行")


# ==============================================================================
# 3. 后处理量化函数
# ==============================================================================

def minimal_quantize(img_np, num_colors=16):
    """最小干预量化：仅自适应颜色量化 (K-Means)"""
    if num_colors is None or num_colors >= 256:
        return img_np

    from sklearn.cluster import KMeans
    h, w, _ = img_np.shape
    pixels = img_np.reshape(-1, 3)

    # 增加 n_init 以避免警告，提高稳定性
    kmeans = KMeans(n_clusters=num_colors, random_state=42, n_init=10, max_iter=100)
    kmeans.fit(pixels)

    centers = kmeans.cluster_centers_.astype(np.uint8)
    labels = kmeans.labels_
    quantized = centers[labels].reshape(h, w, 3)

    return quantized


# ==============================================================================
# 4. 生成核心逻辑
# ==============================================================================

def generate_one_step(model, device, resolution=(64, 64)):
    """一步生成 (1-NFE)"""
    model.eval()
    with torch.no_grad():
        batch_size = 1
        z_noisy = torch.randn(batch_size, 3, resolution[0], resolution[1], device=device)
        r_gen = torch.tensor([0.0], device=device)
        t_gen = torch.tensor([1.0], device=device)

        x_pred = model(z_noisy, r_gen, t_gen)

        img_np = (x_pred[0].cpu().permute(1, 2, 0).numpy() * 0.5 + 0.5)
        img_np = np.clip(img_np, 0, 1)
        img_np = (img_np * 255).astype('uint8')
        return img_np


def generate_multi_step(model, device, num_steps=50, resolution=(64, 64)):
    """多步 ODE 积分生成"""
    model.eval()
    with torch.no_grad():
        batch_size = 1
        x_t = torch.randn(batch_size, 3, resolution[0], resolution[1], device=device)
        ts = torch.linspace(1.0, 0.0, num_steps + 1, device=device)

        for i in range(num_steps):
            t_curr = ts[i]
            t_next = ts[i + 1]
            t_tensor = t_curr.expand(batch_size)
            r_tensor = t_tensor.clone()

            x_pred = model(x_t, r_tensor, t_tensor)
            t_safe = t_curr.view(-1, 1, 1, 1) + 1e-5
            v_pred = (x_t - x_pred) / t_safe
            x_t = x_t + v_pred * (t_next - t_curr)

        img_np = (x_t[0].cpu().permute(1, 2, 0).numpy() * 0.5 + 0.5)
        img_np = np.clip(img_np, 0, 1)
        img_np = (img_np * 255).astype('uint8')
        return img_np


# ==============================================================================
# 5. 主函数
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description='🥔 Potato 模型推理 (增强版)')

    # 参数定义
    parser.add_argument('--weights', type=str, required=True,
                        help='模型权重路径 (支持相对路径，如 checkpoints/model.pth 或 train/checkpoints/model.pth)')
    parser.add_argument('--output', type=str, default=None,
                        help='输出路径前缀 (默认: output/potato)。若包含扩展名将被忽略。')
    parser.add_argument('--resolution', type=int, default=64, help='分辨率 (默认 64)')
    parser.add_argument('--steps', type=int, default=1, help='生成步数 (1=一步生成, >1=多步 ODE)')
    parser.add_argument('--quantize', type=int, default=16, help='量化颜色数 (0=不量化)')
    parser.add_argument('--count', type=int, default=5, help='生成数量')

    args = parser.parse_args()

    # --------------------------------------------------------------------------
    # 步骤 1: 解析模型路径
    # --------------------------------------------------------------------------
    model_path = args.weights

    # 如果路径不是绝对路径，则基于项目根目录拼接
    if not os.path.isabs(model_path):
        # 尝试直接拼接根目录
        abs_path_candidate = os.path.join(project_root, model_path)
        if os.path.exists(abs_path_candidate):
            model_path = abs_path_candidate
        else:
            # 兼容旧习惯：如果用户输入的是 train/checkpoints/... 但实际在 checkpoints/...
            # 这里不做过度猜测，直接报错提示找不到的具体路径
            pass

    if not os.path.exists(model_path):
        print(f"❌ 错误：找不到模型文件 '{args.weights}'")
        print(
            f"   尝试查找的绝对路径：{os.path.abspath(model_path) if not os.path.isabs(args.weights) else args.weights}")
        print(f"   💡 提示：请在项目根目录 (Potato/) 下运行此命令。")
        print(f"   💡 示例：python tools/generate.py --weights checkpoints/Potato_Alpha_MVP_best.pth ...")
        return

    print(f"📦 已定位模型：{model_path}")

    # --------------------------------------------------------------------------
    # 步骤 2: 解析输出路径
    # --------------------------------------------------------------------------
    # 默认输出目录：根目录/output/
    default_output_dir = os.path.join(project_root, "output")
    os.makedirs(default_output_dir, exist_ok=True)  # 确保默认目录存在

    if args.output is None:
        # 如果用户没指定，使用默认前缀 potato
        output_base = os.path.join(default_output_dir, "potato")
    else:
        # 如果用户指定了
        user_out = args.output
        # 如果是相对路径，基于当前运行目录（通常建议用户在根目录运行，所以相对路径也是相对于根目录）
        # 为了稳健，如果用户给的是纯文件名，放入默认 output 目录；如果是路径，则按路径处理
        if os.path.dirname(user_out) == "":
            # 只是文件名，如 "mygen.png" -> 放入 output/mygen
            output_base = os.path.join(default_output_dir, os.path.splitext(user_out)[0])
        else:
            # 包含路径，如 "results/gen" -> 直接使用
            # 如果相对路径，基于当前工作目录解析
            output_base = os.path.splitext(user_out)[0]

    # 确保输出文件的父目录存在
    output_dir_to_create = os.path.dirname(output_base)
    if output_dir_to_create and not os.path.exists(output_dir_to_create):
        os.makedirs(output_dir_to_create, exist_ok=True)
        print(f"📁 已创建输出目录：{output_dir_to_create}")

    # --------------------------------------------------------------------------
    # 步骤 3: 设备准备与显存初始状态
    # --------------------------------------------------------------------------
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"💻 使用设备：{device}")

    # 打印初始显存
    print_gpu_status("加载前")

    # --------------------------------------------------------------------------
    # 步骤 4: 加载模型
    # --------------------------------------------------------------------------
    print("⏳ 正在加载模型...")
    model = SimpleUNet(channels=3).to(device)

    # 加载权重 (map_location 确保 CPU/GPU 兼容)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    # 打印加载后显存
    print_gpu_status("加载后")

    # --------------------------------------------------------------------------
    # 步骤 5: 生成循环
    # --------------------------------------------------------------------------
    resolution = (args.resolution, args.resolution)
    print("=" * 60)
    print(f"🚀 开始生成 | 分辨率:{resolution} | 步数:{args.steps} | 数量:{args.count}")
    if args.quantize > 0:
        print(f"🎨 量化开启：{args.quantize} 色")
    else:
        print(f"🎨 量化关闭")
    print("=" * 60)

    total_time = 0.0

    for i in range(args.count):
        # 记录单张开始时间
        start_time = time.time()

        # 生成
        if args.steps == 1:
            img_np = generate_one_step(model, device, resolution)
            suffix = "1step"
        else:
            img_np = generate_multi_step(model, device, args.steps, resolution)
            suffix = f"{args.steps}step"

        # 量化处理
        if args.quantize > 0:
            img_np = minimal_quantize(img_np, num_colors=args.quantize)
            suffix += f"_q{args.quantize}"

        # 记录结束时间
        end_time = time.time()
        elapsed = end_time - start_time
        total_time += elapsed

        # 构建最终文件名：potato000_1step_q16.png
        final_filename = f"{os.path.basename(output_base)}_{i:03d}_{suffix}.png"

        # 如果 output_base 包含目录，需要拼回去
        if os.path.dirname(output_base):
            output_path = os.path.join(os.path.dirname(output_base), final_filename)
        else:
            # 理论上不会发生，因为前面已经处理了 default_output_dir
            output_path = final_filename

        # 保存
        Image.fromarray(img_np).save(output_path)

        # 打印进度 (包含耗时)
        print(f"✅ [{i + 1}/{args.count}] 耗时:{elapsed:.3f}s | 保存至：{output_path}")

    # --------------------------------------------------------------------------
    # 步骤 6: 总结
    # --------------------------------------------------------------------------
    print("=" * 60)
    print(f"🎉 生成完成！")
    print(f"⏱️ 总耗时：{total_time:.3f}s (平均:{total_time / args.count:.3f}s/张)")
    print_gpu_status("完成后")
    print("=" * 60)


if __name__ == "__main__":
    main()