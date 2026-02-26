# train/config.py
# 🥔 Potato Project - 统一配置管理中心 (Alpha MVP)
# 本脚本由Day7创建
# ⚠️ 已添加路径自动修正

import os

# ==============================================================================
# 【核心修复】动态计算项目根目录
# ==============================================================================

# 1. 获取 config.py 所在的绝对目录 (应该是 .../Potato/train)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# 2. 尝试向上跳一级作为根目录 (应该是 .../Potato)
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

# 3. 【自动修正逻辑】
# 如果计算出的根目录结尾是 'train'，说明少跳了一级，强制再跳一次
if os.path.basename(PROJECT_ROOT).lower() == 'train':
    PROJECT_ROOT = os.path.dirname(PROJECT_ROOT)
    print("⚠️ [Config Fix] 检测到根目录异常，已自动修正为: " + PROJECT_ROOT)

# 4. 【双重验证】如果还是不对，且当前目录确实是 Potato，则强制使用当前工作目录
# 这通常发生在直接运行脚本且工作目录设置正确的情况下
if not os.path.exists(os.path.join(PROJECT_ROOT, "train")) and \
   os.path.exists(os.path.join(os.getcwd(), "train")) and \
   os.path.basename(os.getcwd()) == "Potato":
    PROJECT_ROOT = os.getcwd()
    print("⚠️ [Config Fix] 基于工作目录修正根目录为: " + PROJECT_ROOT)

# ==============================================================================
# 打印调试信息 (运行时可见)
# ==============================================================================
print(f"🔍 [Config Debug] CURRENT_DIR: {CURRENT_DIR}")
print(f"🔍 [Config Debug] PROJECT_ROOT: {PROJECT_ROOT}")

# ==============================================================================
# 路径配置 (基于修正后的 PROJECT_ROOT)，以下是默认路径配置，可以在命令行中指定
# ==============================================================================
PATH_CONFIG = {
    # 模型保存路径: Potato/checkpoints
    "model_save_dir": os.path.join(PROJECT_ROOT, "checkpoints"),
    # 输出图片路径: Potato/output
    "output_dir": os.path.join(PROJECT_ROOT, "output"),
}

# ==============================================================================
# 其他配置
# ==============================================================================
BEST_MODEL_FILENAME = "Potato_Alpha_MVP_best.pth"

# 数据集配置
DATA_CONFIG = {
    "resolution": (64, 64),                                     # 数据集尺寸(宽,高)
    "data_dir": os.path.join(PROJECT_ROOT, "data", "debug"),    # 从根目录\data\debug读取
    "batch_size": 1,                                            # 批次大小，设置成1大致占用4G显存。设置成2大约占用6G显存
    "num_workers": 0,                                           # 数据加载线程数,windows建议设为0
}

# 训练参数
TRAIN_CONFIG = {
    "total_steps": 5000,                                        # 总训练步数
    "learning_rate": 1e-4,                                      # 学习率
    "sample_every": 500,                                        # 采样频率,500步生成一张验证图并保存
    "log_every": 1,                                             # loss在日志中的更新频率
}

# loss函数权重
LOSS_CONFIG = {
    "tv_weight": 0.01,   # TV Loss权重                           # 用于平滑图像，减少噪点，值越大越平滑，但可能会丢失细节
    "grad_weight": 0.05, # Gradient Loss权重                     # 用于保持图像边缘和梯度的真实性，防止模糊
    "edge_weight": 0.2,  # Edge Weighted Loss权重                # 让模型更关注图像边缘区域的重建，提升轮廓清晰度
}

# 采样配置
SAMPLING_CONFIG = {
    "one_step_ratio": 0.3,                                      # 单步生成采样比例，针对t=1,r=0优化，提升一步生成效果
    "boundary_ratio": 0.1,                                      # 边界采样比例，用于增强特定时间步附近的生成质量
}

# 生成和后处理配置
GENERATION_CONFIG = {
    "enable_post_process": True,                                # 是否开启颜色量化
    "quantize_colors": 16,                                      # 默认16色K-means自适应量化，可以在命令行指定
    "inference_steps": 50,                                      # 默认推理步数，可以在命令行指定
}

# ==============================================================================
# 打印配置摘要
# ==============================================================================
def print_config_summary():
    print("=" * 60)
    print("🥔 Potato Alpha.MVP - 配置加载完成")
    print(f"   📂 项目根目录：{PROJECT_ROOT}")
    print(f"   💾 模型将保存至：{PATH_CONFIG['model_save_dir']}")
    print(f"   📄 模型文件名：{BEST_MODEL_FILENAME}")
    print(f"   分辨率：{DATA_CONFIG['resolution']}")
    print(f"   训练步数：{TRAIN_CONFIG['total_steps']}")
    print(f"   Loss 权重：TV={LOSS_CONFIG['tv_weight']}, Grad={LOSS_CONFIG['grad_weight']}, Edge={LOSS_CONFIG['edge_weight']}")
    print(f"   单步采样：{SAMPLING_CONFIG['one_step_ratio']*100:.0f}%")
    print(f"   后处理量化：{'✅ 开启 (' + str(GENERATION_CONFIG['quantize_colors']) + '色)' if GENERATION_CONFIG['enable_post_process'] else '❌ 关闭'}")
    print("=" * 60)