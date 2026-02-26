# train\train.py
#验证级训练脚本，仅仅为了跑通流程
#Day 3 尝试了500步训练(DDPM全流程)
#Day 4 更换为简易版的pMF框架，只采用单时间
#Day 4.5 简易版pMF圆满成功，补充为完整双时间版本，potato正式诞生
#Day 5 开始调试修改逻辑
#Day 5+ 根据D老师建议修正核心错误 (✅ 标记处)
#Day 6 增加了多步积分算法，解决了像素硬对齐问题
#Day 7 完善了Loss函数，选用TV Loss + Gradient Loss结合的方式，没有采用LPIPS

# 🥔 Potato Project - 主训练脚本 (Alpha MVP Final)
# Day 1-7 开发记录见项目文档

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from model import SimpleUNet
from dataset import get_dataloader
from tqdm import tqdm
import os
import torch.autograd as autograd
from PIL import Image
from torch.autograd.functional import jvp
import numpy as np
import config               # 读取配置
from sklearn.cluster import KMeans      # 采用后处理


# ==============================================================================
# Day 7: 内联最小干预量化函数 (源自 tools/postprocess_adapter.py)
# 仅保留核心 K-Means 量化逻辑，去除平滑和滤波，确保边缘锐利
# ==============================================================================

def minimal_quantize(img_np, num_colors=16):
    """
    最小干预量化：仅自适应颜色量化 (K-Means)
    不触碰像素空间位置，绝对保护边缘和细节
    """
    if num_colors is None or num_colors >= 256:
        return img_np

    h, w, _ = img_np.shape
    pixels = img_np.reshape(-1, 3)

    # K-Means 聚类
    kmeans = KMeans(n_clusters=num_colors, random_state=42, n_init=10, max_iter=100)
    kmeans.fit(pixels)

    # 替换为聚类中心
    centers = kmeans.cluster_centers_.astype(np.uint8)
    labels = kmeans.labels_
    quantized = centers[labels].reshape(h, w, 3)

    return quantized


# ==============================================================================
# Day 3-4: 采样逻辑 (pMF 双时间架构)
# ==============================================================================

def sample_t_r(batch_size, device, one_step_ratio=0.3):
    """
    三模式混合采样策略 (Day 7 更新)
    ─────────────────────────────────
    • 30% 单步生成专用 (r=0, t=1)     → 优化 1-NFE 质量
    • 10% 边界监督 (r=t 或 r=0)       → 学习速度场一致性
    • 60% 均匀分布 (0≤r<t≤1)         → 学习完整流轨迹
    """
    r = torch.empty(batch_size, device=device)
    t = torch.empty(batch_size, device=device)

    for i in range(batch_size):
        mode = torch.rand(1).item()

        if mode < one_step_ratio:  # 30%: 单步生成专用
            r[i] = 0.0
            t[i] = 1.0

        elif mode < one_step_ratio + 0.1:  # 10%: 边界监督
            if torch.rand(1).item() < 0.5:
                t_val = torch.rand(1, device=device)
                r[i] = t_val  # r = t 情况
                t[i] = t_val
            else:
                r[i] = 0.0  # r = 0 情况
                t[i] = torch.rand(1, device=device)

        else:  # 60%: 均匀分布
            t_val = torch.rand(1, device=device)
            r[i] = torch.rand(1, device=device) * t_val  # 保证 r ≤ t
            t[i] = t_val

    # 数值安全
    r = r.clamp(min=0.0, max=1.0)
    t = t.clamp(min=1e-5, max=1.0)
    return r, t


# ==============================================================================
# Day 7: 正则化损失函数
# ==============================================================================

def total_variation_loss(x, beta=0.01):
    """
    Total Variation (TV) Loss
    抑制高频噪声，使色块内部颜色更一致
    """
    h_diff = x[:, :, :, :-1] - x[:, :, :, 1:]
    v_diff = x[:, :, :-1, :] - x[:, :, 1:, :]
    tv_h = torch.mean(torch.abs(h_diff))
    tv_v = torch.mean(torch.abs(v_diff))
    return beta * (tv_h + tv_v)


def gradient_consistency_loss(x_pred, x_gt, weight=0.05):
    """
    Gradient Consistency Loss (Edge-Aware)
    强制生成图的边缘结构与真值对齐，防止 TV Loss 过度平滑
    """
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                           dtype=x_pred.dtype, device=x_pred.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                           dtype=x_pred.dtype, device=x_pred.device).view(1, 1, 3, 3)

    sobel_x = sobel_x.repeat(3, 1, 1, 1)
    sobel_y = sobel_y.repeat(3, 1, 1, 1)

    grad_pred_x = F.conv2d(x_pred, sobel_x, padding=1, groups=3)
    grad_pred_y = F.conv2d(x_pred, sobel_y, padding=1, groups=3)
    grad_gt_x = F.conv2d(x_gt, sobel_x, padding=1, groups=3)
    grad_gt_y = F.conv2d(x_gt, sobel_y, padding=1, groups=3)

    loss_x = F.mse_loss(grad_pred_x, grad_gt_x)
    loss_y = F.mse_loss(grad_pred_y, grad_gt_y)

    return weight * (loss_x + loss_y)


# ==============================================================================
# Day 7: 边界加权 Loss (精准优化颜色边界)
# ==============================================================================

def edge_weighted_loss(x_pred, x_gt, weight=0.2):
    """
    边界加权 Loss：颜色边界处的误差权重更高
    强制模型学习锐利的颜色边界，解决边界发淡问题
    """
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                           dtype=x_pred.dtype, device=x_pred.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                           dtype=x_pred.dtype, device=x_pred.device).view(1, 1, 3, 3)
    sobel_x = sobel_x.repeat(3, 1, 1, 1)
    sobel_y = sobel_y.repeat(3, 1, 1, 1)

    edge_gt_x = F.conv2d(x_gt, sobel_x, padding=1, groups=3)
    edge_gt_y = F.conv2d(x_gt, sobel_y, padding=1, groups=3)
    edge_magnitude = torch.sqrt(edge_gt_x ** 2 + edge_gt_y ** 2 + 1e-8)

    # 归一化边缘权重 (0-1)
    edge_weight_map = edge_magnitude / (edge_magnitude.max() + 1e-8)

    # 基础 MSE Loss
    mse = (x_pred - x_gt) ** 2

    # 边界处权重更高
    weighted_mse = mse * (1 + weight * edge_weight_map)

    return weighted_mse.mean()


# ==============================================================================
# 主训练循环
# ==============================================================================

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"💻 使用设备：{device}")

    # ✅ 加载配置
    config.print_config_summary()

    # ===== 1.加载数据集 =====
    dataloader = get_dataloader(
        config.DATA_CONFIG["data_dir"],
        batch_size=config.DATA_CONFIG["batch_size"]
    )
    print(f"📚 训练集：{len(dataloader.dataset)}张图，每批{dataloader.batch_size}张")

    # ===== 2.初始化模型和优化器 =====
    model = SimpleUNet(channels=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.TRAIN_CONFIG["learning_rate"])

    print("🔧 初始化完整版 pMF 模型（双时间架构）")
    print("⏱️ 开始第一次训练 step...")

    # ===== 3.训练配置 =====
    total_steps = config.TRAIN_CONFIG["total_steps"]
    print(f"🚀 开始训练！共{total_steps}步")

    # 创建保存目录
    os.makedirs("outputs_PMF", exist_ok=True)

    # ===== 4.训练循环 =====
    model.train()
    tqdm._instances.clear()
    print()
    pbar = tqdm(
        range(total_steps),
        bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}',
        leave=True,
        dynamic_ncols=True
    )

    # 追踪最佳 Loss
    best_loss = float('inf')
    best_step = 0

    for step in pbar:
        try:
            batch = next(iter(dataloader))
        except StopIteration:
            dataloader = get_dataloader(config.DATA_CONFIG["data_dir"], batch_size=config.DATA_CONFIG["batch_size"])
            batch = next(iter(dataloader))

        x_clean = batch.to(device)
        noise = torch.randn_like(x_clean)

        # === pMF：双时间采样 ===
        r, t = sample_t_r(x_clean.shape[0], device, one_step_ratio=config.SAMPLING_CONFIG["one_step_ratio"])

        # === 线性插值 ===
        z_t = (1 - t.view(-1, 1, 1, 1)) * x_clean + t.view(-1, 1, 1, 1) * noise

        """ pMF 的算法实现 """

        # === 真实目标速度 v_target ===
        v_target = noise - x_clean

        # === 使 t 成为可导叶子节点 ===
        t = t.detach().requires_grad_(True)

        def compute_u(t_tensor):
            t_view = t_tensor.view(-1, 1, 1, 1)
            z_t_cur = (1 - t_view) * x_clean + t_view * noise
            x_pred = model(z_t_cur, r, t_tensor)
            u = (z_t_cur - x_pred) / (t_view + 1e-5)
            return u

        u_val = compute_u(t)
        tangent = torch.ones_like(t)
        _, dudt = jvp(compute_u, (t,), (tangent,))
        V_pred = u_val + (t - r).view(-1, 1, 1, 1) * dudt.detach()

        # === 基础损失 (Flow Matching Loss) ===
        loss_fm = F.mse_loss(V_pred, v_target)

        # ==============================================================================
        # Day 7: 正则化损失 (使用 config 配置权重)
        # ==============================================================================

        # 反推 x_pred 用于正则化 Loss
        with torch.no_grad():
            t_view = t.view(-1, 1, 1, 1) + 1e-5
            x_pred_current = z_t - u_val * t_view

        # 1. TV Loss
        loss_tv = total_variation_loss(x_pred_current, beta=config.LOSS_CONFIG["tv_weight"])

        # 2. Gradient Loss
        loss_grad = gradient_consistency_loss(x_pred_current, x_clean, weight=config.LOSS_CONFIG["grad_weight"])

        # 3. 边界加权 Loss (Day 7 新增)
        loss_edge = edge_weighted_loss(x_pred_current, x_clean, weight=config.LOSS_CONFIG["edge_weight"])

        # 4. 计算总损失
        total_loss = loss_fm + loss_tv + loss_grad + loss_edge

        # ————数值检查————
        if torch.isnan(total_loss).any() or torch.isinf(total_loss).any():
            print(f"⚠️ 检测到无效 loss (step={step})，跳过此 batch")
            continue
        if any(torch.isnan(p).any() for p in model.parameters()):
            print(f"⚠️ 检测到 NaN 参数 (step={step})，终止训练")
            break

        # 反向传播
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        # 静默保存最佳模型
        # 逻辑：如果当前 loss 小于历史最佳，则覆盖保存文件。
        is_new_best = False
        if total_loss.item() < best_loss:
            best_loss = total_loss.item()
            best_step = step
            is_new_best = True

        best_model_path = os.path.join(
            config.PATH_CONFIG["model_save_dir"],
            config.BEST_MODEL_FILENAME
        )
        torch.save(model.state_dict(), best_model_path)   # 静默保存模型

        # 只在log_every步时更新进度条显示
        if step % config.TRAIN_CONFIG["log_every"] == 0 or step == total_steps - 1:

            postfix_info = {
                "loss": f"{total_loss.item():.4f}",
                "best": f"{best_loss:.4f}(s{best_step})",
                "fm": f"{loss_fm.item():.4f}",
                "tv": f"{loss_tv.item():.4f}",
                "grad": f"{loss_grad.item():.4f}",
                "edge": f"{loss_edge.item():.4f}",
            }

            #  如果本轮更新了最佳模型，在进度条显示 ✔

            if is_new_best:
                postfix_info["saved"] = "✔"
            else:
                postfix_info["saved"] = "-"

            pbar.set_postfix(postfix_info)

        # ===== 5. 生成验证（每 sample_every 步） =====
        if step % config.TRAIN_CONFIG["sample_every"] == 0 or step == total_steps - 1:
            model.eval()
            with torch.no_grad():
                batch_size_gen = 1

                # ==================== 1. 一步生成（核心方案） ====================
                r_gen = torch.tensor([0.0], device=device)
                t_gen = torch.tensor([1.0], device=device)
                z_noisy = torch.randn(batch_size_gen, 3, 64, 64, device=device)

                x_pred_one = model(z_noisy, r_gen, t_gen)

                # --- 保存一步生成结果 ---
                def save_result(x_tensor, suffix):
                    img_np = (x_tensor[0].cpu().permute(1, 2, 0).numpy() * 0.5 + 0.5)
                    img_np = np.clip(img_np, 0, 1)
                    img_np = (img_np * 255).astype('uint8')

                    filename_base = f"outputs_PMF/step_{step}_{suffix}"

                    # ✅ 根据配置决定是否量化
                    if config.GENERATION_CONFIG["enable_post_process"]:
                        q_colors = config.GENERATION_CONFIG["quantize_colors"]
                        img_processed = minimal_quantize(img_np, num_colors=q_colors)
                        save_path = f"{filename_base}_q{q_colors}.png"
                        Image.fromarray(img_processed).save(save_path)
                    else:
                        save_path = f"{filename_base}_cont.png"
                        Image.fromarray(img_np).save(save_path)

                    if step % config.TRAIN_CONFIG["log_every"] == 0 or step == total_steps - 1:
                        print(f"\n📸 验证图已保存：{save_path}")

                # 保存 1 步图
                save_result(x_pred_one, "one")

                # ==================== 2. 多步 ODE 积分（仅验证使用） ====================
                # ⚠️ 默认注释：生产环境仅使用 1 步生成，解注释之后默认50步积分
                # 如需对比效果，请自行解注释


                # num_steps = config.GENERATION_CONFIG["inference_steps"]
                # x_t = torch.randn(batch_size_gen, 3, 64, 64, device=device)
                # ts = torch.linspace(1.0, 0.0, num_steps + 1, device=device)
                #
                # for i in range(num_steps):
                #     t_curr = ts[i]
                #     t_next = ts[i + 1]
                #     t_tensor = t_curr.expand(batch_size_gen)
                #     r_tensor = t_tensor.clone()
                #
                #     x_pred = model(x_t, r_tensor, t_tensor)
                #     t_safe = t_curr.view(-1, 1, 1, 1) + 1e-5
                #     v_pred = (x_t - x_pred) / t_safe
                #     x_t = x_t + v_pred * (t_next - t_curr)
                #
                # x_pred_multi = x_t
                # save_result(x_pred_multi, "multi")


            model.train()

    # ===== 6.保存最佳模型 =====
    print("✔ 训练完成！")
    print(f"🏆 最终最佳模型 Loss: {best_loss:.4f} (出现在 Step {best_step})")
    print(f"📂 模型已静默保存至：{os.path.join(config.PATH_CONFIG['model_save_dir'], config.BEST_MODEL_FILENAME)}")


if __name__ == "__main__":
    main()