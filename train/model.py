# train\model.py
# Day3 最终版：✅ timestep支持 ✅ 跳跃连接修复 ✅ 7.32M参数（实测可用）
# Day4 将验证用DDPM更换为简易版pMF（单时间）
# Day4.5 鉴于简易版pMF圆满成功，因此进而补充为完整版的pMF（双时间）
# Day6 将jvp算法的实现与论文对齐，采用接收浮点型的t和r使时间可导，（由于TimestepEmbedding支持浮点输入，所以只修改了注释）

import torch
import torch.nn as nn
import math
import torch.autograd.functional as F_autograd    #Day4.5 新增，作为JVP辅助函数


# ==================== 核心模块 ====================
class TimestepEmbedding(nn.Module):
    """将整数timestep转换为正弦位置编码向量（无需训练）"""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim  # 嵌入维度（通常128）

    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = t[:, None] * embeddings[None, :]
        return torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)  # [B, dim]


# Day4.5 修改ResnetBlock类：接收(t,r)而非t ==> combined_time 而非单个 t_emb
class ResnetBlock(nn.Module):
    """带timestep条件的残差块（UNet基础单元）"""

    def __init__(self, in_channels, out_channels, time_emb_dim):
        super().__init__()
        # 卷积路径
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_channels)  # 稳定小batch训练
        self.act1 = nn.SiLU()

        # timestep条件注入路径
        self.time_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)  # 投影到通道维度
        )

        # 第二卷积层
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.act2 = nn.SiLU()

        # 残差连接（通道对齐）
        self.residual_conv = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, time_emb):    #Day4.5 现在的time_emb是融合后的双时间嵌入
        h = self.act1(self.norm1(self.conv1(x)))
        # timestep嵌入广播到空间维度：[B,C] → [B,C,1,1] → 加到特征图
        h = h + self.time_proj(time_emb)[:, :, None, None]
        h = self.act2(self.norm2(self.conv2(h)))
        return h + self.residual_conv(x)  # 残差连接防梯度消失


# ==================== 主模型 ====================
class SimpleUNet(nn.Module):
    # """轻量UNet：预测干净图像x_0 (不预测噪声)"""    # Day4 pMF框架，直接预测图像实现单步生图
    """完整pMF模型：双时间输入(t,r)，输出预测的干净图像x_0"""    # Day4.5 填充为完整的pMF
    def __init__(self, channels=3, time_emb_dim=128):
        super().__init__()
        # ---------- 双timestep编码器 ----------
        self.time_mlp = nn.Sequential(
            TimestepEmbedding(time_emb_dim),  # 正弦编码
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim)  # 增强非线性
        )

        # 双时间融合层    Day4.5新增
        self.time_fuse = nn.Sequential(
            nn.Linear(time_emb_dim * 2, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        # ---------- 编码器（下采样路径） ----------
        self.init_conv = nn.Conv2d(channels, 64, 3, padding=1)  # 初始特征提取
        self.enc1 = ResnetBlock(64, 128, time_emb_dim)  # 64x64 → 64x64
        self.down1 = nn.Conv2d(128, 128, 4, stride=2, padding=1)  # 64x64 → 32x32
        self.enc2 = ResnetBlock(128, 256, time_emb_dim)  # 32x32 → 32x32
        self.down2 = nn.Conv2d(256, 256, 4, stride=2, padding=1)  # 32x32 → 16x16

        # ---------- 瓶颈层（最深层特征） ----------
        self.mid1 = ResnetBlock(256, 256, time_emb_dim)  # 16x16
        self.mid2 = ResnetBlock(256, 256, time_emb_dim)  # 16x16

        # ---------- 解码器（上采样路径 + 跳跃连接） ----------
        self.up2 = nn.ConvTranspose2d(256, 256, 4, stride=2, padding=1)  # 16x16 → 32x32
        self.dec2 = ResnetBlock(512, 128, time_emb_dim)  # 拼接enc2输出(256+256=512)
        self.up1 = nn.ConvTranspose2d(128, 128, 4, stride=2, padding=1)  # 32x32 → 64x64
        self.dec1 = ResnetBlock(256, 64, time_emb_dim)  # 拼接enc1输出(128+128=256)

        # ---------- 输出层 ----------
        self.final_norm = nn.GroupNorm(8, 64)
        self.final_act = nn.SiLU()
        self.out_conv = nn.Conv2d(64, channels, 3, padding=1)  # 预测噪声

    def forward(self, x, r, t):
        # """
        # Day4 修改说明
        #     DDPM：输出预测的噪声
        #     pMF：输出预测的干净图像 x_0
        # """
        """
         Day4.5 双时间 pMF 模型
    输入：
        x: [B, C, H, W] 噪声图像（值范围任意）
        r: [B] 浮点数，起始时间，范围 0~1（生成时固定为 0）
        t: [B] 浮点数，当前时间，范围 0~1（生成时固定为 1）
    输出：
        x_pred: [B, C, H, W] 预测的干净图像，值域 [-1,1]
    注意：r 和 t 是浮点数，直接传入即可，无需乘以 1000 或转为整数。
        """
        # 因为 TimestepEmbedding 支持浮点输入，所以 r, t 直接传入没问题
        # 1. 分别嵌入r和t
        r_emb = self.time_mlp(r)  # [B, time_emb_dim]  现在是float
        t_emb = self.time_mlp(t)  # [B, time_emb_dim]  现在是float

        # 融合双timestep嵌入
        combined_time = self.time_fuse(torch.cat([r_emb,t_emb],dim=1))  #关键融合

        # 2. 编码器（保存下采样前特征用于跳跃连接！）
        h0 = self.init_conv(x)  # [B,64,64,64]
        h1 = self.enc1(h0, combined_time)  # [B,128,64,64] ← 保存
        h1_down = self.down1(h1)  # [B,128,32,32]
        h2 = self.enc2(h1_down, combined_time)  # [B,256,32,32] ← 保存
        h2_down = self.down2(h2)  # [B,256,16,16]

        # 3. 瓶颈层（最深层特征处理）
        h = self.mid1(h2_down, combined_time)  # [B,256,16,16]
        h = self.mid2(h, combined_time)  # [B,256,16,16]

        # 4. 解码器（拼接编码器保存的特征！）
        h = self.up2(h)  # [B,256,32,32]
        h = torch.cat([h, h2], dim=1)  # 跳跃连接：融合浅层细节
        h = self.dec2(h, combined_time)  # [B,128,32,32]

        h = self.up1(h)  # [B,128,64,64]
        h = torch.cat([h, h1], dim=1)  # 跳跃连接：融合更浅层细节
        h = self.dec1(h, combined_time)  # [B,64,64,64]

        # 5. 输出层 (Day4 去掉可能限制范围的激活函数，直接输出预测的干净图像)
        # return self.out_conv(self.final_act(self.final_norm(h)))
        # 移除 final_act 使输出范围不受限（MSE损失自动规范范围）
        return torch.tanh(self.out_conv(self.final_norm(h)))  # 输出限制在 [-1,1]



# ==================== 辅助函数 ====================
def count_parameters(model):
    """计算模型可训练参数总量（用于验证）"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)