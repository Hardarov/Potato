# 检测UNet参数量脚本
import torch
from model import SimpleUNet

model = SimpleUNet()
total_params = sum(p.numel() for p in model.parameters())
print(f"📊 当前模型参数量：{total_params:,} = {total_params/1e6:.2f}M")