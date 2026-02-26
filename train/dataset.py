# 简易版批量数据集
# train\dataset.py

import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from pathlib import Path

class PixelArtDataset(Dataset):
    def __init__(self,root_dir):
        self.root_dir = Path(root_dir)
        self.img_paths = sorted([
            p for p in self.root_dir.rglob("*")
            if p.suffix.lower() in ['.png','.jpg','.jpeg']
        ])
        #Day3 新增 transform(确保归一化)
        self.transform = transforms.Compose([
            transforms.Resize((64,64)),
            transforms.ToTensor(), #自动/255
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # [0,1] → [-1,1]
        ])
        print(f"📂 找到{len(self.img_paths)}张图像")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        img = Image.open(img_path).convert('RGB')
        img_tensor = self.transform(img) #用transform进行resize和归一化
        return img_tensor
    #======= Day3 新增：便捷加载函数(Day 3必需)=======
def get_dataloader(root_dir, batch_size=2,shuffle=True):
     dataset = PixelArtDataset(root_dir)
     #  检验代码
     sample_batch = next(iter(DataLoader(dataset, batch_size=1, shuffle=True)))
     print(f"🔍 数据验证: 范围 [{sample_batch.min().item():.2f}, {sample_batch.max().item():.2f}]")
     assert -1.0 <= sample_batch.min() <= -0.9, "数据最小值应在 -1.0 附近"
     assert 0.9 <= sample_batch.max() <= 1.0, "数据最大值应在 1.0 附近"
     print("✅ 数据预处理验证通过！范围 [-1,1]")
     #  验证结束
     return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )