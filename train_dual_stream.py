import torch
import torch.nn as nn
# 因为脚本就建在当前目录，所以可以直接无视有没有 install，直接 import
import torchreid 
from ev_dataset import EvReID_DualStream_Dataset
from torch.utils.data import DataLoader
import os

# Mac MPS 加速
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"==============\n 当前计算后端: {device}\n==============")

class DualStreamOSNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # 保留你的设定，创建 3 个分类头
        self.rgb_branch = torchreid.models.build_model(
            name="osnet_x1_0", num_classes=num_classes, loss="triplet", pretrained=True)
        self.event_branch = torchreid.models.build_model(
            name="osnet_x1_0", num_classes=num_classes, loss="triplet", pretrained=True)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, img_rgb, img_event):
        if self.training:
            # 捡回单分支的 logits
            logits_rgb, feat_rgb = self.rgb_branch(img_rgb)
            logits_event, feat_event = self.event_branch(img_event)
            
            final_feat = feat_rgb + feat_event 
            logits_fused = self.classifier(final_feat)
            
            # 返回所有结果，在外面算 Loss 时：
            # Total_Loss = Loss(fused) + 0.5*Loss(rgb) + 0.5*Loss(event)
            return final_feat, logits_fused, logits_rgb, logits_event
        else:
            feat_rgb = self.rgb_branch(img_rgb)
            feat_event = self.event_branch(img_event)
            return feat_rgb + feat_event

# ----------------- 替换为 Dummy 路径 -----------------
current_dir = os.getcwd()
RGB_TRAIN_DIR = os.path.join(current_dir, "dummy_evreid", "rgb", "train")
EVENT_TRAIN_DIR = os.path.join(current_dir, "dummy_evreid", "event", "train")
# ---------------------------------------------------

print("正在解析数据集...")
dataset = EvReID_DualStream_Dataset(RGB_TRAIN_DIR, EVENT_TRAIN_DIR)
num_classes = len(dataset.valid_pids) 

# dataloader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0)
# batch_size 建议设为 32 或 64 (视显存而定)
# num_workers 建议设为 4 或 8 (加快图片读取速度)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4)

model = DualStreamOSNet(num_classes=num_classes).to(device)
optimizer = torchreid.optim.build_optimizer(model, optim="adam", lr=0.0003)
criterion_id = nn.CrossEntropyLoss()


print("开始正式训练 (Training) ...")

# 1. 设定训练参数
MAX_EPOCHS = 60
SAVE_DIR = "./checkpoints"          # 模型权重的保存文件夹
os.makedirs(SAVE_DIR, exist_ok=True) # 如果文件夹不存在会自动创建

for epoch in range(MAX_EPOCHS):
    model.train()                   # 确保模型处于训练模式
    epoch_total_loss = 0.0          # 用于累计当前 epoch 的所有 Loss
    
    # 遍历当前 epoch 的所有 batch
    for batch_idx, (imgs_rgb, imgs_event, labels, camids) in enumerate(dataloader):
        imgs_rgb, imgs_event, labels = imgs_rgb.to(device), imgs_event.to(device), labels.to(device)
        
        # 前向传播
        final_feat, logits_fused, logits_rgb, logits_event = model(imgs_rgb, imgs_event)
        
        # 计算各种 Loss
        loss_fused = criterion_id(logits_fused, labels)
        loss_rgb = criterion_id(logits_rgb, labels)
        loss_event = criterion_id(logits_event, labels)
        
        # 严谨的总 Loss
        total_loss = loss_fused + 0.5 * loss_rgb + 0.5 * loss_event
        
        # 反向传播 & 参数更新
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        # 累计 Loss
        epoch_total_loss += total_loss.item()
        
        # 2. 控制打印频率：每 50 个 Batch 打印一次状态 (防止把服务器日志挤爆)
        # 如果你的总 batch 数很少，可以把 50 改成 10 甚至 1
        if (batch_idx + 1) % 50 == 0:
            print(f"Epoch [{epoch+1}/{MAX_EPOCHS}] | Batch [{batch_idx+1}/{len(dataloader)}] | "
                  f"Total Loss: {total_loss.item():.4f} "
                  f"(Fused: {loss_fused.item():.4f}, RGB: {loss_rgb.item():.4f}, Event: {loss_event.item():.4f})")
            
        # 注意：这里已经删除了测试用的 break！代码会一直跑完所有数据！

    # 3. Epoch 结算：计算并打印本轮平均 Loss
    avg_loss = epoch_total_loss / len(dataloader)
    print(f"==> Epoch {epoch+1} 结束 | 平均 Total Loss: {avg_loss:.4f}\n")
    
    # 4. 定期保存模型权重 (策略：每 10 个 Epoch 保存一次，以及最后一天保存)
    if (epoch + 1) % 10 == 0 or (epoch + 1) == MAX_EPOCHS:
        save_path = os.path.join(SAVE_DIR, f"osnet_dual_stream_epoch{epoch+1}.pth")
        torch.save(model.state_dict(), save_path)
        print(f"[*] 模型已保存至: {save_path}\n")

print("训练全部完成！")