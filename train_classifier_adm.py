import os

# 🚨 防爆显存补丁
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import average_precision_score, accuracy_score

# ==========================================
# 0. 顶级硬件极速引擎启动 (RTX 5090 专供)
# ==========================================
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def main():
    # ==========================================
    # 1. 路径与超参数配置
    # ==========================================
    data_dir = "/root/autodl-tmp/dire_face/face_split"
    ckpt_dir = "/root/autodl-tmp/checkpoints/face"
    os.makedirs(ckpt_dir, exist_ok=True)

    batch_size = 128
    num_workers = 16
    epochs = 40  # 配合早停机制，可以把 Epoch 设大一点，让它自己停
    learning_rate = 1e-4

    # 官方早停参数对齐
    patience = 5  # 容忍多少个 epoch 不提升

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 核心绑定至: {device} ({torch.cuda.get_device_name(0)})")

    # ==========================================
    # 2. 数据增强与加载
    # ==========================================
    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = datasets.ImageFolder(os.path.join(data_dir, 'train'), transform=train_transform)
    val_dataset = datasets.ImageFolder(os.path.join(data_dir, 'val'), transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                              pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    print(f"📦 数据准备就绪 | 训练集: {len(train_dataset)} 张 | 验证集: {len(val_dataset)} 张")

    # ==========================================
    # 3. 构建模型、损失与优化器
    # ==========================================
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model = model.to(device)
    model = torch.compile(model)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    # 🌟 核心修改：对齐官方的学习率调整策略 (ReduceLROnPlateau)
    # 当验证集的 AP 不再上升时，将学习率乘以 0.1 (即下降10倍)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=2)
    scaler = torch.amp.GradScaler("cuda")

    # ==========================================
    # 4. 开启极速训练循环
    # ==========================================
    best_val_ap = 0.0
    epochs_no_improve = 0

    print("\n🔥 融合官方逻辑：训练引擎正式点火！")
    for epoch in range(epochs):
        start_time = time.time()

        # --- [1] 训练阶段 ---
        model.train()
        train_loss = 0.0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device).float().unsqueeze(1)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * inputs.size(0)

        train_loss = train_loss / len(train_dataset)

        # --- [2] 验证阶段 (🌟 核心修改：收集数据计算 AP) ---
        model.eval()
        val_loss = 0.0
        y_true_val, y_pred_val = [], []

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels_gpu = labels.to(device).float().unsqueeze(1)

                with torch.amp.autocast("cuda"):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels_gpu)

                val_loss += loss.item() * inputs.size(0)

                # 收集用于计算 AP 的真实标签和 Sigmoid 概率
                probs = outputs.sigmoid()
                y_pred_val.extend(probs.squeeze(1).cpu().tolist())
                y_true_val.extend(labels.tolist())

        val_loss = val_loss / len(val_dataset)

        # 计算验证集的 AP 和 ACC (默认0.5阈值)
        val_ap = average_precision_score(y_true_val, y_pred_val)
        val_acc = accuracy_score(y_true_val, np.array(y_pred_val) > 0.5)

        epoch_time = time.time() - start_time
        current_lr = optimizer.param_groups[0]['lr']

        # --- [3] 打印战报与官方级早停判断 ---
        print(f"Epoch [{epoch + 1:02d}/{epochs:02d}] | LR: {current_lr:.1e} | ⏱️ {epoch_time:.1f}s")
        print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"  Val AP: {val_ap * 100:.2f}% | Val ACC: {val_acc * 100:.2f}%")

        # 步进调度器，依据 AP 决定是否降低学习率
        scheduler.step(val_ap)

        if val_ap > best_val_ap:
            best_val_ap = val_ap
            epochs_no_improve = 0
            best_model_path = os.path.join(ckpt_dir, 'model_best.pth')
            torch.save({"model": model.state_dict()}, best_model_path)
            print(f"  🌟 发现更强模型！验证集 AP 刷新为 {best_val_ap * 100:.2f}%，已保存！")
        else:
            epochs_no_improve += 1
            print(f"  ⚠️ 模型未提升。早停计数: {epochs_no_improve}/{patience}")

        # 早停触发
        if epochs_no_improve >= patience:
            print(f"\n🛑 触发早停机制！连续 {patience} 个 Epoch 验证集 AP 未提升，训练结束。")
            break

    print(f"\n🎉 训练圆满结束！最终最佳验证集 AP: {best_val_ap * 100:.2f}%")


if __name__ == '__main__':
    main()