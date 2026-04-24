import os
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# 学术级评估与可视化库
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, \
    confusion_matrix


# ==========================================
# 0. 顶会严谨性：全局随机种子锁定
# ==========================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


# ==========================================
# 1. 极速特征提取器
# ==========================================
def get_features_and_labels(model, dataloader, device):
    features, labels = [], []
    model.eval()
    total_batches = len(dataloader)

    with torch.no_grad():
        for i, (images, targets) in enumerate(dataloader):
            images = images.to(device)
            with torch.amp.autocast("cuda"):
                out = model(images)
            features.append(out.cpu().float().numpy())
            labels.append(targets.numpy())

            if (i + 1) % 10 == 0 or (i + 1) == total_batches:
                print(f"   ⏳ 特征提取进度: [{i + 1}/{total_batches} Batch]")

    return np.vstack(features), np.concatenate(labels)


def main():
    set_seed(42)  # 锁定全局种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 路径配置
    ckpt_path = '/root/autodl-tmp/checkpoints/face/model_best.pth'
    dataset_dir = '/root/autodl-tmp/test/face/test2/test_faces_matrix/advisor_dataset'
    output_dir = '/root/autodl-tmp/results/face/test2/paper_plots'
    os.makedirs(output_dir, exist_ok=True)

    print(f"🚀 学术级 SVM 诊断引擎启动，绑定至: {device}")

    # ==========================================
    # 2. 模型加载与特征剥离
    # ==========================================
    print("🧠 正在加载 ResNet-50 并切换为特征提取模式...")
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint

    clean_state_dict = {}
    for k, v in state_dict.items():
        name = k[10:] if k.startswith('_orig_mod.') else k
        clean_state_dict[name] = v

    model.load_state_dict(clean_state_dict)
    model.fc = nn.Identity()
    model = model.to(device)

    # ==========================================
    # 3. 数据集加载与特征提取
    # ==========================================
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = datasets.ImageFolder(dataset_dir, transform=test_transform)
    dataloader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=8)

    print(f"🗂️ 类别映射: {dataset.class_to_idx}")
    print("🔍 穿透网络提取全量底层特征...")
    features, labels = get_features_and_labels(model, dataloader, device)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    # ==========================================
    # 4. 学术级交叉验证与指标收集
    # ==========================================
    print("\n📏 正在对特征进行 StandardScaler 标准化...")
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    # 这里我们选用表现最好的 Linear 核进行深度剖析
    print("⚙️ 正在使用 [LINEAR] 核函数进行 5 折交叉验证...")
    # probability=True 是为了计算 ROC-AUC
    svm_model = SVC(kernel='linear', random_state=42, class_weight='balanced', probability=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    all_y_true, all_y_pred, all_y_prob = [], [], []
    fold_metrics = {'acc': [], 'prec': [], 'rec': [], 'f1': [], 'auc': []}

    for fold, (train_idx, test_idx) in enumerate(cv.split(features_scaled, labels)):
        X_train, X_test = features_scaled[train_idx], features_scaled[test_idx]
        y_train, y_test = labels[train_idx], labels[test_idx]

        svm_model.fit(X_train, y_train)
        y_pred = svm_model.predict(X_test)
        y_prob = svm_model.predict_proba(X_test)[:, 1]

        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
        all_y_prob.extend(y_prob)

        fold_metrics['acc'].append(accuracy_score(y_test, y_pred) * 100)
        fold_metrics['prec'].append(precision_score(y_test, y_pred, zero_division=0) * 100)
        fold_metrics['rec'].append(recall_score(y_test, y_pred, zero_division=0) * 100)
        fold_metrics['f1'].append(f1_score(y_test, y_pred, zero_division=0) * 100)
        fold_metrics['auc'].append(roc_auc_score(y_test, y_prob) * 100)

    # ==========================================
    # 5. 输出论文战报 (Mean ± Std)
    # ==========================================
    print("\n" + "=" * 50)
    print("🏆 论文专用战报输出 (5-Fold Cross Validation)")
    print("=" * 50)
    for metric_name, values in fold_metrics.items():
        mean_val = np.mean(values)
        std_val = np.std(values)
        print(f"   - {metric_name.upper():<10}: {mean_val:.2f} ± {std_val:.2f}%")

    # ==========================================
    # 6. 生成论文级高清矢量图 (PDF)
    # ==========================================
    print("\n🎨 正在绘制论文级矢量图表...")

    # 6.1 绘制混淆矩阵
    cm = confusion_matrix(all_y_true, all_y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', annot_kws={"size": 14},
                xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
    plt.title('Confusion Matrix (SVM Linear)', fontsize=16)
    plt.ylabel('True Label', fontsize=14)
    plt.xlabel('Predicted Label', fontsize=14)
    plt.tight_layout()
    cm_path = os.path.join(output_dir, 'confusion_matrix_svm.pdf')
    plt.savefig(cm_path, format='pdf', dpi=300)
    plt.close()

    # 6.2 绘制 ROC 曲线
    fpr, tpr, _ = roc_curve(all_y_true, all_y_prob)
    overall_auc = roc_auc_score(all_y_true, all_y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='#d62728', lw=2, label=f'SVM Linear (AUC = {overall_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
    plt.xlim([-0.01, 1.0])
    plt.ylim([0.0, 1.01])
    plt.xlabel('False Positive Rate', fontsize=14)
    plt.ylabel('True Positive Rate', fontsize=14)
    plt.title('Receiver Operating Characteristic', fontsize=16)
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    roc_path = os.path.join(output_dir, 'roc_curve_svm.pdf')
    plt.savefig(roc_path, format='pdf', dpi=300)
    plt.close()

    print(f"✅ 学术矢量图表已导出至: {output_dir}")
    print("   - confusion_matrix_svm.pdf (可直接插入 LaTeX)")
    print("   - roc_curve_svm.pdf (可直接插入 LaTeX)")


if __name__ == '__main__':
    main()