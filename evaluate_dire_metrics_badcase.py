import os
import csv
import shutil
import argparse
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, average_precision_score, precision_score, recall_score, f1_score
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader


def main():
    # ==========================================
    # 1. 路径与多数据集配置 (全套 Metrics + Bad Case 挖掘版)
    # ==========================================
    parser = argparse.ArgumentParser(description="DIRE 跨域批量评估 (固定0.5阈值 + 挖掘Bad Case)")

    parser.add_argument('--test_root', type=str, default='/root/autodl-tmp/test/face/test2/test_faces_matrix',
                        help='测试矩阵总目录')
    parser.add_argument('--datasets', nargs='+', default=['midjourney', 'dalle2', 'sdv2', 'if', 'advisor_dataset'],
                        help='测试集列表')
    parser.add_argument('--ckpt', type=str, default='/root/autodl-tmp/checkpoints/face/model_best.pth',
                        help='模型权重路径')

    # 结果与 Bad Case 保存目录
    parser.add_argument('--results_dir', type=str, default='/root/autodl-tmp/results/face/test2',
                        help='CSV战报保存目录')
    parser.add_argument('--badcase_dir', type=str, default='/root/autodl-tmp/results/face/test2/bad_cases',
                        help='失败案例保存根目录')

    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 漏洞扫描引擎已绑定至: {device} | 准备进行全维度体检...\n")

    # ==========================================
    # 2. 唤醒 ResNet-50
    # ==========================================
    if not os.path.exists(args.ckpt):
        print(f"❌ 错误：找不到权重文件 {args.ckpt}")
        return

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)

    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint

    clean_state_dict = {}
    for k, v in state_dict.items():
        name = k[10:] if k.startswith('_orig_mod.') else k
        clean_state_dict[name] = v

    model.load_state_dict(clean_state_dict)
    model = model.to(device)
    model.eval()

    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    rows = []

    # ==========================================
    # 3. 开启跨域批量循环测试
    # ==========================================
    for i, dataset_name in enumerate(args.datasets):
        data_dir = os.path.join(args.test_root, dataset_name)
        print("=" * 70)
        print(f"▶️  正在体检数据集 [{i + 1}/{len(args.datasets)}]: {dataset_name} (Fixed Threshold: 0.5)")
        print("=" * 70)

        if not os.path.exists(data_dir):
            print(f"  ⚠️ 跳过该数据集。\n")
            continue

        test_dataset = datasets.ImageFolder(root=data_dir, transform=test_transform)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers, pin_memory=True)

        # 🌟 核心技巧：记录图片物理路径，以便后续拷出 Bad Case
        image_paths = [s[0] for s in test_dataset.samples]

        y_true, y_pred = [], []

        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                with torch.amp.autocast("cuda"):
                    outputs = model(images).sigmoid()
                y_pred.extend(outputs.squeeze(1).cpu().tolist())
                y_true.extend(labels.tolist())

        if len(y_true) == 0:
            continue

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        # ==========================================
        # 4. 计算全维度 Metrics
        # ==========================================
        fixed_threshold = 0.5
        y_pred_fixed = (y_pred > fixed_threshold).astype(int)

        # 基础指标
        ap = average_precision_score(y_true, y_pred)
        acc = accuracy_score(y_true, y_pred_fixed)

        # 导师要求的核心指标
        precision = precision_score(y_true, y_pred_fixed, zero_division=0)
        recall = recall_score(y_true, y_pred_fixed, zero_division=0)
        f1 = f1_score(y_true, y_pred_fixed, zero_division=0)

        real_mask = (y_true == 0)
        fake_mask = (y_true == 1)
        r_acc = accuracy_score(y_true[real_mask], y_pred_fixed[real_mask]) if real_mask.any() else 0.0
        f_acc = accuracy_score(y_true[fake_mask], y_pred_fixed[fake_mask]) if fake_mask.any() else 0.0

        print(f"  ⭐ ACC (准确率)  : {acc * 100:.2f}%")
        print(f"  ⭐ Precision(查准): {precision * 100:.2f}%  <-- (抓的人里有多少是真假图)")
        print(f"  ⭐ Recall (查全/召回): {recall * 100:.2f}%  <-- (真假图一共被抓了多少)")
        print(f"  ⭐ F1-Score (综合): {f1 * 100:.2f}%")
        print(f"  ⭐ AP (平均精度)  : {ap * 100:.2f}%\n")

        # ==========================================
        # 5. 自动挖掘并保存 Failure Cases (致命逻辑)
        # ==========================================
        # 找出冤假错案 (FP) 和漏网之鱼 (FN) 的索引
        fp_indices = np.where((y_true == 0) & (y_pred_fixed == 1))[0]
        fn_indices = np.where((y_true == 1) & (y_pred_fixed == 0))[0]

        print(f"  🚨 发现 {len(fp_indices)} 例 False Positive (真图被冤枉成假图)")
        print(f"  🚨 发现 {len(fn_indices)} 例 False Negative (假图成功逃脱法网)")

        # 为当前数据集创建 Bad Case 专属文件夹
        ds_badcase_dir = os.path.join(args.badcase_dir, dataset_name)
        fp_dir = os.path.join(ds_badcase_dir, 'FP_真图被误判为假图')
        fn_dir = os.path.join(ds_badcase_dir, 'FN_假图成功逃脱法网')
        os.makedirs(fp_dir, exist_ok=True)
        os.makedirs(fn_dir, exist_ok=True)

        # 导出 FP (错杀的真图)
        for idx in fp_indices:
            src_path = image_paths[idx]
            score = y_pred[idx]
            filename = os.path.basename(src_path)
            # 🌟 名字里写上模型打出的分数，方便你肉眼分析！
            dst_path = os.path.join(fp_dir, f"score_{score:.4f}_{filename}")
            shutil.copy2(src_path, dst_path)

        # 导出 FN (漏杀的假图)
        for idx in fn_indices:
            src_path = image_paths[idx]
            score = y_pred[idx]
            filename = os.path.basename(src_path)
            dst_path = os.path.join(fn_dir, f"score_{score:.4f}_{filename}")
            shutil.copy2(src_path, dst_path)

        # 收集表头与数据
        if len(rows) == 0:
            rows.append(["Dataset", "Threshold", "ACC", "Precision", "Recall", "F1_Score", "AP", "R_ACC", "F_ACC"])
        rows.append(
            [dataset_name, fixed_threshold, f"{acc:.5f}", f"{precision:.5f}", f"{recall:.5f}", f"{f1:.5f}", f"{ap:.5f}",
             f"{r_acc:.5f}", f"{f_acc:.5f}"])

    # ==========================================
    # 6. 生成对比汇总报告 CSV
    # ==========================================
    if len(rows) > 0:
        os.makedirs(args.results_dir, exist_ok=True)
        csv_path = os.path.join(args.results_dir, f"eval_summary_metrics_badcase.csv")

        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        print("=" * 70)
        print(f"📊 体检完毕！全维度 Metric 数据已导出至:\n   {csv_path}")
        print(f"📁 所有的 Bad Case 图像已安全提取并分类存放在:\n   {args.badcase_dir}")
        print("=" * 70)


if __name__ == '__main__':
    main()