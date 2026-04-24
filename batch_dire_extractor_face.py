import os
import sys
import time
from datetime import timedelta
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

# 🚨 【极其核心】：确保能顺利 import guided_diffusion
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from guided_diffusion.script_util import create_model_and_diffusion, model_and_diffusion_defaults

# ==========================================
# 0. 顶级硬件极速引擎启动
# ==========================================
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


class FaceImageDataset(Dataset):
    def __init__(self, file_paths):
        self.file_paths = file_paths

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img_path = self.file_paths[idx]
        img = Image.open(img_path).convert("RGB")

        # 严谨的缩放与裁剪 (对齐 256x256)
        w, h = img.size
        target_size = 256
        scale = target_size / min(w, h)
        new_w, new_h = round(w * scale), round(h * scale)
        img = img.resize((new_w, new_h), Image.BICUBIC)

        arr = np.array(img)
        crop_y = (arr.shape[0] - target_size) // 2
        crop_x = (arr.shape[1] - target_size) // 2
        arr = arr[crop_y: crop_y + target_size, crop_x: crop_x + target_size]

        # 归一化到 [-1, 1] 供 ADM 吸收
        arr = arr.astype(np.float32) / 127.5 - 1.0
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).to(torch.float32)

        return tensor, os.path.basename(img_path)


@torch.no_grad()
def process_batch_adm(batch_imgs, filenames, out_dir, model, diffusion, device, recons_dir=None):
    batch_imgs = batch_imgs.to(device)

    # 🌟 Step 1: ADM 专属逆向编码 (DDIM Reverse)
    latent = diffusion.ddim_reverse_sample_loop(
        model=model,
        shape=tuple(batch_imgs.shape),
        noise=batch_imgs,
        clip_denoised=True,
        device=device,
        progress=False
    )

    # 🌟 Step 2: ADM 专属前向重构 (DDIM Sample)
    x_0_prime = diffusion.ddim_sample_loop(
        model=model,
        shape=tuple(batch_imgs.shape),
        noise=latent,
        clip_denoised=True,
        device=device,
        progress=False
    )

    # Step 3: 计算高频物理误差 DIRE
    dire = torch.abs(batch_imgs - x_0_prime)
    dire_np = (dire * 255.0 / 2.0).clamp(0, 255).to(torch.uint8).cpu().numpy()

    if recons_dir:
        recons_np = ((x_0_prime + 1.0) * 127.5).clamp(0, 255).to(torch.uint8).cpu().numpy()

    # 保存文件
    for i in range(len(filenames)):
        fn = filenames[i]
        cv2.imwrite(os.path.join(out_dir, fn), cv2.cvtColor(dire_np[i].transpose(1, 2, 0), cv2.COLOR_RGB2BGR))
        if recons_dir:
            cv2.imwrite(os.path.join(recons_dir, fn), cv2.cvtColor(recons_np[i].transpose(1, 2, 0), cv2.COLOR_RGB2BGR))


def load_official_adm_uncond(ckpt_path, device):
    print("⚙️ 正在组装 OpenAI 官方 ADM (ImageNet 256x256 Unconditional) 通用大模型架构...")
    options = model_and_diffusion_defaults()

    # 🚨 极其核心：严格对齐 ImageNet 无条件模型的参数！
    options.update({
        'image_size': 256,
        'num_channels': 256,
        'num_res_blocks': 2,
        'num_head_channels': 64,
        'attention_resolutions': "32,16,8",
        'resblock_updown': True,
        'use_scale_shift_norm': True,
        'class_cond': False,  # 无条件生成
        'learn_sigma': True,  # 开启 6 通道方差学习
        'dropout': 0.0,  # 🌟 与 Bedroom 的致命区别：这里绝对不能开启 Dropout！
        'diffusion_steps': 1000,
        'noise_schedule': "linear",
        'timestep_respacing': "ddim20",  # 强制浓缩为 20 步大跨步
        'use_fp16': True  # 开启半精度
    })

    model, diffusion = create_model_and_diffusion(**options)

    print(f"🧠 正在灌注通用大模型权重: {ckpt_path}")
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.to(device)

    # 手动触发 FP16 下采样 (OpenAI 早期底层逻辑)
    if options['use_fp16']:
        print("🗜️ 正在将模型骨架强制下采样为 FP16 半精度...")
        model.convert_to_fp16()

    model.eval()

    print("⚡ 正在使用 torch.compile 融合底层算子 (预热中)...")
    model = torch.compile(model)
    return model, diffusion


def run_extractor(input_dir, output_dir, model, diffusion, device, recons_dir=None, batch_size=32, num_workers=16):
    os.makedirs(output_dir, exist_ok=True)
    if recons_dir:
        os.makedirs(recons_dir, exist_ok=True)

    file_paths = []
    for filename in sorted(os.listdir(input_dir)):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            out_path = os.path.join(output_dir, filename)
            if not os.path.exists(out_path):  # 断点续传保护
                file_paths.append(os.path.join(input_dir, filename))

    total_images = len(file_paths)
    if total_images == 0:
        print(f"  ✓ 目录 {input_dir} 已处理完毕！")
        return

    print(f"  📂 发现 {total_images} 张待处理图片...")
    dataset = FaceImageDataset(file_paths)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    start_time = time.time()
    processed_count = 0

    for batch_imgs, filenames in dataloader:
        process_batch_adm(batch_imgs, filenames, output_dir, model, diffusion, device, recons_dir)
        processed_count += len(filenames)

        elapsed = time.time() - start_time
        speed = processed_count / elapsed
        eta = (total_images - processed_count) / speed

        print(
            f"\r  ⚡ 进度: {processed_count}/{total_images} | 已用时: {timedelta(seconds=int(elapsed))} | 预估剩余: {timedelta(seconds=int(eta))} | 速度: {speed:.2f} 张/秒",
            end="")

    print(f"\n  ✅ 提取完成！耗时: {timedelta(seconds=int(time.time() - start_time))}")


if __name__ == "__main__":
    print("=" * 65)
    print("🔥 DIRE 跨域降维打击版 (ImageNet 通用大模型 -> 人脸伪造检测)")
    print("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 核心绑定至: {device}")

    # 🚨 请确保这个路径指向了你刚刚上传的通用模型权重！
    ckpt_path = "/root/autodl-tmp/checkpoints/adm/256x256_diffusion_uncond.pt"
    if not os.path.exists(ckpt_path):
        print(f"❌ 致命错误：找不到模型权重文件: {ckpt_path}")
        sys.exit(1)

    model, diffusion = load_official_adm_uncond(ckpt_path, device)

    # 动态匹配你的数据路径结构
    # ~/autodl-tmp/data/face/train/real -> /root/autodl-tmp/data/face/train/real
    base_data_dir = "/root/autodl-tmp/test/face/WildFake/data/real"
    base_dire_dir = "/root/autodl-tmp/test/face/WildFake/test/real/dire"
    base_recons_dir = "/root/autodl-tmp/test/face/WildFake/test/real/recons"

    save_recons = True
    BATCH_SIZE = 32  # 5090 运行 ADM 的安全区
    NUM_WORKERS = 16

    # 你的人脸数据集的两个类别文件夹
    categories = ["0_real", "1_fake"]

    for category in categories:
        print(f"\n▶️ 正在处理人脸类别: [{category}]")

        input_dir = os.path.join(base_data_dir, category)
        output_dir = os.path.join(base_dire_dir, category)
        recons_dir = os.path.join(base_recons_dir, category) if save_recons else None

        if os.path.exists(input_dir):
            run_extractor(input_dir, output_dir, model, diffusion, device, recons_dir, batch_size=BATCH_SIZE,
                          num_workers=NUM_WORKERS)
        else:
            print(f"  ⚠️ 找不到输入目录: {input_dir}")

    print("\n🎉 全部人脸 DIRE 特征提取任务圆满结束！")