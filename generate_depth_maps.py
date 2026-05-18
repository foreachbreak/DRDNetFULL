"""
使用Metric3D生成全部深度图
"""
import sys
sys.path.insert(0, '/tmp/Metric3D')

import torch
import cv2
import numpy as np
from pathlib import Path
import time

print("="*60)
print("Metric3D 深度图批量生成")
print("="*60)

start_time = time.time()

model = torch.hub.load('yvanyin/Metric3D', 'metric3d_vit_small', pretrain=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device).eval()

print(f"模型加载完成, 使用设备: {device}")

train_dir = Path("/mnt/nvme2t1/devvideo888/LORAOpts/datasets/train")
clean_images_dir = train_dir / "clean_images"
output_dir = Path("/mnt/nvme2t1/devvideo888/LORAOpts/datasets/depmaps")
output_dir.mkdir(parents=True, exist_ok=True)

image_files = sorted(clean_images_dir.glob("*.jpg"))
print(f"找到 {len(image_files)} 张图片")

processed = 0
errors = 0

print(f"\n开始处理...\n")

for i, image_path in enumerate(image_files, 1):
    try:
        rgb_origin = cv2.imread(str(image_path))
        rgb_origin = cv2.cvtColor(rgb_origin, cv2.COLOR_BGR2RGB)
        
        input_size = (616, 1064)
        h, w = rgb_origin.shape[:2]
        scale = min(input_size[0] / h, input_size[1] / w)
        rgb = cv2.resize(rgb_origin, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
        
        padding = [123.675, 116.28, 103.53]
        pad_h = input_size[0] - rgb.shape[0]
        pad_w = input_size[1] - rgb.shape[1]
        pad_h_half = pad_h // 2
        pad_w_half = pad_w // 2
        rgb = cv2.copyMakeBorder(rgb, pad_h_half, pad_h - pad_h_half, pad_w_half, pad_w - pad_w_half, 
                               cv2.BORDER_CONSTANT, value=padding)
        pad_info = [pad_h_half, pad_h - pad_h_half, pad_w_half, pad_w - pad_w_half]
        
        mean = torch.tensor([123.675, 116.28, 103.53]).float().to(device)[:, None, None]
        std = torch.tensor([58.395, 57.12, 57.375]).float().to(device)[:, None, None]
        rgb_tensor = torch.from_numpy(rgb.transpose((2, 0, 1))).float().to(device)
        rgb_tensor = (rgb_tensor - mean) / std
        rgb_tensor = rgb_tensor[None, :, :, :]
        
        with torch.no_grad():
            pred_depth, _, _ = model.inference({'input': rgb_tensor})
        
        pred_depth = pred_depth.squeeze()
        pred_depth = pred_depth[pad_info[0]:pred_depth.shape[0] - pad_info[1], 
                               pad_info[2]:pred_depth.shape[1] - pad_info[3]]
        pred_depth = torch.nn.functional.interpolate(pred_depth[None, None, :, :], rgb_origin.shape[:2], mode='bilinear').squeeze()
        
        pred_depth_np = pred_depth.cpu().numpy()
        
        output_path = output_dir / f"{image_path.stem}_depth.npy"
        np.save(output_path, pred_depth_np)
        
        processed += 1
        
        if i % 100 == 0:
            elapsed = time.time() - start_time
            eta = (elapsed / i) * (len(image_files) - i)
            print(f"[{i}/{len(image_files)}] {image_path.name} | 已处理: {processed} | 错误: {errors} | 耗时: {elapsed/60:.1f}分钟 | 预计剩余: {eta/60:.1f}分钟")
        
    except Exception as e:
        errors += 1
        print(f"[{i}] {image_path.name} 错误: {str(e)[:50]}")

total_time = time.time() - start_time

print(f"\n" + "="*60)
print(f"完成! 处理 {processed} 张图片, {errors} 个错误")
print(f"总耗时: {total_time/60:.1f} 分钟")
print(f"平均速度: {total_time/processed:.2f} 秒/张")
print(f"输出目录: {output_dir}")
print("="*60)
