"""
生成所有深度图可视化
"""
import numpy as np
import cv2
from pathlib import Path
import time

depth_dir = Path("/mnt/nvme2t1/devvideo888/LORAOpts/datasets/depmaps")
vis_dir = depth_dir / "visualizations"
vis_dir.mkdir(exist_ok=True)

depth_files = sorted(depth_dir.glob("*_depth.npy"))
print(f"生成 {len(depth_files)} 张可视化...")

start = time.time()

for i, depth_path in enumerate(depth_files, 1):
    try:
        depth = np.load(depth_path)
        
        depth_vis = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        depth_vis = (depth_vis * 255).astype(np.uint8)
        depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
        
        vis_path = vis_dir / f"{depth_path.stem}_vis.png"
        cv2.imwrite(str(vis_path), depth_vis)
        
        if i % 500 == 0:
            elapsed = time.time() - start
            eta = (elapsed / i) * (len(depth_files) - i)
            print(f"[{i}/{len(depth_files)}] {i/len(depth_files)*100:.1f}% | 耗时: {elapsed/60:.1f}分钟 | 预计剩余: {eta/60:.1f}分钟")
    except Exception as e:
        print(f"[{i}] {depth_path.name} 错误: {e}")

total = time.time() - start
print(f"\n完成! {len(depth_files)} 张可视化")
print(f"耗时: {total/60:.1f} 分钟")
print(f"保存位置: {vis_dir}")
