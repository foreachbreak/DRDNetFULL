"""
生成深度图可视化
"""

import numpy as np
import cv2
from pathlib import Path

depth_dir = Path("/mnt/nvme2t1/devvideo888/LORAOpts/datasets/depmaps")
vis_dir = depth_dir / "visualizations"
vis_dir.mkdir(exist_ok=True)

depth_files = sorted(depth_dir.glob("*_depth.npy"))

print(f"生成 {len(depth_files)} 张深度图可视化...\n")

for depth_path in depth_files:
    depth = np.load(depth_path)
    
    depth_vis = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    depth_vis = (depth_vis * 255).astype(np.uint8)
    depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
    
    vis_path = vis_dir / f"{depth_path.stem}_vis.png"
    cv2.imwrite(str(vis_path), depth_vis)
    
    print(f"✓ {vis_path.name}")

print(f"\n可视化图保存到: {vis_dir}")
