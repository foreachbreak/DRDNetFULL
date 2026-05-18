"""
Example usage script for Metric3D depth estimation.
Reference: https://github.com/YvanYin/Metric3D

Usage:
    python example.py --image_path <path_to_image> [--backbone vits|vitl|vitg2] [--output_dir ./output]
"""

import argparse
import torch
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

from inference import DepthEstimator, load_metric3d_model, visualize_depth, save_depth


def parse_args():
    parser = argparse.ArgumentParser(description='Metric3D Depth Estimation Example')
    
    parser.add_argument('--image_path', type=str, required=True,
                       help='Path to input image')
    parser.add_argument('--backbone', type=str, default='vitl',
                       choices=['vits', 'vitl', 'vitg2'],
                       help='Model backbone (default: vitl)')
    parser.add_argument('--output_dir', type=str, default='./output',
                       help='Output directory for depth maps')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (default: cuda)')
    parser.add_argument('--save_visualization', action='store_true',
                       help='Save visualization of depth map')
    parser.add_argument('--save_format', type=str, default='numpy',
                       choices=['numpy', 'png', 'pfm'],
                       help='Output format for depth map')
    parser.add_argument('--return_normal', action='store_true',
                       help='Also estimate surface normals')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print(f"Loading Metric3D model with {args.backbone} backbone...")
    estimator = load_metric3d_model(
        backbone=args.backbone,
        pretrained=True,
        device=args.device
    )
    print("Model loaded successfully!")
    
    image_path = Path(args.image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    print(f"Estimating depth for: {image_path}")
    result = estimator.estimate_depth(
        image=image_path,
        return_normal=args.return_normal
    )
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    depth_path = output_dir / f"{image_path.stem}_depth.{args.save_format}"
    save_depth(result['depth'], depth_path, format=args.save_format)
    print(f"Depth map saved to: {depth_path}")
    
    if args.save_visualization:
        vis_path = output_dir / f"{image_path.stem}_depth_vis.png"
        depth_vis = visualize_depth(result['depth'], method='colorful')
        import cv2
        cv2.imwrite(str(vis_path), depth_vis)
        print(f"Depth visualization saved to: {vis_path}")
    
    if args.return_normal and 'normal' in result:
        normal_path = output_dir / f"{image_path.stem}_normal.npy"
        import numpy as np
        np.save(normal_path, result['normal'])
        print(f"Surface normals saved to: {normal_path}")
    
    print("\nDepth estimation complete!")
    print(f"Depth map shape: {result['depth'].shape}")
    print(f"Depth range: [{result['depth'].min():.2f}, {result['depth'].max():.2f}] meters")


if __name__ == '__main__':
    main()
