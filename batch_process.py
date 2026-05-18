"""
Batch processing script for Metric3D depth estimation.
Processes all images in a directory and generates depth maps.

Usage:
    python batch_process.py --input_dir <input_directory> --output_dir <output_directory>
"""

import argparse
import torch
from pathlib import Path
import sys
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from inference import DepthEstimator, load_metric3d_model, save_depth, visualize_depth
import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description='Batch Depth Estimation with Metric3D')
    
    parser.add_argument('--input_dir', type=str, required=True,
                       help='Input directory containing images')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for depth maps')
    parser.add_argument('--backbone', type=str, default='vitl',
                       choices=['vits', 'vitl', 'vitg2'],
                       help='Model backbone (default: vitl)')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (default: cuda)')
    parser.add_argument('--extensions', nargs='+', 
                       default=['.jpg', '.jpeg', '.png', '.bmp', '.tiff'],
                       help='Image file extensions to process')
    parser.add_argument('--save_visualization', action='store_true',
                       help='Save visualization of depth maps')
    parser.add_argument('--save_format', type=str, default='numpy',
                       choices=['numpy', 'png', 'pfm'],
                       help='Output format for depth maps')
    parser.add_argument('--recursive', action='store_true',
                       help='Process subdirectories recursively')
    
    return parser.parse_args()


def find_images(input_dir: Path, extensions: list, recursive: bool = False) -> list:
    """Find all image files in directory."""
    images = []
    
    if recursive:
        for ext in extensions:
            images.extend(input_dir.rglob(f'*{ext}'))
            images.extend(input_dir.rglob(f'*{ext.upper()}'))
    else:
        for ext in extensions:
            images.extend(input_dir.glob(f'*{ext}'))
            images.extend(input_dir.glob(f'*{ext.upper()}'))
    
    return sorted(images)


def main():
    args = parse_args()
    
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise NotADirectoryError(f"Input directory not found: {input_dir}")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading Metric3D model with {args.backbone} backbone...")
    estimator = load_metric3d_model(
        backbone=args.backbone,
        pretrained=True,
        device=args.device
    )
    print("Model loaded successfully!")
    
    image_files = find_images(input_dir, args.extensions, args.recursive)
    
    if len(image_files) == 0:
        print(f"No images found in {input_dir}")
        return
    
    print(f"Found {len(image_files)} images to process")
    
    results = []
    
    for image_path in tqdm(image_files, desc="Processing images"):
        try:
            relative_path = image_path.relative_to(input_dir)
            image_output_dir = output_dir / relative_path.parent
            
            result = estimator.estimate_depth(image=image_path, return_normal=False)
            
            depth_path = image_output_dir / f"{image_path.stem}_depth.{args.save_format}"
            depth_path.parent.mkdir(parents=True, exist_ok=True)
            save_depth(result['depth'], depth_path, format=args.save_format)
            
            if args.save_visualization:
                vis_path = image_output_dir / f"{image_path.stem}_depth_vis.png"
                depth_vis = visualize_depth(result['depth'], method='colorful')
                cv2.imwrite(str(vis_path), depth_vis)
            
            results.append({
                'image': str(image_path),
                'depth_path': str(depth_path),
                'success': True
            })
            
        except Exception as e:
            print(f"\nError processing {image_path}: {str(e)}")
            results.append({
                'image': str(image_path),
                'depth_path': None,
                'success': False,
                'error': str(e)
            })
    
    success_count = sum(1 for r in results if r['success'])
    print(f"\nBatch processing complete!")
    print(f"Successfully processed {success_count}/{len(results)} images")
    
    results_file = output_dir / 'processing_results.txt'
    with open(results_file, 'w') as f:
        f.write(f"Metric3D Batch Processing Results\n")
        f.write(f"=" * 50 + "\n")
        f.write(f"Backbone: {args.backbone}\n")
        f.write(f"Input directory: {input_dir}\n")
        f.write(f"Output directory: {output_dir}\n")
        f.write(f"Total images: {len(results)}\n")
        f.write(f"Successful: {success_count}\n")
        f.write(f"Failed: {len(results) - success_count}\n")
        f.write(f"\nResults:\n")
        for result in results:
            status = "SUCCESS" if result['success'] else "FAILED"
            f.write(f"{status}: {result['image']}\n")
            if not result['success']:
                f.write(f"  Error: {result.get('error', 'Unknown')}\n")
    
    print(f"Results saved to: {results_file}")


if __name__ == '__main__':
    main()
