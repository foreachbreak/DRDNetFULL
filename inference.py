"""
Depth estimation inference utilities.
Reference: https://github.com/YvanYin/Metric3D
"""

import torch
import torch.nn.functional as F
import cv2
import numpy as np
from typing import Optional, Union, List
from pathlib import Path


class DepthEstimator:
    """
    High-level depth estimation interface for Metric3D models.
    Handles image preprocessing, inference, and postprocessing.
    """
    
    def __init__(self, model: torch.nn.Module, device: str = 'cuda'):
        """
        Initialize depth estimator.
        
        Args:
            model: Metric3D depth estimation model
            device: Device to run inference on ('cuda' or 'cpu')
        """
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        
        self.input_size = (616, 1064)
        self.mean = torch.tensor([123.675, 116.28, 103.53]).view(3, 1, 1)
        self.std = torch.tensor([58.395, 57.12, 57.375]).view(3, 1, 1)
    
    def load_image(self, image_path: Union[str, Path]) -> torch.Tensor:
        """
        Load and preprocess image from file.
        
        Args:
            image_path: Path to image file
        
        Returns:
            Preprocessed image tensor [1, 3, H, W] in range [0, 255]
        """
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = torch.from_numpy(img).permute(2, 0, 1).float()
        
        return img.unsqueeze(0)
    
    def preprocess(self, image: Union[torch.Tensor, np.ndarray], 
                   intrinsics: Optional[torch.Tensor] = None) -> tuple:
        """
        Preprocess image for depth estimation.
        
        Args:
            image: Input image [B, 3, H, W] or [3, H, W] (0-255)
            intrinsics: Camera intrinsics [B, 4] (focal_x, focal_y, cx, cy)
        
        Returns:
            Tuple of (preprocessed_tensor, padding_info, original_size, intrinsics)
        """
        if isinstance(image, np.ndarray):
            if image.ndim == 3:
                image = torch.from_numpy(image).permute(2, 0, 1).float()
            else:
                image = torch.from_numpy(image).float()
        
        if image.ndim == 3:
            image = image.unsqueeze(0)
        
        original_size = (image.shape[2], image.shape[3])
        
        image = image.float().to(self.device)
        
        rgb = (image - self.mean.to(self.device)) / self.std.to(self.device)
        
        h, w = rgb.shape[2], rgb.shape[3]
        scale = min(self.input_size[0] / h, self.input_size[1] / w)
        
        new_h, new_w = int(h * scale), int(w * scale)
        rgb = F.interpolate(rgb, size=(new_h, new_w), mode='bilinear', align_corners=False)
        
        pad_h = self.input_size[0] - new_h
        pad_w = self.input_size[1] - new_w
        pad_h_half = pad_h // 2
        pad_w_half = pad_w // 2
        
        rgb = F.pad(rgb, [pad_w_half, pad_w - pad_w_half, 
                         pad_h_half, pad_h - pad_h_half], 
                   mode='constant', value=0)
        
        pad_info = [pad_h_half, pad_h - pad_h_half, pad_w_half, pad_w - pad_w_half]
        
        if intrinsics is not None:
            intrinsics = intrinsics.to(self.device)
            if intrinsics.ndim == 1:
                intrinsics = intrinsics.unsqueeze(0)
            focal = intrinsics[0, 0] * new_w
        else:
            focal = None
        
        return rgb, pad_info, original_size, focal
    
    @torch.no_grad()
    def estimate_depth(self, image: Union[torch.Tensor, np.ndarray, str, Path],
                      intrinsics: Optional[torch.Tensor] = None,
                      return_normal: bool = False) -> dict:
        """
        Estimate depth from image.
        
        Args:
            image: Input image (tensor, numpy array, or file path)
            intrinsics: Camera intrinsics [focal_x, focal_y, cx, cy]
            return_normal: Whether to return surface normals
        
        Returns:
            Dictionary with keys:
                - 'depth': Predicted depth map [H, W] (metric depth in meters)
                - 'normal': Predicted surface normals [3, H, W] (if return_normal=True)
                - 'confidence': Prediction confidence [H, W]
        """
        if isinstance(image, (str, Path)):
            image = self.load_image(image)
        
        if isinstance(image, np.ndarray):
            if image.ndim == 3:
                image = torch.from_numpy(image).permute(2, 0, 1).float()
            elif image.ndim == 4:
                image = torch.from_numpy(image).permute(0, 3, 1, 2).float()
        
        if image.ndim == 3:
            image = image.unsqueeze(0)
        
        original_size = (image.shape[2], image.shape[3])
        
        rgb, pad_info, _, focal = self.preprocess(image, intrinsics)
        
        with torch.no_grad():
            pred_depth, confidence, output_dict = self.model.inference({'input': rgb})
        
        pred_depth = pred_depth.squeeze()
        
        if len(pad_info) == 4:
            pred_depth = pred_depth[pad_info[0]:pred_depth.shape[0] - pad_info[1],
                                   pad_info[2]:pred_depth.shape[1] - pad_info[3]]
            confidence = confidence.squeeze()[pad_info[0]:confidence.shape[0] - pad_info[1],
                                              pad_info[2]:confidence.shape[1] - pad_info[3]]
        
        pred_depth = F.interpolate(pred_depth.unsqueeze(0).unsqueeze(0), 
                                   size=original_size, 
                                   mode='bilinear', align_corners=False).squeeze()
        
        pred_depth = pred_depth.clamp(min=0.5)
        
        if focal is not None:
            canonical_focal = 1000.0
            scale = focal / canonical_focal
            pred_depth = pred_depth * scale
            pred_depth = pred_depth.clamp(min=0, max=300)
        
        result = {
            'depth': pred_depth.cpu().numpy(),
            'confidence': confidence.cpu().numpy() if isinstance(confidence, torch.Tensor) else confidence
        }
        
        if return_normal and 'prediction_normal' in output_dict:
            pred_normal = output_dict['prediction_normal']
            pred_normal = pred_normal.squeeze()
            
            if len(pad_info) == 4:
                pred_normal = pred_normal[:, pad_info[0]:pred_normal.shape[1] - pad_info[1],
                                         pad_info[2]:pred_normal.shape[2] - pad_info[3]]
            
            pred_normal = F.interpolate(pred_normal.unsqueeze(0), 
                                       size=original_size, 
                                       mode='bilinear', align_corners=False).squeeze(0)
            
            pred_normal = F.normalize(pred_normal, p=2, dim=0)
            
            result['normal'] = pred_normal.cpu().numpy()
        
        return result
    
    @torch.no_grad()
    def estimate_depth_batch(self, images: List[Union[torch.Tensor, np.ndarray, str, Path]],
                           intrinsics: Optional[List[torch.Tensor]] = None,
                           return_normal: bool = False) -> List[dict]:
        """
        Estimate depth for a batch of images.
        
        Args:
            images: List of input images
            intrinsics: List of camera intrinsics
            return_normal: Whether to return surface normals
        
        Returns:
            List of depth estimation results
        """
        results = []
        
        for i, img in enumerate(images):
            intrinsics_i = intrinsics[i] if intrinsics is not None else None
            result = self.estimate_depth(img, intrinsics=intrinsics_i, return_normal=return_normal)
            results.append(result)
        
        return results


def load_metric3d_model(backbone: str = 'vitl', pretrained: bool = True, device: str = 'cuda'):
    """
    Load Metric3D model with specified backbone.
    
    Args:
        backbone: Model backbone ('vits', 'vitl', or 'vitg2')
        pretrained: Whether to load pretrained weights
        device: Device to load model on
    
    Returns:
        Depth estimator instance
    """
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    
    from hubconf import metric3d_vit_small, metric3d_vit_large, metric3d_vit_giant2
    
    backbone_map = {
        'vits': metric3d_vit_small,
        'vitl': metric3d_vit_large,
        'vitg2': metric3d_vit_giant2
    }
    
    if backbone not in backbone_map:
        raise ValueError(f"Unknown backbone: {backbone}. Choose from {list(backbone_map.keys())}")
    
    model = backbone_map[backbone](pretrained=pretrained)
    estimator = DepthEstimator(model, device=device)
    
    return estimator


def visualize_depth(depth: np.ndarray, method: str = 'tensorboard') -> np.ndarray:
    """
    Visualize depth map for display.
    
    Args:
        depth: Depth map [H, W]
        method: Visualization method ('tensorboard', 'colorful', or 'grayscale')
    
    Returns:
        Colored depth map [H, W, 3]
    """
    depth_norm = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    
    if method == 'tensorboard':
        depth_vis = 1.0 - depth_norm
        depth_vis = (depth_vis * 255).astype(np.uint8)
        depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_INFERNO)
    
    elif method == 'colorful':
        depth_vis = cv2.applyColorMap((depth_norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    
    elif method == 'grayscale':
        depth_vis = (depth_norm * 255).astype(np.uint8)
        depth_vis = cv2.cvtColor(depth_vis, cv2.COLOR_GRAY2BGR)
    
    else:
        raise ValueError(f"Unknown visualization method: {method}")
    
    return depth_vis


def save_depth(depth: np.ndarray, save_path: Union[str, Path], 
               format: str = 'numpy', scale: float = 1.0):
    """
    Save depth map to file.
    
    Args:
        depth: Depth map [H, W]
        save_path: Output file path
        format: Output format ('numpy', 'png', 'pfm')
        scale: Scale factor for depth values
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    depth_scaled = depth * scale
    
    if format == 'numpy':
        np.save(save_path, depth_scaled)
    
    elif format == 'png':
        depth_vis = visualize_depth(depth_scaled, method='colorful')
        cv2.imwrite(str(save_path), depth_vis)
    
    elif format == 'pfm':
        with open(save_path, 'wb') as f:
            header = f'Pf\n{depth_scaled.shape[1]} {depth_scaled.shape[0]}\n-1.0\n'
            f.write(header.encode())
            depth_scaled.astype('<f').tofile(f)
    
    else:
        raise ValueError(f"Unknown format: {format}")
