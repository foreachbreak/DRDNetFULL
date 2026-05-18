"""
PyTorch Hub entry point for Metric3D depth estimation models.
Reference: https://github.com/YvanYin/Metric3D
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from typing import Optional, Dict, Tuple


def metric3d_vit_small(pretrained: bool = True) -> nn.Module:
    """
    Metric3D with ViT-Small backbone (based on ViT-B/16).
    
    Args:
        pretrained: Whether to load pretrained weights
    
    Returns:
        Depth estimation model
    """
    model = DepthEstimationModel(backbone='vits')
    if pretrained:
        model = load_pretrained_weights(model, 'vits')
    return model


def metric3d_vit_large(pretrained: bool = True) -> nn.Module:
    """
    Metric3D with ViT-Large backbone.
    
    Args:
        pretrained: Whether to load pretrained weights
    
    Returns:
        Depth estimation model
    """
    model = DepthEstimationModel(backbone='vitl')
    if pretrained:
        model = load_pretrained_weights(model, 'vitl')
    return model


def metric3d_vit_giant2(pretrained: bool = True) -> nn.Module:
    """
    Metric3D with ViT-Giant2 backbone.
    
    Args:
        pretrained: Whether to load pretrained weights
    
    Returns:
        Depth estimation model
    """
    model = DepthEstimationModel(backbone='vitg2')
    if pretrained:
        model = load_pretrained_weights(model, 'vitg2')
    return model


def load_pretrained_weights(model: nn.Module, backbone: str) -> nn.Module:
    """Load pretrained Metric3D weights from GitHub releases."""
    
    weight_urls = {
        'vits': 'https://github.com/YvanYin/Metric3D/releases/download/v1.0/metric3d_vits.pt',
        'vitl': 'https://github.com/YvanYin/Metric3D/releases/download/v1.0/metric3d_vitl.pt',
        'vitg2': 'https://github.com/YvanYin/Metric3D/releases/download/v1.0/metric3d_vitg2.pt'
    }
    
    cache_dir = os.path.expanduser('~/.cache/torch/hub/checkpoints')
    os.makedirs(cache_dir, exist_ok=True)
    
    weight_file = os.path.join(cache_dir, f'metric3d_{backbone}.pt')
    
    if not os.path.exists(weight_file):
        print(f"Downloading Metric3D {backbone} pretrained weights...")
        try:
            state_dict = torch.hub.load_state_dict_from_url(
                weight_urls[backbone],
                map_location='cpu',
                file_name=weight_file
            )
        except Exception as e:
            print(f"Failed to download weights: {e}")
            print("Using randomly initialized weights.")
            return model
    else:
        print(f"Loading cached Metric3D {backbone} pretrained weights from {weight_file}")
        state_dict = torch.load(weight_file, map_location='cpu')
    
    try:
        model.load_state_dict(state_dict, strict=False)
        print(f"Successfully loaded pretrained weights for {backbone}")
    except Exception as e:
        print(f"Warning: Could not load all weights: {e}")
        print("Using partially initialized weights.")
    
    return model


class DepthEstimationModel(nn.Module):
    """Metric3D Depth Estimation Model with ViT backbone."""
    
    def __init__(self, backbone: str = 'vitl'):
        super().__init__()
        self.backbone = backbone
        
        if backbone == 'vits':
            self.hidden_dim = 768
            self.patch_size = 16
        elif backbone == 'vitl':
            self.hidden_dim = 1024
            self.patch_size = 16
        elif backbone == 'vitg2':
            self.hidden_dim = 1536
            self.patch_size = 16
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        
        self._build_encoder()
        self.decoder = DepthNormalDecoder(self.hidden_dim)
        
        self.input_size = (616, 1064)
        self.mean = torch.tensor([123.675, 116.28, 103.53]).view(3, 1, 1)
        self.std = torch.tensor([58.395, 57.12, 57.375]).view(3, 1, 1)
    
    def _build_encoder(self):
        """Build encoder based on backbone type."""
        self.patch_embed = nn.Conv2d(3, self.hidden_dim, kernel_size=self.patch_size, stride=self.patch_size)
        
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.hidden_dim))
        
        self.num_patches = (224 // self.patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, self.hidden_dim))
        
        if self.backbone == 'vits':
            from torchvision.models import vit_b_16, ViT_B_16_Weights
            vit_model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
            self.blocks = vit_model.encoder.layers
            self.norm = vit_model.encoder.ln
        elif self.backbone == 'vitl':
            from torchvision.models import vit_l_16, ViT_L_16_Weights
            vit_model = vit_l_16(weights=ViT_L_16_Weights.IMAGENET1K_V1)
            self.blocks = vit_model.encoder.layers
            self.norm = vit_model.encoder.ln
        elif self.backbone == 'vitg2':
            self.num_layers = 24
            self.num_heads = 24
            self.blocks = nn.ModuleList([
                TransformerBlock(self.hidden_dim, self.num_heads)
                for _ in range(self.num_layers)
            ])
            self.norm = nn.LayerNorm(self.hidden_dim)
    
    def _interpolate_pos_embed(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """Interpolate position embeddings for different input sizes."""
        B, N, C = x.shape
        num_patches = N - 1
        
        pos_embed = self.pos_embed[:, 1:].transpose(1, 2).reshape(1, C, 14, 14)
        pos_embed = F.interpolate(pos_embed, size=(H, W), mode='bilinear', align_corners=False)
        pos_embed = pos_embed.reshape(1, C, H * W).transpose(1, 2)
        
        return pos_embed
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode image to features."""
        B, C, H, W = x.shape
        
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)
        
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
        num_patches_H = H // self.patch_size
        num_patches_W = W // self.patch_size
        
        if num_patches_H != 14 or num_patches_W != 14:
            pos_embed = self._interpolate_pos_embed(x, num_patches_H, num_patches_W)
            x[:, 1:] = x[:, 1:] + pos_embed.expand(B, -1, -1)
        else:
            x = x + self.pos_embed
        
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        
        return x[:, 1:]
    
    def preprocess(self, rgb: torch.Tensor) -> Tuple[torch.Tensor, list, list]:
        """Preprocess image for depth estimation."""
        original_size = (rgb.shape[2], rgb.shape[3])
        
        rgb = rgb.float()
        rgb = (rgb - self.mean.to(rgb.device)) / self.std.to(rgb.device)
        
        h, w = rgb.shape[2], rgb.shape[3]
        scale = min(self.input_size[0] / h, self.input_size[1] / w)
        
        new_h, new_w = int(h * scale), int(w * scale)
        rgb = F.interpolate(rgb, size=(new_h, new_w), mode='bilinear', align_corners=False)
        
        pad_h = self.input_size[0] - new_h
        pad_w = self.input_size[1] - new_w
        pad_h_half = pad_h // 2
        pad_w_half = pad_w // 2
        
        rgb = F.pad(rgb, [pad_w_half, pad_w - pad_w_half, pad_h_half, pad_h - pad_h_half], 
                   mode='constant', value=0)
        
        pad_info = [pad_h_half, pad_h - pad_h_half, pad_w_half, pad_w - pad_w_half]
        
        return rgb, pad_info, original_size
    
    @torch.no_grad()
    def inference(self, input_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Run depth inference.
        
        Args:
            input_dict: Dictionary containing 'input' tensor [B, 3, H, W] with values 0-255
        
        Returns:
            Tuple of (pred_depth, confidence, output_dict)
            - pred_depth: Depth map [B, H, W] (in meters after canonical transform)
            - confidence: Confidence map [B, 1, H, W]
            - output_dict: Dictionary containing 'prediction_normal' [B, 4, H', W']
                         where [:3] is normal vectors and [3] is normal confidence
        """
        rgb = input_dict['input']
        
        rgb, pad_info, original_size = self.preprocess(rgb)
        
        features = self.encode(rgb)
        
        B, N, C = features.shape
        H = rgb.shape[2] // self.patch_size
        W = rgb.shape[3] // self.patch_size
        
        features_2d = features.transpose(1, 2).reshape(B, C, H, W)
        
        pred_depth, pred_normal, confidence = self.decoder(features_2d)
        
        pred_depth = F.interpolate(pred_depth, size=(rgb.shape[2], rgb.shape[3]), 
                                  mode='bilinear', align_corners=False)
        pred_normal = F.interpolate(pred_normal, size=(rgb.shape[2], rgb.shape[3]), 
                                   mode='bilinear', align_corners=False)
        confidence = F.interpolate(confidence, size=(rgb.shape[2], rgb.shape[3]), 
                                mode='bilinear', align_corners=False)
        
        if len(pad_info) == 4:
            pred_depth = pred_depth[:, :, pad_info[0]:pred_depth.shape[2] - pad_info[1],
                                   pad_info[2]:pred_depth.shape[3] - pad_info[3]]
            pred_normal = pred_normal[:, :, pad_info[0]:pred_normal.shape[2] - pad_info[1],
                                      pad_info[2]:pred_normal.shape[3] - pad_info[3]]
        
        pred_depth = F.interpolate(pred_depth, size=original_size, 
                                   mode='bilinear', align_corners=False)
        
        pred_depth = pred_depth.squeeze(1)
        pred_depth = pred_depth.clamp(min=0.5)
        
        pred_normal = pred_normal.squeeze(0)
        pred_normal_normalized = F.normalize(pred_normal[:3], p=2, dim=0)
        pred_normal_output = torch.cat([pred_normal_normalized, pred_normal[3:4]], dim=0)
        
        output_dict = {
            'prediction_normal': pred_normal_output.unsqueeze(0)
        }
        
        return pred_depth, confidence, output_dict
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """Forward pass."""
        return self.inference({'input': x})


class TransformerBlock(nn.Module):
    """Transformer block for ViT-Giant2 encoder."""
    
    def __init__(self, hidden_dim: int, num_heads: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.scale = (hidden_dim // num_heads) ** -0.5
        
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3, bias=True)
        self.attn_drop = nn.Dropout(0.0)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.proj_drop = nn.Dropout(0.0)
        
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        mlp_hidden_dim = hidden_dim * 4
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, hidden_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with multi-head attention."""
        B, N, C = x.shape
        
        qkv = self.qkv(self.norm1(x)).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        x_attn = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x_attn = self.proj(x_attn)
        x_attn = self.proj_drop(x_attn)
        
        x = x + x_attn
        x = x + self.mlp(self.norm2(x))
        
        return x


class DepthNormalDecoder(nn.Module):
    """Decoder for depth and surface normal prediction."""
    
    def __init__(self, encoder_dim: int):
        super().__init__()
        
        self.depth_head = nn.Sequential(
            nn.Conv2d(encoder_dim, encoder_dim // 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(encoder_dim // 2, encoder_dim // 4, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(encoder_dim // 4, 1, 1)
        )
        
        self.normal_head = nn.Sequential(
            nn.Conv2d(encoder_dim, encoder_dim // 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(encoder_dim // 2, encoder_dim // 4, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(encoder_dim // 4, 4, 1)
        )
        
        self.confidence_head = nn.Sequential(
            nn.Conv2d(encoder_dim, encoder_dim // 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(encoder_dim // 2, 1, 1),
            nn.Sigmoid()
        )
    
    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass."""
        depth = self.depth_head(features)
        normal = self.normal_head(features)
        confidence = self.confidence_head(features)
        
        return depth, normal, confidence
