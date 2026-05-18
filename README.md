# Metric3D Depth Estimation

基于 [Metric3D](https://github.com/YvanYin/Metric3D) 的 PyTorch Hub 风格深度估计实现。

## 目录结构

```
DepthMap/
├── hubconf.py              # PyTorch Hub 入口点
├── inference.py            # 推理工具和接口
├── example.py             # 单图像处理示例
├── batch_process.py       # 批量处理脚本
├── config.yaml            # 配置文件
└── README.md              # 本文档
```

## 模型说明

Metric3D 是一个强大的几何基础模型,用于从单张图像进行高质量的零样本度量深度和表面法线估计。

支持的骨干网络:
- **ViT-Small (vits)**: 最快,最低内存
- **ViT-Large (vitl)**: 速度和精度的平衡 (默认)
- **ViT-Giant2 (vitg2)**: 最高精度,最慢

## 安装

```bash
pip install torch torchvision
pip install opencv-python numpy tqdm pyyaml
```

## 使用方法

### 方式 1: PyTorch Hub (推荐)

```python
import torch

# 加载模型
model = torch.hub.load('yvanyin/metric3d', 'metric3d_vit_large', pretrained=True)

# 准备输入
image = torch.rand(1, 3, 616, 1064) * 255  # 示例图像

# 推理
with torch.no_grad():
    depth, confidence, output_dict = model.inference({'input': image})

print(f"Depth shape: {depth.shape}")
print(f"Depth range: [{depth.min():.2f}, {depth.max():.2f}] meters")
```

### 方式 2: 使用推理接口

```python
from inference import load_metric3d_model, visualize_depth
import cv2

# 加载模型
estimator = load_metric3d_model(backbone='vitl', pretrained=True, device='cuda')

# 估计深度
result = estimator.estimate_depth(
    image='path/to/image.jpg',
    return_normal=True
)

# 获取结果
depth = result['depth']  # 深度图 (米)
normal = result['normal']  # 表面法线 (可选)

# 可视化
depth_vis = visualize_depth(depth, method='colorful')
cv2.imwrite('depth_visualization.png', depth_vis)
```

### 方式 3: 批量处理

```bash
python batch_process.py \
    --input_dir ./input_images \
    --output_dir ./output_depth \
    --backbone vitl \
    --device cuda \
    --save_visualization
```

### 示例脚本

```bash
python example.py \
    --image_path path/to/image.jpg \
    --backbone vitl \
    --output_dir ./output \
    --save_visualization
```

## API 参考

### DepthEstimator

深度估计高级接口类。

#### 方法

- `estimate_depth(image, intrinsics=None, return_normal=False)`: 估计单张图像的深度
- `estimate_depth_batch(images, intrinsics=None, return_normal=False)`: 批量估计深度

#### 参数

- `image`: 输入图像 (可以是文件路径、numpy数组或torch张量)
- `intrinsics`: 相机内参 [focal_x, focal_y, cx, cy]
- `return_normal`: 是否返回表面法线

#### 返回值

字典,包含:
- `depth`: 深度图 (米),形状为 [H, W]
- `confidence`: 置信度图
- `normal`: 表面法线 (如果 return_normal=True)

### 可用模型函数

- `metric3d_vit_small(pretrained=True)`: ViT-Small 模型
- `metric3d_vit_large(pretrained=True)`: ViT-Large 模型
- `metric3d_vit_giant2(pretrained=True)`: ViT-Giant2 模型

## 配置

编辑 `config.yaml` 文件以自定义模型参数:

```yaml
model:
  backbone: vitl
  pretrained: true
  input_size: [616, 1064]

inference:
  device: cuda
  return_normal: true
  depth_min: 0.5
  depth_max: 300.0
```

## 输出格式

深度图可以保存为多种格式:

- **numpy**: `.npy` 文件,保存原始深度值
- **png**: 彩色深度可视化图像
- **pfm**: PFM格式,用于与其他工具兼容

## 注意事项

1. 输入图像会被自动调整大小和填充到 (616, 1064)
2. 默认使用 ImageNet 归一化参数
3. 深度值以米为单位
4. 建议使用 CUDA 以获得最佳性能

## 参考

- [Metric3D Paper](https://arxiv.org/abs/2307.10984)
- [Metric3D GitHub](https://github.com/YvanYin/Metric3D)
- [Metric3D v2 Paper](https://arxiv.org/abs/2404.15506)
