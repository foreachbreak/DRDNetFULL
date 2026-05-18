# Metric3D 深度图批量生成

使用 [Metric3D](https://github.com/YvanYin/Metric3D) 深度估计模型批量生成DRDNet训练数据集深度图。

## 安装

```bash
pip install torch torchvision opencv-python numpy
```

## 使用方法

### 批量生成深度图

```bash
python generate_depth_maps.py
```

**功能:**
- 自动从 `datasets/train/clean_images/` 读取所有 `.jpg` 图片
- 使用 **ViT-Small** 模型生成深度图
- 输出到 `datasets/depmaps/` 目录,文件名为 `{原图名}_depth.npy`
- 输出格式: numpy数组,深度值单位为米

**性能:**
- 处理8000张图片约需12分钟 (约0.09秒/张)

## 输出示例

```
datasets/depmaps/
├── 000162_depth.npy
├── 000314_depth.npy
├── 000468_depth.npy
└── ...
```

## 注意事项

1. 深度值以米为单位
2. 建议使用 CUDA 以获得最佳性能

## 参考

- [Metric3D GitHub](https://github.com/YvanYin/Metric3D)
