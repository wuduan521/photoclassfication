# 环境配置指南

## 📦 依赖安装

### 方式一：使用pip（推荐）

```bash
# 基础依赖（已安装）
pip install opencv-python matplotlib seaborn tqdm pillow scikit-learn

# PyTorch相关（需要安装）
# CPU版本（如果没有NVIDIA GPU）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# GPU版本（如果有NVIDIA GPU，推荐）
# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# timm模型库
pip install timm

# albumentations数据增强
pip install albumentations
```

### 方式二：使用requirements.txt

更新requirements.txt后运行：
```bash
pip install -r requirements.txt
```

## 🔍 环境检查

运行以下脚本检查环境：

```python
import sys

print("Python版本:", sys.version)

try:
    import torch
    print("PyTorch:", torch.__version__)
    print("CUDA可用:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("CUDA版本:", torch.version.cuda)
        print("GPU数量:", torch.cuda.device_count())
        print("GPU名称:", torch.cuda.get_device_name(0))
except ImportError:
    print("PyTorch: 未安装 ❌")

try:
    import torchvision
    print("torchvision:", torchvision.__version__)
except ImportError:
    print("torchvision: 未安装 ❌")

try:
    import timm
    print("timm:", timm.__version__)
except ImportError:
    print("timm: 未安装 ❌")

try:
    import albumentations
    print("albumentations:", albumentations.__version__)
except ImportError:
    print("albumentations: 未安装 ❌")

try:
    import cv2
    print("opencv-python:", cv2.__version__)
except ImportError:
    print("opencv-python: 未安装 ❌")

try:
    import sklearn
    print("scikit-learn:", sklearn.__version__)
except ImportError:
    print("scikit-learn: 未安装 ❌")

print("\n✅ 环境检查完成")
```

## ⚙️ 系统要求

### 最低要求
- Python: 3.8+
- RAM: 8GB
- 存储: 5GB（数据集 + 模型）
- GPU: 可选，但强烈推荐

### 推荐配置
- Python: 3.9-3.11
- RAM: 16GB+
- GPU: NVIDIA GTX 1660 或更好（6GB+ 显存）
- CUDA: 11.8 或 12.1

### CPU训练
如果没有GPU，可以使用CPU训练：
- 在config.py中设置 `device = 'cpu'`
- 减小batch_size到16或8
- 训练时间会显著增加（10-20倍）

## 🚀 安装步骤

### 1. 克隆/下载项目
```bash
cd "d:\学业\比赛\睿抗\天气分类"
```

### 2. 安装依赖
```bash
# 安装PyTorch（选择合适的版本）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 安装其他依赖
pip install timm albumentations opencv-python scikit-learn matplotlib tqdm pillow
```

### 3. 验证安装
```bash
python start.py
```

### 4. 开始训练
```bash
python train.py
```

## 🐛 常见问题

### Q1: torch未安装
**解决**: 
```bash
pip install torch torchvision
```

### Q2: CUDA不可用
**原因**: 
- 没有NVIDIA GPU
- CUDA驱动未安装
- PyTorch版本与CUDA版本不匹配

**解决**:
- 检查GPU: `nvidia-smi`
- 安装匹配的PyTorch版本
- 或使用CPU版本

### Q3: timm未安装
**解决**:
```bash
pip install timm
```

### Q4: albumentations未安装
**解决**:
```bash
pip install albumentations
```

### Q5: 显存不足
**解决**:
在config.py中:
```python
batch_size = 32  # 或16, 8
```

## 📚 依赖包说明

| 包名 | 版本要求 | 用途 |
|-----|---------|-----|
| torch | >=2.0.0 | 深度学习框架 |
| torchvision | >=0.15.0 | 图像处理工具 |
| timm | >=0.9.0 | 预训练模型库 |
| albumentations | >=1.3.0 | 数据增强 |
| opencv-python | >=4.8.0 | 图像读取 |
| scikit-learn | >=1.1.0 | 评估指标 |
| matplotlib | >=3.7.0 | 可视化 |
| numpy | >=1.24.0 | 数值计算 |
| pandas | >=2.0.0 | 数据处理 |
| tqdm | >=4.65.0 | 进度条 |
| Pillow | >=9.5.0 | 图像处理 |

## ✅ 安装检查清单

- [ ] Python 3.8+ 已安装
- [ ] PyTorch 已安装
- [ ] torchvision 已安装
- [ ] timm 已安装
- [ ] albumentations 已安装
- [ ] opencv-python 已安装
- [ ] scikit-learn 已安装
- [ ] matplotlib 已安装
- [ ] 其他依赖已安装
- [ ] 数据集已准备（42,000训练，9,000验证，9,000测试）
- [ ] GPU可用（可选）

全部完成后，运行：
```bash
python start.py
python train.py
```

开始训练！🚀
