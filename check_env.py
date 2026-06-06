"""环境检查脚本"""
import sys

print("=" * 80)
print("环境检查")
print("=" * 80)
print(f"\nPython版本: {sys.version}\n")

packages = {
    'torch': 'PyTorch',
    'torchvision': 'torchvision', 
    'timm': 'timm',
    'albumentations': 'albumentations',
    'cv2': 'opencv-python',
    'sklearn': 'scikit-learn',
    'matplotlib': 'matplotlib',
    'numpy': 'numpy',
    'pandas': 'pandas',
    'tqdm': 'tqdm',
    'PIL': 'Pillow'
}

installed = []
missing = []

for module, name in packages.items():
    try:
        mod = __import__(module)
        version = getattr(mod, '__version__', 'unknown')
        print(f"[OK] {name:20} {version}")
        installed.append(name)
    except ImportError:
        print(f"[--] {name:20} 未安装")
        missing.append(name)

print("\n" + "=" * 80)
if missing:
    print(f"\n缺少 {len(missing)} 个包: {', '.join(missing)}")
    print("\n安装命令:")
    print("pip install " + " ".join(missing))
else:
    print("\n所有依赖包已安装！")
    
    # 检查CUDA
    try:
        import torch
        print(f"\nCUDA可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU数量: {torch.cuda.device_count()}")
            print(f"GPU名称: {torch.cuda.get_device_name(0)}")
    except:
        pass

print("=" * 80)
