"""
快速开始脚本 - 一键完成所有准备工作
"""

import subprocess
import sys
import os


def print_section(title):
    """打印章节标题"""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80 + "\n")


def check_dependencies():
    """检查依赖包是否安装"""
    print_section("步骤 1: 检查依赖包")

    required_packages = [
        'torch', 'torchvision', 'timm', 'albumentations',
        'cv2', 'sklearn', 'matplotlib', 'tqdm'
    ]

    missing = []
    for package in required_packages:
        try:
            if package == 'cv2':
                __import__('cv2')
            else:
                __import__(package)
            print(f"✓ {package} 已安装")
        except ImportError:
            print(f"✗ {package} 未安装")
            missing.append(package)

    if missing:
        print(f"\n缺少以下依赖包: {', '.join(missing)}")
        print("请运行: pip install -r requirements.txt")
        return False

    print("\n✓ 所有依赖包已安装")
    return True


def check_data():
    """检查数据集是否存在"""
    print_section("步骤 2: 检查数据集")

    train_dir = './data/train'
    val_dir = './data/val'
    test_dir = './data/test'

    if os.path.exists(train_dir) and os.path.exists(val_dir) and os.path.exists(test_dir):
        # 统计样本数
        train_count = sum([len(os.listdir(os.path.join(train_dir, d)))
                          for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])
        val_count = sum([len(os.listdir(os.path.join(val_dir, d)))
                        for d in os.listdir(val_dir) if os.path.isdir(os.path.join(val_dir, d))])
        test_count = sum([len(os.listdir(os.path.join(test_dir, d)))
                         for d in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, d))])

        print(f"✓ 数据集已准备好")
        print(f"  训练集: {train_count} 张")
        print(f"  验证集: {val_count} 张")
        print(f"  测试集: {test_count} 张")
        return True
    else:
        print("✗ 数据集未划分")
        print("请先运行: python prepare_data.py")
        return False


def show_config():
    """显示当前配置"""
    print_section("步骤 3: 当前配置")

    from config import Config
    config = Config()

    print(f"模型: {config.model_name}")
    print(f"类别数: {config.num_classes}")
    print(f"输入尺寸: {config.img_size}x{config.img_size}")
    print(f"批次大小: {config.batch_size}")
    print(f"训练轮数: {config.num_epochs}")
    print(f"学习率: {config.learning_rate}")
    print(f"数据增强: {'启用' if config.use_augmentation else '禁用'}")
    print(f"测试增强(TTA): {'启用' if config.use_tta else '禁用'}")


def show_next_steps():
    """显示下一步操作"""
    print_section("下一步操作")

    print("所有准备工作已完成！现在可以：\n")
    print("1. 开始训练模型:")
    print("   python train.py\n")
    print("2. 如果已有训练好的模型，进行测试:")
    print("   python test.py\n")
    print("3. 对单张图像进行推理:")
    print("   python inference.py --image path/to/image.jpg --visualize\n")
    print("4. 批量推理:")
    print("   python inference.py --image_dir path/to/images/ --output results.json\n")


def main():
    """主函数"""
    print("""
    ╔═══════════════════════════════════════════════════════════════╗
    ║                   天气图像分类项目 - 快速开始                  ║
    ║                   Weather Image Classification                ║
    ╚═══════════════════════════════════════════════════════════════╝
    """)

    # 检查依赖
    if not check_dependencies():
        print("\n❌ 请先安装依赖包")
        sys.exit(1)

    # 检查数据
    if not check_data():
        print("\n❌ 请先准备数据集")
        sys.exit(1)

    # 显示配置
    show_config()

    # 显示下一步
    show_next_steps()

    print("=" * 80)
    print("准备就绪！祝训练顺利！🚀")
    print("=" * 80)


if __name__ == '__main__':
    main()
