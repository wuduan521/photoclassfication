"""
项目启动检查脚本
"""

import os
import sys


def check_data():
    """检查数据集是否存在"""
    print("\n" + "=" * 80)
    print("数据集检查")
    print("=" * 80)

    train_dir = './data/train'
    val_dir = './data/val'
    test_dir = './data/test'

    if not all([os.path.exists(train_dir), os.path.exists(val_dir), os.path.exists(test_dir)]):
        print("\n[错误] 数据集未划分")
        print("请先运行: python prepare_data.py")
        return False

    # 统计样本数
    classes = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
    train_count = sum([len(os.listdir(os.path.join(train_dir, c))) for c in classes])
    val_count = sum([len(os.listdir(os.path.join(val_dir, c))) for c in classes])
    test_count = sum([len(os.listdir(os.path.join(test_dir, c))) for c in classes])

    print(f"\n[成功] 数据集已准备好")
    print(f"  类别: {', '.join(classes)}")
    print(f"  训练集: {train_count} 张")
    print(f"  验证集: {val_count} 张")
    print(f"  测试集: {test_count} 张")
    return True


def show_config():
    """显示当前配置"""
    print("\n" + "=" * 80)
    print("当前配置")
    print("=" * 80)

    try:
        from config import Config
        config = Config()

        print(f"\n  模型: {config.model_name}")
        print(f"  类别数: {config.num_classes}")
        print(f"  输入尺寸: {config.img_size}x{config.img_size}")
        print(f"  批次大小: {config.batch_size}")
        print(f"  训练轮数: {config.num_epochs}")
        print(f"  学习率: {config.learning_rate}")
    except Exception as e:
        print(f"\n[错误] 无法加载配置: {e}")


def show_commands():
    """显示可用命令"""
    print("\n" + "=" * 80)
    print("可用命令")
    print("=" * 80)

    commands = [
        ("python train.py", "开始训练模型"),
        ("python test.py", "测试已训练的模型"),
        ("python inference.py --image <path>", "单图推理"),
        ("python inference.py --image_dir <dir>", "批量推理"),
    ]

    print()
    for cmd, desc in commands:
        print(f"  {cmd:45} # {desc}")


def main():
    """主函数"""
    print("\n" + "=" * 80)
    print("天气图像分类项目 - 快速开始")
    print("Weather Image Classification - Quick Start")
    print("=" * 80)

    # 检查数据
    if not check_data():
        print("\n[提示] 请先运行数据准备脚本")
        sys.exit(1)

    # 显示配置
    show_config()

    # 显示命令
    show_commands()

    print("\n" + "=" * 80)
    print("准备就绪！开始训练吧！")
    print("=" * 80 + "\n")


if __name__ == '__main__':
    main()
