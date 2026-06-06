"""
一键运行脚本 - 从环境检查到开始训练
"""

import subprocess
import sys
import os


def run_command(cmd, description):
    """运行命令并显示输出"""
    print(f"\n{'='*80}")
    print(f"  {description}")
    print('='*80)

    result = subprocess.run(cmd, shell=True, capture_output=False, text=True)
    return result.returncode == 0


def main():
    print("""
╔═══════════════════════════════════════════════════════════════╗
║           天气图像分类项目 - 一键启动                          ║
║           Weather Image Classification - One Click            ║
╚═══════════════════════════════════════════════════════════════╝
    """)

    # 步骤1: 环境检查
    if not run_command("python check_env.py", "步骤1: 环境检查"):
        print("\n⚠️  发现缺失的依赖包")
        print("\n请先安装依赖:")
        print("  pip install torch torchvision timm albumentations")
        print("\n然后重新运行此脚本")
        sys.exit(1)

    # 步骤2: 数据检查
    if not run_command("python start.py", "步骤2: 数据集和配置检查"):
        print("\n❌ 数据集或配置有问题")
        sys.exit(1)

    # 步骤3: 询问是否开始训练
    print("\n" + "="*80)
    print("准备就绪！")
    print("="*80)

    response = input("\n是否立即开始训练? (y/n): ").strip().lower()

    if response == 'y' or response == 'yes':
        print("\n开始训练...")
        run_command("python train.py", "步骤3: 模型训练")
    else:
        print("\n跳过训练。手动运行训练命令:")
        print("  python train.py")
        print("\n训练完成后运行测试:")
        print("  python test.py")


if __name__ == '__main__':
    main()
