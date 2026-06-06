"""
数据预处理脚本：划分训练集、验证集和测试集
"""

import os
import shutil
import random
from pathlib import Path
from tqdm import tqdm
import json

from config import Config


def split_dataset(config):
    """将数据集划分为训练集、验证集和测试集"""

    print("=" * 80)
    print("数据集划分工具")
    print("=" * 80)

    source_dir = Path(config.data_root)

    if not source_dir.exists():
        print(f"错误: 源数据目录不存在: {source_dir}")
        return

    # 获取所有类别
    classes = [d.name for d in source_dir.iterdir() if d.is_dir()]
    classes.sort()

    print(f"\n找到 {len(classes)} 个类别: {', '.join(classes)}")

    # 创建目标目录
    output_base = Path('./data')
    train_dir = output_base / 'train'
    val_dir = output_base / 'val'
    test_dir = output_base / 'test'

    for split_dir in [train_dir, val_dir, test_dir]:
        split_dir.mkdir(parents=True, exist_ok=True)
        for class_name in classes:
            (split_dir / class_name).mkdir(exist_ok=True)

    # 统计信息
    stats = {
        'classes': classes,
        'total': 0,
        'train': 0,
        'val': 0,
        'test': 0,
        'per_class': {}
    }

    print("\n开始划分数据集...")
    print(f"训练集: {config.train_ratio*100:.0f}%, 验证集: {config.val_ratio*100:.0f}%, 测试集: {config.test_ratio*100:.0f}%")
    print("-" * 80)

    # 处理每个类别
    for class_name in classes:
        class_dir = source_dir / class_name

        # 获取所有图像文件
        image_files = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.png')) + list(class_dir.glob('*.jpeg'))

        if not image_files:
            print(f"警告: 类别 {class_name} 中没有找到图像文件")
            continue

        # 随机打乱
        random.shuffle(image_files)

        total_images = len(image_files)
        train_count = int(total_images * config.train_ratio)
        val_count = int(total_images * config.val_ratio)

        # 划分数据
        train_files = image_files[:train_count]
        val_files = image_files[train_count:train_count + val_count]
        test_files = image_files[train_count + val_count:]

        # 复制文件
        print(f"\n{class_name}:")
        print(f"  总数: {total_images}, 训练: {len(train_files)}, 验证: {len(val_files)}, 测试: {len(test_files)}")

        for img_file in tqdm(train_files, desc=f"  复制训练集"):
            shutil.copy2(img_file, train_dir / class_name / img_file.name)

        for img_file in tqdm(val_files, desc=f"  复制验证集"):
            shutil.copy2(img_file, val_dir / class_name / img_file.name)

        for img_file in tqdm(test_files, desc=f"  复制测试集"):
            shutil.copy2(img_file, test_dir / class_name / img_file.name)

        # 更新统计信息
        stats['per_class'][class_name] = {
            'total': total_images,
            'train': len(train_files),
            'val': len(val_files),
            'test': len(test_files)
        }

        stats['total'] += total_images
        stats['train'] += len(train_files)
        stats['val'] += len(val_files)
        stats['test'] += len(test_files)

    # 保存统计信息
    stats_file = output_base / 'dataset_stats.json'
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=4)

    print("\n" + "=" * 80)
    print("数据集划分完成！")
    print("=" * 80)
    print(f"\n总体统计:")
    print(f"  总样本数: {stats['total']}")
    print(f"  训练集: {stats['train']} ({stats['train']/stats['total']*100:.1f}%)")
    print(f"  验证集: {stats['val']} ({stats['val']/stats['total']*100:.1f}%)")
    print(f"  测试集: {stats['test']} ({stats['test']/stats['total']*100:.1f}%)")
    print(f"\n统计信息已保存到: {stats_file}")
    print(f"\n数据集目录:")
    print(f"  训练集: {train_dir}")
    print(f"  验证集: {val_dir}")
    print(f"  测试集: {test_dir}")


if __name__ == '__main__':
    # 设置随机种子
    random.seed(42)

    config = Config()
    split_dataset(config)
