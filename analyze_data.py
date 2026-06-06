"""
数据集分析和可视化工具
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter
import json
from tqdm import tqdm
import seaborn as sns

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def analyze_dataset(data_dir='./data/weather_classification'):
    """分析数据集的基本信息"""

    data_path = Path(data_dir)

    if not data_path.exists():
        print(f"错误: 数据目录不存在: {data_dir}")
        return

    print("=" * 80)
    print("数据集分析报告")
    print("=" * 80)

    # 获取所有类别
    classes = sorted([d.name for d in data_path.iterdir() if d.is_dir()])

    print(f"\n类别数量: {len(classes)}")
    print(f"类别名称: {', '.join(classes)}")

    # 统计每个类别的样本数
    class_counts = {}
    all_images = []

    for class_name in classes:
        class_dir = data_path / class_name
        images = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.png')) + list(class_dir.glob('*.jpeg'))
        class_counts[class_name] = len(images)
        all_images.extend([(img, class_name) for img in images])

    total_samples = sum(class_counts.values())

    print(f"\n总样本数: {total_samples}")
    print("\n每个类别的样本数:")
    for class_name, count in class_counts.items():
        percentage = count / total_samples * 100
        print(f"  {class_name}: {count} ({percentage:.2f}%)")

    # 分析图像尺寸
    print("\n分析图像尺寸（采样1000张）...")
    sample_size = min(1000, len(all_images))
    sampled_images = np.random.choice(len(all_images), sample_size, replace=False)

    widths = []
    heights = []
    aspect_ratios = []

    for idx in tqdm(sampled_images):
        img_path, _ = all_images[idx]
        img = cv2.imread(str(img_path))
        if img is not None:
            h, w = img.shape[:2]
            widths.append(w)
            heights.append(h)
            aspect_ratios.append(w / h)

    print(f"\n图像尺寸统计:")
    print(f"  宽度 - 最小: {min(widths)}, 最大: {max(widths)}, 平均: {np.mean(widths):.1f}")
    print(f"  高度 - 最小: {min(heights)}, 最大: {max(heights)}, 平均: {np.mean(heights):.1f}")
    print(f"  宽高比 - 最小: {min(aspect_ratios):.2f}, 最大: {max(aspect_ratios):.2f}, 平均: {np.mean(aspect_ratios):.2f}")

    # 可视化
    visualize_dataset(class_counts, widths, heights, aspect_ratios)

    # 显示样本图像
    show_sample_images(all_images, classes)

    return {
        'classes': classes,
        'class_counts': class_counts,
        'total_samples': total_samples,
        'image_stats': {
            'width_range': [min(widths), max(widths)],
            'height_range': [min(heights), max(heights)],
            'avg_width': float(np.mean(widths)),
            'avg_height': float(np.mean(heights)),
            'avg_aspect_ratio': float(np.mean(aspect_ratios))
        }
    }


def visualize_dataset(class_counts, widths, heights, aspect_ratios):
    """可视化数据集统计信息"""

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. 类别分布
    axes[0, 0].bar(class_counts.keys(), class_counts.values(), color='steelblue')
    axes[0, 0].set_xlabel('类别', fontsize=12)
    axes[0, 0].set_ylabel('样本数', fontsize=12)
    axes[0, 0].set_title('各类别样本数分布', fontsize=14, fontweight='bold')
    axes[0, 0].tick_params(axis='x', rotation=45)
    for i, (k, v) in enumerate(class_counts.items()):
        axes[0, 0].text(i, v + max(class_counts.values())*0.01, str(v), ha='center', fontsize=10)

    # 2. 图像宽度分布
    axes[0, 1].hist(widths, bins=50, color='coral', alpha=0.7, edgecolor='black')
    axes[0, 1].axvline(np.mean(widths), color='red', linestyle='--', linewidth=2, label=f'平均值: {np.mean(widths):.0f}')
    axes[0, 1].set_xlabel('宽度 (像素)', fontsize=12)
    axes[0, 1].set_ylabel('频数', fontsize=12)
    axes[0, 1].set_title('图像宽度分布', fontsize=14, fontweight='bold')
    axes[0, 1].legend()

    # 3. 图像高度分布
    axes[1, 0].hist(heights, bins=50, color='lightgreen', alpha=0.7, edgecolor='black')
    axes[1, 0].axvline(np.mean(heights), color='red', linestyle='--', linewidth=2, label=f'平均值: {np.mean(heights):.0f}')
    axes[1, 0].set_xlabel('高度 (像素)', fontsize=12)
    axes[1, 0].set_ylabel('频数', fontsize=12)
    axes[1, 0].set_title('图像高度分布', fontsize=14, fontweight='bold')
    axes[1, 0].legend()

    # 4. 宽高比分布
    axes[1, 1].hist(aspect_ratios, bins=50, color='plum', alpha=0.7, edgecolor='black')
    axes[1, 1].axvline(np.mean(aspect_ratios), color='red', linestyle='--', linewidth=2, label=f'平均值: {np.mean(aspect_ratios):.2f}')
    axes[1, 1].set_xlabel('宽高比', fontsize=12)
    axes[1, 1].set_ylabel('频数', fontsize=12)
    axes[1, 1].set_title('图像宽高比分布', fontsize=14, fontweight='bold')
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig('./logs/dataset_analysis.png', dpi=300, bbox_inches='tight')
    print(f"\n数据集分析图表已保存到: ./logs/dataset_analysis.png")
    plt.close()


def show_sample_images(all_images, classes, samples_per_class=5):
    """显示每个类别的样本图像"""

    n_classes = len(classes)
    fig, axes = plt.subplots(n_classes, samples_per_class, figsize=(samples_per_class*3, n_classes*3))

    if n_classes == 1:
        axes = axes.reshape(1, -1)

    for i, class_name in enumerate(classes):
        # 获取该类别的图像
        class_images = [img for img, cls in all_images if cls == class_name]

        # 随机采样
        sampled = np.random.choice(len(class_images), min(samples_per_class, len(class_images)), replace=False)

        for j, idx in enumerate(sampled):
            img_path = class_images[idx]
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            axes[i, j].imshow(img)
            axes[i, j].axis('off')

            if j == 0:
                axes[i, j].set_title(f'{class_name}', fontsize=12, fontweight='bold', loc='left')

    plt.tight_layout()
    plt.savefig('./logs/sample_images.png', dpi=150, bbox_inches='tight')
    print(f"样本图像已保存到: ./logs/sample_images.png")
    plt.close()


if __name__ == '__main__':
    # 创建logs目录
    os.makedirs('./logs', exist_ok=True)

    # 分析数据集
    stats = analyze_dataset('./data/weather_classification')

    # 保存统计信息
    if stats:
        with open('./logs/dataset_info.json', 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=4)
        print(f"\n详细统计信息已保存到: ./logs/dataset_info.json")
