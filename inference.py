"""
单图推理脚本
"""

import os
import sys
import json
import argparse
import cv2
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image

from config import Config
from model import create_model
from dataset import get_val_transforms


def load_model(checkpoint_path, device):
    """加载训练好的模型"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint['config']

    model = create_model(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    return model, config


def predict_image(model, image_path, class_names, config, device):
    """预测单张图像"""
    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        print(f'错误: 无法读取图像 {image_path}')
        return None, None

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 预处理
    transform = get_val_transforms(config.img_size)
    transformed = transform(image=image_rgb)
    image_tensor = transformed['image'].unsqueeze(0).to(device)

    # 预测
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = F.softmax(output, dim=1)
        pred_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][pred_class].item()

    return pred_class, probabilities[0].cpu().numpy()


def visualize_prediction(image_path, pred_class, probabilities, class_names):
    """可视化预测结果"""
    # 读取并显示图像
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # 显示图像
    axes[0].imshow(image)
    axes[0].axis('off')
    axes[0].set_title(f'预测: {class_names[pred_class]} ({probabilities[pred_class]:.2%})',
                     fontsize=14, fontweight='bold')

    # 显示概率分布
    colors = ['red' if i == pred_class else 'steelblue' for i in range(len(class_names))]
    axes[1].barh(class_names, probabilities, color=colors)
    axes[1].set_xlabel('概率', fontsize=12)
    axes[1].set_title('所有类别预测概率', fontsize=14)
    axes[1].set_xlim([0, 1])

    # 添加数值标签
    for i, (prob, name) in enumerate(zip(probabilities, class_names)):
        axes[1].text(prob + 0.01, i, f'{prob:.2%}', va='center', fontsize=10)

    plt.tight_layout()

    # 保存结果
    save_path = image_path.rsplit('.', 1)[0] + '_prediction.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'可视化结果已保存到: {save_path}')

    plt.show()


def batch_predict(model, image_dir, class_names, config, device, output_file=None):
    """批量预测目录中的所有图像"""
    results = []

    # 获取所有图像文件
    image_files = [f for f in os.listdir(image_dir)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

    print(f'\n找到 {len(image_files)} 张图像')

    for img_file in image_files:
        img_path = os.path.join(image_dir, img_file)
        pred_class, probabilities = predict_image(model, img_path, class_names, config, device)

        if pred_class is not None:
            result = {
                'image': img_file,
                'predicted_class': class_names[pred_class],
                'confidence': float(probabilities[pred_class]),
                'probabilities': {name: float(prob) for name, prob in zip(class_names, probabilities)}
            }
            results.append(result)

            print(f'{img_file}: {class_names[pred_class]} ({probabilities[pred_class]:.2%})')

    # 保存结果
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=4)
        print(f'\n批量预测结果已保存到: {output_file}')

    return results


def main():
    parser = argparse.ArgumentParser(description='天气图像分类推理')
    parser.add_argument('--image', type=str, help='单张图像路径')
    parser.add_argument('--image_dir', type=str, help='图像目录路径（批量预测）')
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/best_model.pth',
                       help='模型checkpoint路径')
    parser.add_argument('--output', type=str, help='输出结果文件路径（用于批量预测）')
    parser.add_argument('--visualize', action='store_true', help='是否可视化结果')
    parser.add_argument('--device', type=str, default='cuda', help='运行设备')

    args = parser.parse_args()

    # 检查参数
    if not args.image and not args.image_dir:
        print('错误: 请指定--image或--image_dir')
        parser.print_help()
        return

    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')

    # 加载类别名称
    config = Config()
    class_names_path = os.path.join(config.save_dir, 'class_names.json')
    if os.path.exists(class_names_path):
        with open(class_names_path, 'r', encoding='utf-8') as f:
            class_names = json.load(f)
    else:
        print('警告: 未找到class_names.json，使用默认类别名称')
        class_names = [f'class_{i}' for i in range(config.num_classes)]

    # 加载模型
    if not os.path.exists(args.checkpoint):
        print(f'错误: 找不到模型文件 {args.checkpoint}')
        return

    print(f'加载模型: {args.checkpoint}')
    model, saved_config = load_model(args.checkpoint, device)
    print('模型加载成功')

    # 单图预测
    if args.image:
        if not os.path.exists(args.image):
            print(f'错误: 图像文件不存在 {args.image}')
            return

        print(f'\n预测图像: {args.image}')
        pred_class, probabilities = predict_image(model, args.image, class_names, saved_config, device)

        if pred_class is not None:
            print(f'\n预测结果:')
            print(f'类别: {class_names[pred_class]}')
            print(f'置信度: {probabilities[pred_class]:.4f}')
            print(f'\n所有类别概率:')
            for i, (name, prob) in enumerate(zip(class_names, probabilities)):
                print(f'  {name}: {prob:.4f}')

            if args.visualize:
                visualize_prediction(args.image, pred_class, probabilities, class_names)

    # 批量预测
    elif args.image_dir:
        if not os.path.exists(args.image_dir):
            print(f'错误: 目录不存在 {args.image_dir}')
            return

        output_file = args.output or os.path.join(args.image_dir, 'predictions.json')
        batch_predict(model, args.image_dir, class_names, saved_config, device, output_file)


if __name__ == '__main__':
    main()
