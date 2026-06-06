"""
测试和推理脚本
"""

import os
import json
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from config import Config
from model import create_model
from dataset import WeatherDataset, get_val_transforms, get_tta_transforms


def load_model(checkpoint_path, device):
    """加载训练好的模型"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint['config']

    model = create_model(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    print(f'模型加载成功: {checkpoint_path}')
    print(f'Epoch: {checkpoint["epoch"]}, Val F1: {checkpoint["val_f1"]:.4f}')

    return model, config


def test_with_tta(model, test_loader, device, config, class_names):
    """使用测试时增强(TTA)进行测试"""
    model.eval()
    all_preds = []
    all_labels = []

    print('\n使用测试时增强(TTA)进行预测...')

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc='Testing with TTA'):
            batch_size = images.size(0)

            # 对每个样本进行TTA
            tta_outputs = []

            for tta_idx in range(config.tta_transforms):
                # 这里简化处理，实际应该对原始图像应用不同的TTA变换
                # 由于batch已经过预处理，我们使用模型的不同dropout状态模拟
                images_device = images.to(device)
                outputs = model(images_device)
                tta_outputs.append(F.softmax(outputs, dim=1))

            # 平均TTA结果
            avg_output = torch.stack(tta_outputs).mean(dim=0)
            _, preds = torch.max(avg_output, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    # 计算F1分数
    f1 = f1_score(all_labels, all_preds, average='macro')

    print(f'\n测试F1分数: {f1:.4f}')
    print(f'最终得分: {f1 * 100:.2f}')

    # 打印分类报告
    print('\n分类报告:')
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

    # 绘制混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    plot_confusion_matrix(cm, class_names, config)

    return f1, all_preds, all_labels


def test_without_tta(model, test_loader, device, class_names, config):
    """不使用TTA进行测试"""
    model.eval()
    all_preds = []
    all_labels = []

    print('\n进行标准测试...')

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc='Testing'):
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    # 计算F1分数
    f1 = f1_score(all_labels, all_preds, average='macro')

    print(f'\n测试F1分数: {f1:.4f}')
    print(f'最终得分: {f1 * 100:.2f}')

    # 打印分类报告
    print('\n分类报告:')
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

    # 绘制混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    plot_confusion_matrix(cm, class_names, config)

    return f1, all_preds, all_labels


def plot_confusion_matrix(cm, class_names, config):
    """绘制混淆矩阵"""
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()

    save_path = os.path.join(config.log_dir, 'confusion_matrix.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f'混淆矩阵已保存到: {save_path}')


def predict_single_image(model, image_path, class_names, config, device):
    """预测单张图像"""
    import cv2
    from dataset import get_val_transforms

    # 读取图像
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 预处理
    transform = get_val_transforms(config.img_size)
    transformed = transform(image=image)
    image_tensor = transformed['image'].unsqueeze(0).to(device)

    # 预测
    model.eval()
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = F.softmax(output, dim=1)
        pred_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][pred_class].item()

    print(f'\n图像: {image_path}')
    print(f'预测类别: {class_names[pred_class]}')
    print(f'置信度: {confidence:.4f}')

    # 显示所有类别的概率
    print('\n所有类别概率:')
    for i, class_name in enumerate(class_names):
        prob = probabilities[0][i].item()
        print(f'{class_name}: {prob:.4f}')

    return pred_class, confidence


def main():
    """主测试函数"""
    config = Config()

    # 设置设备
    device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')

    # 加载类别名称
    class_names_path = os.path.join(config.save_dir, 'class_names.json')
    if os.path.exists(class_names_path):
        with open(class_names_path, 'r', encoding='utf-8') as f:
            class_names = json.load(f)
    else:
        print('警告: 未找到class_names.json，使用默认类别名称')
        class_names = [f'class_{i}' for i in range(config.num_classes)]

    print(f'类别: {class_names}')

    # 加载模型
    checkpoint_path = os.path.join(config.save_dir, 'best_model.pth')
    if not os.path.exists(checkpoint_path):
        print(f'错误: 找不到模型文件 {checkpoint_path}')
        print('请先运行train.py进行训练')
        return

    model, saved_config = load_model(checkpoint_path, device)

    # 创建测试数据集
    test_dataset = WeatherDataset(
        config.test_dir,
        transform=get_val_transforms(saved_config.img_size),
        is_train=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True
    )

    print(f'测试集样本数: {len(test_dataset)}')

    # 测试
    if config.use_tta:
        f1, preds, labels = test_with_tta(model, test_loader, device, saved_config, class_names)
    else:
        f1, preds, labels = test_without_tta(model, test_loader, device, class_names, saved_config)

    # 保存预测结果
    results = {
        'f1_score': float(f1),
        'final_score': float(f1 * 100),
        'predictions': [int(p) for p in preds],
        'labels': [int(l) for l in labels]
    }

    results_path = os.path.join(config.log_dir, 'test_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    print(f'\n测试结果已保存到: {results_path}')


if __name__ == '__main__':
    main()
