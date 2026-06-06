"""
训练脚本
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from tqdm import tqdm
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import json

from config import Config
from model import create_model
from dataset import create_dataloaders


def set_seed(seed):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def mixup_data(x, y, alpha=1.0):
    """Mixup数据增强"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Mixup损失函数"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def train_epoch(model, train_loader, criterion, optimizer, device, config, epoch):
    """训练一个epoch"""
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{config.num_epochs} [Train]')

    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        # Mixup增强
        if config.use_augmentation and config.mixup_alpha > 0 and random.random() > 0.5:
            images, labels_a, labels_b, lam = mixup_data(images, labels, config.mixup_alpha)

            optimizer.zero_grad()
            outputs = model(images)
            loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
        else:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        # 统计预测结果
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    epoch_loss = running_loss / len(train_loader)
    epoch_f1 = f1_score(all_labels, all_preds, average='macro')

    return epoch_loss, epoch_f1


def validate_epoch(model, val_loader, criterion, device, epoch, config):
    """验证一个epoch"""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    pbar = tqdm(val_loader, desc=f'Epoch {epoch}/{config.num_epochs} [Val]')

    with torch.no_grad():
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()

            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    epoch_loss = running_loss / len(val_loader)
    epoch_f1 = f1_score(all_labels, all_preds, average='macro')

    return epoch_loss, epoch_f1, all_preds, all_labels


def train_model(config):
    """训练模型主函数"""

    # 设置随机种子
    set_seed(config.seed)

    # 创建保存目录
    os.makedirs(config.save_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)

    # 设置设备
    device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')

    # 创建数据加载器
    print('创建数据加载器...')
    train_loader, val_loader, class_names = create_dataloaders(config)
    print(f'训练集样本数: {len(train_loader.dataset)}')
    print(f'验证集样本数: {len(val_loader.dataset)}')
    print(f'类别: {class_names}')

    # 更新类别数
    config.num_classes = len(class_names)

    # 保存类别名称
    with open(os.path.join(config.save_dir, 'class_names.json'), 'w', encoding='utf-8') as f:
        json.dump(class_names, f, ensure_ascii=False, indent=4)

    # 创建模型
    print(f'创建模型: {config.model_name}')
    model = create_model(config)
    model = model.to(device)

    # 损失函数
    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)

    # 优化器
    if config.optimizer == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    elif config.optimizer == 'AdamW':
        optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    else:
        optimizer = optim.SGD(model.parameters(), lr=config.learning_rate, momentum=0.9, weight_decay=config.weight_decay)

    # 学习率调度器
    if config.scheduler == 'CosineAnnealingLR':
        scheduler = CosineAnnealingLR(optimizer, T_max=config.num_epochs, eta_min=config.min_lr)
    elif config.scheduler == 'StepLR':
        scheduler = StepLR(optimizer, step_size=10, gamma=0.1)
    else:
        scheduler = None

    # 训练历史记录
    history = {
        'train_loss': [],
        'train_f1': [],
        'val_loss': [],
        'val_f1': []
    }

    best_f1 = 0.0
    patience_counter = 0

    # 训练循环
    print('\n开始训练...')
    for epoch in range(1, config.num_epochs + 1):
        # 训练
        train_loss, train_f1 = train_epoch(model, train_loader, criterion, optimizer, device, config, epoch)

        # 验证
        val_loss, val_f1, val_preds, val_labels = validate_epoch(model, val_loader, criterion, device, epoch, config)

        # 更新学习率
        if scheduler:
            scheduler.step()

        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_f1'].append(train_f1)
        history['val_loss'].append(val_loss)
        history['val_f1'].append(val_f1)

        # 打印信息
        print(f'\nEpoch {epoch}/{config.num_epochs}:')
        print(f'Train Loss: {train_loss:.4f}, Train F1: {train_f1:.4f}')
        print(f'Val Loss: {val_loss:.4f}, Val F1: {val_f1:.4f}')
        print(f'Learning Rate: {optimizer.param_groups[0]["lr"]:.6f}')

        # 保存最佳模型
        if val_f1 > best_f1:
            best_f1 = val_f1
            patience_counter = 0

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
                'config': config,
            }, os.path.join(config.save_dir, 'best_model.pth'))

            print(f'保存最佳模型 (F1: {best_f1:.4f})')

            # 打印分类报告
            print('\n分类报告:')
            print(classification_report(val_labels, val_preds, target_names=class_names, digits=4))
        else:
            patience_counter += 1

        # 早停
        if patience_counter >= config.early_stopping_patience:
            print(f'\n早停触发! 验证F1已经{config.early_stopping_patience}个epoch没有提升')
            break

        print('-' * 80)

    # 保存最后一个模型
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_f1': val_f1,
        'config': config,
    }, os.path.join(config.save_dir, 'last_model.pth'))

    # 绘制训练曲线
    plot_history(history, config)

    print(f'\n训练完成! 最佳验证F1: {best_f1:.4f}')
    print(f'最终得分: {best_f1 * 100:.2f}')

    return model, history


def plot_history(history, config):
    """绘制训练历史曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # 损失曲线
    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True)

    # F1曲线
    axes[1].plot(history['train_f1'], label='Train F1')
    axes[1].plot(history['val_f1'], label='Val F1')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('F1 Score')
    axes[1].set_title('Training and Validation F1 Score')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(config.log_dir, 'training_history.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f'训练曲线已保存到: {os.path.join(config.log_dir, "training_history.png")}')


if __name__ == '__main__':
    config = Config()
    train_model(config)
