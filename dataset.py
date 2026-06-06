"""
数据集加载和预处理模块
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2


class WeatherDataset(Dataset):
    """天气图像数据集类"""

    def __init__(self, data_dir, transform=None, is_train=True):
        """
        Args:
            data_dir: 数据目录路径
            transform: 数据增强变换
            is_train: 是否为训练模式
        """
        self.data_dir = data_dir
        self.transform = transform
        self.is_train = is_train

        # 加载图像路径和标签
        self.samples = []
        self.classes = []

        if os.path.exists(data_dir):
            # 假设数据目录结构为: data_dir/class_name/image.jpg
            self.classes = sorted([d for d in os.listdir(data_dir)
                                 if os.path.isdir(os.path.join(data_dir, d))])
            self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}

            for class_name in self.classes:
                class_dir = os.path.join(data_dir, class_name)
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        img_path = os.path.join(class_dir, img_name)
                        self.samples.append((img_path, self.class_to_idx[class_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        # 读取图像
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 应用变换
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']

        return image, label


def get_train_transforms(img_size=224):
    """训练集数据增强"""
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.RandomRotate90(p=0.3),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=30, p=0.5),
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0)),
            A.GaussianBlur(blur_limit=(3, 5)),
            A.MotionBlur(blur_limit=5),
        ], p=0.3),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2),
            A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20),
            A.RandomGamma(gamma_limit=(80, 120)),
        ], p=0.4),
        A.OneOf([
            A.CoarseDropout(max_holes=8, max_height=32, max_width=32, p=0.5),
            A.GridDistortion(p=0.3),
        ], p=0.3),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ])


def get_val_transforms(img_size=224):
    """验证集/测试集数据增强"""
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ])


def get_tta_transforms(img_size=224):
    """测试时增强(TTA)变换列表"""
    tta_list = [
        # 原始图像
        A.Compose([
            A.Resize(img_size, img_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]),
        # 水平翻转
        A.Compose([
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=1.0),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]),
        # 中心裁剪
        A.Compose([
            A.Resize(int(img_size * 1.1), int(img_size * 1.1)),
            A.CenterCrop(img_size, img_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]),
        # 轻微旋转
        A.Compose([
            A.Resize(img_size, img_size),
            A.Rotate(limit=10, p=1.0),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]),
        # 亮度调整
        A.Compose([
            A.Resize(img_size, img_size),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=1.0),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]),
    ]
    return tta_list


def create_dataloaders(config):
    """创建数据加载器"""

    # 创建数据集
    train_dataset = WeatherDataset(
        config.train_dir,
        transform=get_train_transforms(config.img_size),
        is_train=True
    )

    val_dataset = WeatherDataset(
        config.val_dir,
        transform=get_val_transforms(config.img_size),
        is_train=False
    )

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, train_dataset.classes
