"""
配置文件：包含所有训练和模型的超参数
"""

class Config:
    # 数据路径
    data_root = './data/weather_classification'  # 数据集根目录
    train_dir = './data/weather_classification'  # 训练集目录（将自动划分）
    val_dir = './data/val'  # 验证集目录（自动生成）
    test_dir = './data/test'  # 测试集目录（自动生成）

    # 数据划分比例
    train_ratio = 0.7  # 训练集比例
    val_ratio = 0.15   # 验证集比例
    test_ratio = 0.15  # 测试集比例

    # 模型参数
    model_name = 'efficientnet_b3'  # 可选: 'efficientnet_b3', 'resnet50', 'convnext_base', 'swin_base_patch4_window7_224'
    num_classes = 6  # 天气类别数量: cloudy, haze, rainy, snow, sunny, thunder
    pretrained = False  # 是否使用预训练权重

    # 训练参数
    img_size = 224  # 输入图像大小
    batch_size = 64  # 批次大小（60000样本，可以使用较大batch）
    num_epochs = 30  # 训练轮数
    learning_rate = 1e-4  # 学习率
    weight_decay = 1e-5  # 权重衰减

    # 优化器和调度器
    optimizer = 'AdamW'  # 优化器类型
    scheduler = 'CosineAnnealingLR'  # 学习率调度器
    warmup_epochs = 3  # 预热轮数
    min_lr = 1e-6  # 最小学习率

    # 数据增强
    use_augmentation = True
    mixup_alpha = 0.2  # Mixup增强参数
    cutmix_alpha = 1.0  # CutMix增强参数

    # 训练设置
    seed = 42  # 随机种子
    num_workers = 4  # 数据加载线程数
    device = 'cuda'  # 训练设备
    save_dir = './checkpoints'  # 模型保存目录
    log_dir = './logs'  # 日志目录

    # 早停参数
    early_stopping_patience = 10

    # 标签平滑
    label_smoothing = 0.1

    # 测试时增强(TTA)
    use_tta = True
    tta_transforms = 5  # TTA次数
