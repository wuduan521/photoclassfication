"""
模型定义模块
"""

import torch
import torch.nn as nn
import timm


class WeatherClassifier(nn.Module):
    """天气分类模型"""

    def __init__(self, model_name='efficientnet_b3', num_classes=4, pretrained=True):
        """
        Args:
            model_name: 预训练模型名称
            num_classes: 分类类别数
            pretrained: 是否使用预训练权重
        """
        super(WeatherClassifier, self).__init__()

        # 加载预训练模型
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,  # 移除分类头
            global_pool=''  # 移除全局池化
        )

        # 获取特征维度
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            features = self.backbone(dummy_input)
            if len(features.shape) == 4:
                num_features = features.shape[1]
            else:
                num_features = features.shape[-1]

        # 自定义分类头
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        # 提取特征
        features = self.backbone(x)

        # 如果是4维特征图，进行全局池化
        if len(features.shape) == 4:
            features = self.global_pool(features)
            features = features.flatten(1)

        # 分类
        output = self.classifier(features)
        return output


def create_model(config):
    """创建模型"""
    model = WeatherClassifier(
        model_name=config.model_name,
        num_classes=config.num_classes,
        pretrained=config.pretrained
    )
    return model


# 支持的模型列表
SUPPORTED_MODELS = [
    'efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2', 'efficientnet_b3',
    'efficientnet_b4', 'efficientnet_b5', 'efficientnet_b6', 'efficientnet_b7',
    'resnet50', 'resnet101', 'resnet152',
    'convnext_tiny', 'convnext_small', 'convnext_base', 'convnext_large',
    'swin_base_patch4_window7_224', 'swin_large_patch4_window7_224',
    'vit_base_patch16_224', 'vit_large_patch16_224',
    'maxvit_base_tf_224', 'coatnet_2_rw_224',
]


if __name__ == '__main__':
    # 测试模型
    from config import Config
    config = Config()

    model = create_model(config)
    print(f"模型: {config.model_name}")
    print(f"参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # 测试前向传播
    x = torch.randn(2, 3, 224, 224)
    output = model(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
