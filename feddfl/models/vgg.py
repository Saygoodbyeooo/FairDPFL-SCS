"""
VGG模型定义
适用于MNIST、CIFAR-10、SVHN等数据集
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VGG(nn.Module):
    """
    VGG-11简化版架构
    根据输入尺寸自动调整池化层数量
    """

    def __init__(self, num_classes=10, input_channels=3, input_size=32):
        super(VGG, self).__init__()

        self.input_size = input_size
        self.num_classes = num_classes

        # 卷积层配置 - 使用GroupNorm替代BatchNorm避免batch size问题
        self.features = self._make_layers(input_channels, input_size)

        # 计算全连接层输入维度
        fc_input_dim = self._calculate_fc_input_dim(input_channels, input_size)

        # 全连接层
        self.classifier = nn.Sequential(
            nn.Linear(fc_input_dim, 4096),
            nn.ReLU(True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(True),
            nn.Dropout(0.5),
            nn.Linear(4096, num_classes)
        )

    def _calculate_fc_input_dim(self, input_channels, input_size):
        """计算全连接层输入维度"""
        with torch.no_grad():
            # 使用eval模式避免BatchNorm/GroupNorm的统计问题
            self.features.eval()
            # batch=2避免维度问题
            dummy_input = torch.zeros(2, input_channels, input_size, input_size)
            dummy_output = self.features(dummy_input)
            fc_input_dim = dummy_output.view(dummy_output.size(0), -1).size(1)
            self.features.train()
            return fc_input_dim

    def _make_layers(self, input_channels, input_size):
        """构建卷积层"""
        layers = []
        # 根据输入尺寸调整配置
        if input_size <= 28:
            cfg = [64, 128, 256, 512]  # 4层卷积，3次池化
        else:
            cfg = [64, 128, 256, 256, 512, 512]  # 6层卷积，5次池化

        in_channels = input_channels
        for i, out_channels in enumerate(cfg):
            layers += [
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.GroupNorm(1, out_channels),  # 使用GroupNorm替代BatchNorm
                nn.ReLU(True),
            ]
            # 不是所有层都加池化
            if input_size <= 28:
                # MNIST: 前3层加池化
                if i < 3:
                    layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                # 大图像: 前5层加池化
                if i < 5:
                    layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            in_channels = out_channels

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def get_weights(self):
        """获取模型权重（用于联邦聚合）"""
        return {k: v.cpu() for k, v in self.state_dict().items()}

    def set_weights(self, weights):
        """设置模型权重"""
        self.load_state_dict(weights)
