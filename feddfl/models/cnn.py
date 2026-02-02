"""
CNN模型定义
适用于MNIST、FashionMNIST等灰度图像数据集
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):
    """
    卷积神经网络架构

    架构:
    Conv(1,32) -> MaxPool -> Conv(32,64) -> MaxPool ->
    Dropout -> FC(3136,128) -> Dropout -> FC(128,10)
    """

    def __init__(self, num_classes=10, input_channels=1):
        super(CNN, self).__init__()

        # 卷积层
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)

        # 批归一化
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)

        # 池化层
        self.pool = nn.MaxPool2d(2, 2)

        # Dropout层
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)

        # 计算全连接层输入维度
        # 对于28x28输入: 64 * 7 * 7 = 3136
        # 对于32x32输入: 64 * 8 * 8 = 4096
        self.fc_input_dim = 64 * 7 * 7 if input_channels == 1 else 64 * 8 * 8

        # 全连接层
        self.fc1 = nn.Linear(self.fc_input_dim, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        # 卷积块1: [B, C, H, W] -> [B, 32, H/2, W/2]
        x = self.pool(F.relu(self.bn1(self.conv1(x))))

        # 卷积块2: [B, 32, H/2, W/2] -> [B, 64, H/4, W/4]
        x = self.pool(F.relu(self.bn2(self.conv2(x))))

        # Dropout
        x = self.dropout1(x)

        # 展平
        x = torch.flatten(x, 1)

        # 全连接层
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)

        return x

    def get_weights(self):
        """获取模型权重（用于联邦聚合）"""
        return {k: v.cpu() for k, v in self.state_dict().items()}

    def set_weights(self, weights):
        """设置模型权重"""
        self.load_state_dict(weights)
