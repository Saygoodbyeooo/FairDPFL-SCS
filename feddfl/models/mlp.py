"""
MLP模型定义
多层感知机，适用于简单数据集
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """
    多层感知机架构

    架构:
    FC(784,512) -> FC(512,256) -> FC(256,128) -> FC(128,10)
    """

    def __init__(self, num_classes=10, input_channels=1, input_size=28):
        super(MLP, self).__init__()

        # 计算输入维度
        self.input_dim = input_channels * input_size * input_size

        # 全连接层
        self.fc1 = nn.Linear(self.input_dim, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, num_classes)

        # Dropout
        self.dropout1 = nn.Dropout(0.2)
        self.dropout2 = nn.Dropout(0.3)

    def forward(self, x):
        # 展平输入
        x = torch.flatten(x, 1)

        # 全连接层
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = F.relu(self.fc3(x))
        x = self.fc4(x)

        return x

    def get_weights(self):
        """获取模型权重（用于联邦聚合）"""
        return {k: v.cpu() for k, v in self.state_dict().items()}

    def set_weights(self, weights):
        """设置模型权重"""
        self.load_state_dict(weights)
