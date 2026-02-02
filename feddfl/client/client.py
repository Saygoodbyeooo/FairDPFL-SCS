"""
FairDPFL-SCS 客户端实现
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader


class FairDPFLClient:
    """
    FairDPFL-SCS客户端

    核心功能:
    1. 本地模型训练 (Algorithm 4)
    2. 伪标签生成
    3. 动态学习率调整
    4. 模型微调 (Algorithm 8)
    """

    def __init__(self, client_id, dataset, model_class, model_config,
                 train_config, device='cuda'):
        """
        参数:
            client_id: 客户端唯一标识
            dataset: 本地数据集
            model_class: 模型类
            model_config: 模型配置
            train_config: 训练配置
            device: 计算设备
        """
        self.client_id = client_id
        self.dataset = dataset
        self.model_class = model_class
        self.model_config = model_config
        self.train_config = train_config
        self.device = device

        # 本地模型
        self.local_model = None

        # 个性化模型
        self.personalized_model = None

        # 数据加载器
        self.data_loader = DataLoader(
            dataset,
            batch_size=train_config['batch_size'],
            shuffle=True
        )

    def calculate_diversity(self):
        """
        计算数据多样性（熵）

        diversity_i = -Σ_j p_ij * log(p_ij)
        """
        if hasattr(self.dataset, 'calculate_entropy'):
            return self.dataset.calculate_entropy()

        # 手动计算
        from collections import Counter
        labels = [self.dataset[i][1] for i in range(len(self.dataset))]
        counter = Counter(labels)
        total = len(labels)
        probs = [count / total for count in counter.values()]
        entropy = -sum(p * torch.log(torch.tensor(p + 1e-10)) for p in probs)
        return entropy.item()

    def train_local_model(self, global_model_state, epochs=None, lr=None):
        """
        本地模型训练 (Algorithm 4)

        总损失: L_total = L_true + L_pseudo

        参数:
            global_model_state: 全局模型状态
            epochs: 训练轮数
            lr: 学习率
        """
        epochs = epochs or self.train_config['local_epochs']
        lr = lr or self.train_config['learning_rate']

        # 用全局模型初始化本地模型
        self.local_model = self.model_class(**self.model_config).to(self.device)
        self.local_model.load_state_dict(global_model_state)
        self.local_model.train()

        # 优化器和学习率调度器
        optimizer = optim.SGD(
            self.local_model.parameters(),
            lr=lr,
            momentum=0.9
        )
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=self.train_config['lr_step_size'],
            gamma=self.train_config['lr_gamma']
        )

        criterion = nn.CrossEntropyLoss()

        # 本地训练
        for epoch in range(epochs):
            for batch_idx, (data, target) in enumerate(self.data_loader):
                data, target = data.to(self.device), target.to(self.device)

                optimizer.zero_grad()

                # 前向传播
                output = self.local_model(data)

                # 计算真实损失
                true_loss = criterion(output, target)

                # 生成伪标签
                with torch.no_grad():
                    pseudo_labels = output.argmax(dim=1)

                # 计算伪损失
                pseudo_loss = criterion(output, pseudo_labels)

                # 总损失
                total_loss = true_loss + pseudo_loss

                # 反向传播
                total_loss.backward()
                optimizer.step()

            # 更新学习率
            scheduler.step()

    def get_model_update(self):
        """
        获取模型更新 Δf_i

        返回模型状态字典
        """
        if self.local_model is None:
            raise ValueError("本地模型未训练")

        return {k: v.cpu().clone() for k, v in self.local_model.state_dict().items()}

    def fine_tune(self, global_model_state, epochs=10, lr=0.001):
        """
        微调个性化模型 (Algorithm 8)

        参数:
            global_model_state: 全局模型状态
            epochs: 微调轮数
            lr: 微调学习率
        """
        # 用全局模型初始化个性化模型
        self.personalized_model = self.model_class(**self.model_config).to(self.device)
        self.personalized_model.load_state_dict(global_model_state)
        self.personalized_model.train()

        # 优化器
        optimizer = optim.SGD(
            self.personalized_model.parameters(),
            lr=lr,
            momentum=0.9
        )
        criterion = nn.CrossEntropyLoss()

        # 微调
        for epoch in range(epochs):
            for data, target in self.data_loader:
                data, target = data.to(self.device), target.to(self.device)

                optimizer.zero_grad()
                output = self.personalized_model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

    def evaluate_personalized_model(self, test_loader):
        """评估个性化模型"""
        if self.personalized_model is None:
            raise ValueError("个性化模型未训练")

        self.personalized_model.eval()
        correct = 0
        total = 0
        test_loss = 0
        criterion = nn.CrossEntropyLoss()

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.personalized_model(data)
                test_loss += criterion(output, target).item()
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)

        accuracy = 100. * correct / total
        test_loss /= len(test_loader)

        return accuracy, test_loss
