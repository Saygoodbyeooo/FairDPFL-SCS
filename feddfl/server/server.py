"""
FairDPFL-SCS 服务器实现
"""

import torch
import numpy as np
from collections import defaultdict


class FairDPFLServer:
    """
    FairDPFL-SCS服务器

    核心功能:
    1. 全局模型管理
    2. 战略客户端选择 (Algorithm 6)
    3. 模型聚合 (Algorithm 5)
    """

    def __init__(self, model_class, model_config, fairness_config, device='cuda'):
        """
        参数:
            model_class: 模型类 (CNN, VGG, MLP)
            model_config: 模型配置
            fairness_config: 公平性配置 {alpha, beta}
            device: 计算设备
        """
        self.device = device
        self.model_class = model_class
        self.model_config = model_config
        self.fairness_config = fairness_config

        # 初始化全局模型
        self.global_model = model_class(**model_config).to(device)

        # 客户端参与历史
        self.participation_history = defaultdict(int)

        # 训练历史
        self.history = {
            'global_accuracy': [],
            'global_loss': [],
            'selected_clients': [],
            'fairness_scores': []
        }

    def select_clients(self, round_num, clients, num_select):
        """
        战略客户端选择 (Algorithm 6)

        公平性分数: score_i = α * diversity_i + β * (1 - frequency_i)

        参数:
            round_num: 当前轮次
            clients: 所有客户端列表
            num_select: 要选择客户端数量

        返回:
            selected_clients: 被选中的客户端ID列表
        """
        alpha = self.fairness_config['alpha']
        beta = self.fairness_config['beta']

        scores = []
        for client in clients:
            client_id = client.client_id

            # 计算数据多样性 (熵)
            diversity = client.calculate_diversity()

            # 计算参与频率
            total_rounds = max(1, round_num)
            frequency = self.participation_history[client_id] / total_rounds

            # 计算公平性分数
            score = alpha * diversity + beta * (1 - frequency)
            scores.append((client_id, score))

        # 按分数降序排序
        scores.sort(key=lambda x: x[1], reverse=True)

        # 选择前num_select个客户端
        selected_clients = [client_id for client_id, _ in scores[:num_select]]

        # 更新参与历史
        for client_id in selected_clients:
            self.participation_history[client_id] += 1

        # 记录历史
        self.history['selected_clients'].append(selected_clients)
        self.history['fairness_scores'].append(scores[:num_select])

        return selected_clients

    def aggregate_updates(self, local_updates, global_model_state_before):
        """
        聚合本地模型更新 (Algorithm 5)

        F_t = F_{t-1} + (1/|S_t|) * Σ Δf_i^t

        其中 Δf_i^t = f_i^t - F_{t-1}

        参数:
            local_updates: 本地模型更新列表 (训练后的本地模型状态)
            global_model_state_before: 训练前的全局模型状态 F_{t-1}
        """
        if not local_updates:
            return

        num_updates = len(local_updates)

        # 计算平均更新 Δf = (1/|S_t|) * Σ (f_i^t - F_{t-1})
        averaged_update = {}
        for key in global_model_state_before.keys():
            # 计算每个客户端的更新差值并求平均
            delta_sum = sum(
                (local_update[key] - global_model_state_before[key].cpu())
                for local_update in local_updates
            )
            averaged_update[key] = delta_sum / num_updates

        # 更新全局模型: F_t = F_{t-1} + Δf
        new_global_state = {}
        for key in global_model_state_before.keys():
            new_global_state[key] = global_model_state_before[key].cpu() + averaged_update[key]

        # 加载更新后的全局模型
        self.global_model.load_state_dict(new_global_state)

    def get_global_model_state(self):
        """获取全局模型状态（用于发送给客户端）"""
        return {k: v.cpu().clone() for k, v in self.global_model.state_dict().items()}

    def evaluate_global_model(self, test_loader, criterion):
        """
        评估全局模型 (Algorithm 7)

        返回:
            accuracy: 测试准确率
            loss: 测试损失
        """
        self.global_model.eval()
        test_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.global_model(data)
                test_loss += criterion(output, target).item()
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)

        accuracy = 100. * correct / total
        test_loss /= len(test_loader)

        # 记录历史
        self.history['global_accuracy'].append(accuracy)
        self.history['global_loss'].append(test_loss)

        return accuracy, test_loss
