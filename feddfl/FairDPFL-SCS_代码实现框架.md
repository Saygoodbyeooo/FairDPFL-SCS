# FairDPFL-SCS 代码实现框架

## 完整可运行的代码结构

### 1. 项目配置文件 (configs/config.yaml)

```yaml
# 联邦学习配置
federated:
  num_clients: 100                    # 客户端总数
  num_rounds: 100                     # 训练轮数
  clients_per_round: 10               # 每轮选择的客户端数 (10%)
  
# 模型配置
model:
  name: "CNN"                         # 可选: CNN, VGG, MLP
  num_classes: 10                     # 类别数
  input_channels: 1                   # 输入通道数 (MNIST=1, SVHN=3)
  
# 训练配置
training:
  local_epochs: 50                    # 本地训练轮数
  batch_size: 32                      # 批次大小
  learning_rate: 0.01                 # 初始学习率
  lr_step_size: 1                     # 学习率调度步长
  lr_gamma: 0.99                      # 学习率衰减率
  
# 数据配置
data:
  dataset: "MNIST"                    # 可选: MNIST, FashionMNIST, SVHN
  data_dir: "./data"
  non_iid: true                       # 是否使用非IID分布
  dirichlet_alpha: 0.5                # Dirichlet分布参数
  
# 公平性配置
fairness:
  alpha: 0.5                          # 多样性权重
  beta: 0.5                           # 频率权重
  
# 系统配置
system:
  device: "cuda"                      # cuda 或 cpu
  random_seed: 42
  log_interval: 10                    # 日志打印间隔
```

---

### 2. 模型定义 (models/cnn.py)

```python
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
```

---

### 3. 数据工具 (utils/data_utils.py)

```python
"""
数据工具函数
包含非IID数据分布生成
"""

import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms


def create_non_iid_data(dataset, num_clients, alpha=0.5, seed=42):
    """
    使用Dirichlet分布创建非IID数据分布 (Algorithm 3)
    
    参数:
        dataset: PyTorch数据集
        num_clients: 客户端数量
        alpha: Dirichlet浓度参数 (越小越偏斜)
        seed: 随机种子
    
    返回:
        client_indices: 每个客户端的数据索引列表
    """
    np.random.seed(seed)
    
    # 获取所有标签
    if hasattr(dataset, 'targets'):
        targets = np.array(dataset.targets)
    elif hasattr(dataset, 'labels'):
        targets = np.array(dataset.labels)
    else:
        targets = np.array([dataset[i][1] for i in range(len(dataset))])
    
    num_classes = len(np.unique(targets))
    client_indices = [[] for _ in range(num_clients)]
    
    # 对每个类别进行Dirichlet分布
    for class_idx in range(num_classes):
        # 获取该类别的所有样本索引
        class_indices = np.where(targets == class_idx)[0]
        np.random.shuffle(class_indices)
        
        # 从Dirichlet分布采样
        proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
        
        # 按比例分配样本
        proportions = np.array([
            p * len(class_indices) / sum(proportions) 
            for p in proportions
        ])
        proportions = proportions.astype(int)
        
        # 确保总和等于样本数
        proportions[-1] = len(class_indices) - sum(proportions[:-1])
        
        # 分配索引给每个客户端
        idx = 0
        for client_id, prop in enumerate(proportions):
            if prop > 0:
                client_indices[client_id].extend(
                    class_indices[idx:idx + prop].tolist()
                )
                idx += prop
    
    return client_indices


def load_dataset(dataset_name, data_dir='./data'):
    """加载数据集"""
    
    if dataset_name == 'MNIST':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        train_dataset = datasets.MNIST(
            data_dir, train=True, download=True, transform=transform
        )
        test_dataset = datasets.MNIST(
            data_dir, train=False, download=True, transform=transform
        )
        
    elif dataset_name == 'FashionMNIST':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,))
        ])
        train_dataset = datasets.FashionMNIST(
            data_dir, train=True, download=True, transform=transform
        )
        test_dataset = datasets.FashionMNIST(
            data_dir, train=False, download=True, transform=transform
        )
        
    elif dataset_name == 'SVHN':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4377, 0.4438, 0.4728), 
                                 (0.1980, 0.2010, 0.1970))
        ])
        train_dataset = datasets.SVHN(
            data_dir, split='train', download=True, transform=transform
        )
        test_dataset = datasets.SVHN(
            data_dir, split='test', download=True, transform=transform
        )
    else:
        raise ValueError(f"未知数据集: {dataset_name}")
    
    return train_dataset, test_dataset


class ClientDataset(Dataset):
    """客户端数据集包装器"""
    
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices
        
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]
    
    def get_distribution(self):
        """获取数据分布"""
        labels = [self.dataset[i][1] for i in self.indices]
        unique, counts = np.unique(labels, return_counts=True)
        return dict(zip(unique, counts))
    
    def calculate_entropy(self):
        """计算数据多样性（熵）"""
        dist = self.get_distribution()
        total = sum(dist.values())
        probs = [count / total for count in dist.values()]
        entropy = -sum(p * np.log(p + 1e-10) for p in probs)
        return entropy
```

---

### 4. 服务器端实现 (server/server.py)

```python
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
    
    def aggregate_updates(self, local_updates):
        """
        聚合本地模型更新 (Algorithm 5)
        
        F_t = F_{t-1} + (1/|S_t|) * Σ Δf_i^t
        
        参数:
            local_updates: 本地模型更新列表
        """
        if not local_updates:
            return
        
        # 获取全局模型状态
        global_state = self.global_model.state_dict()
        
        # 计算平均更新
        averaged_state = {}
        num_updates = len(local_updates)
        
        for key in global_state.keys():
            # 对所有客户端的该参数求平均
            averaged_state[key] = sum(
                update[key] for update in local_updates
            ) / num_updates
        
        # 更新全局模型
        self.global_model.load_state_dict(averaged_state)
    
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
```

---

### 5. 客户端实现 (client/client.py)

```python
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
```

---

### 6. 主程序 (main.py)

```python
"""
FairDPFL-SCS 主程序
完整联邦学习流程实现
"""

import yaml
import torch
import numpy as np
from tqdm import tqdm

# 导入自定义模块
from models.cnn import CNN
from models.vgg import VGG
from models.mlp import MLP
from server.server import FairDPFLServer
from client.client import FairDPFLClient
from utils.data_utils import load_dataset, create_non_iid_data, ClientDataset


def load_config(config_path):
    """加载配置文件"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def get_model_class(model_name):
    """获取模型类"""
    models = {
        'CNN': CNN,
        'VGG': VGG,
        'MLP': MLP
    }
    return models.get(model_name, CNN)


def main(config_path='configs/config.yaml'):
    """主函数"""
    
    # 1. 加载配置
    config = load_config(config_path)
    print("配置加载完成:")
    print(f"  数据集: {config['data']['dataset']}")
    print(f"  模型: {config['model']['name']}")
    print(f"  客户端数: {config['federated']['num_clients']}")
    
    # 2. 设置随机种子
    torch.manual_seed(config['system']['random_seed'])
    np.random.seed(config['system']['random_seed'])
    
    # 3. 设置设备
    device = torch.device(config['system']['device'] 
                          if torch.cuda.is_available() else 'cpu')
    print(f"  设备: {device}")
    
    # 4. 加载数据集
    print("\n加载数据集...")
    train_dataset, test_dataset = load_dataset(
        config['data']['dataset'],
        config['data']['data_dir']
    )
    
    # 5. 创建非IID数据分布
    print("创建非IID数据分布...")
    client_indices = create_non_iid_data(
        train_dataset,
        config['federated']['num_clients'],
        alpha=config['data']['dirichlet_alpha'],
        seed=config['system']['random_seed']
    )
    
    # 6. 创建客户端数据集
    client_datasets = [
        ClientDataset(train_dataset, indices)
        for indices in client_indices
    ]
    
    # 7. 初始化服务器
    print("\n初始化服务器...")
    model_class = get_model_class(config['model']['name'])
    model_config = {
        'num_classes': config['model']['num_classes'],
        'input_channels': config['model']['input_channels']
    }
    fairness_config = {
        'alpha': config['fairness']['alpha'],
        'beta': config['fairness']['beta']
    }
    
    server = FairDPFLServer(
        model_class, model_config, fairness_config, device
    )
    
    # 8. 初始化客户端
    print("初始化客户端...")
    train_config = {
        'local_epochs': config['training']['local_epochs'],
        'batch_size': config['training']['batch_size'],
        'learning_rate': config['training']['learning_rate'],
        'lr_step_size': config['training']['lr_step_size'],
        'lr_gamma': config['training']['lr_gamma']
    }
    
    clients = []
    for i in range(config['federated']['num_clients']):
        client = FairDPFLClient(
            client_id=i,
            dataset=client_datasets[i],
            model_class=model_class,
            model_config=model_config,
            train_config=train_config,
            device=device
        )
        clients.append(client)
    
    # 9. 创建测试数据加载器
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False
    )
    
    # 10. 联邦学习主循环
    print("\n开始联邦学习训练...")
    criterion = torch.nn.CrossEntropyLoss()
    
    for round_num in tqdm(range(config['federated']['num_rounds']), 
                          desc="Training"):
        
        # 10.1 服务器选择客户端
        selected_client_ids = server.select_clients(
            round_num=round_num,
            clients=clients,
            num_select=config['federated']['clients_per_round']
        )
        
        # 10.2 获取全局模型状态
        global_model_state = server.get_global_model_state()
        
        # 10.3 被选中的客户端进行本地训练
        local_updates = []
        for client_id in selected_client_ids:
            client = clients[client_id]
            
            # 本地训练
            client.train_local_model(global_model_state)
            
            # 获取模型更新
            update = client.get_model_update()
            local_updates.append(update)
        
        # 10.4 服务器聚合更新
        server.aggregate_updates(local_updates)
        
        # 10.5 评估全局模型
        if (round_num + 1) % config['system']['log_interval'] == 0:
            accuracy, loss = server.evaluate_global_model(test_loader, criterion)
            print(f"\nRound {round_num + 1}: "
                  f"Global Accuracy = {accuracy:.2f}%, "
                  f"Loss = {loss:.4f}")
        
        # 10.6 客户端微调个性化模型
        if round_num == config['federated']['num_rounds'] - 1:
            print("\n微调个性化模型...")
            for client in clients:
                client.fine_tune(server.get_global_model_state())
    
    # 11. 最终评估
    print("\n" + "="*50)
    print("最终评估结果:")
    print("="*50)
    
    # 评估全局模型
    final_accuracy, final_loss = server.evaluate_global_model(
        test_loader, criterion
    )
    print(f"全局模型准确率: {final_accuracy:.2f}%")
    print(f"全局模型损失: {final_loss:.4f}")
    
    # 评估个性化模型
    personalized_accuracies = []
    for i, client in enumerate(clients[:10]):  # 只评估前10个客户端
        acc, _ = client.evaluate_personalized_model(test_loader)
        personalized_accuracies.append(acc)
        print(f"客户端 {i} 个性化模型准确率: {acc:.2f}%")
    
    # 计算公平性方差
    fairness_variance = np.var(personalized_accuracies)
    print(f"\n公平性方差: {fairness_variance:.2f}")
    
    # 12. 保存结果
    print("\n保存结果...")
    torch.save(server.global_model.state_dict(), 
               './results/models/global_model.pth')
    
    print("\n训练完成!")


if __name__ == '__main__':
    import sys
    config_path = sys.argv[1] if len(sys.argv) > 1 else 'configs/config.yaml'
    main(config_path)
```

---

### 7. 可视化工具 (utils/visualization.py)

```python
"""
可视化工具
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_accuracy_history(history, save_path=None):
    """绘制准确率历史"""
    plt.figure(figsize=(10, 6))
    plt.plot(history['global_accuracy'], label='Global Accuracy')
    plt.xlabel('Round')
    plt.ylabel('Accuracy (%)')
    plt.title('Global Model Accuracy over Rounds')
    plt.legend()
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path)
    plt.show()


def plot_loss_history(history, save_path=None):
    """绘制损失历史"""
    plt.figure(figsize=(10, 6))
    plt.plot(history['global_loss'], label='Global Loss')
    plt.xlabel('Round')
    plt.ylabel('Loss')
    plt.title('Global Model Loss over Rounds')
    plt.legend()
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path)
    plt.show()


def plot_client_data_distribution(client_datasets, num_clients=20, save_path=None):
    """绘制客户端数据分布"""
    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    axes = axes.flatten()
    
    for i in range(min(num_clients, len(client_datasets))):
        dist = client_datasets[i].get_distribution()
        classes = list(dist.keys())
        counts = list(dist.values())
        
        axes[i].bar(classes, counts)
        axes[i].set_title(f'Client {i}')
        axes[i].set_xlabel('Class')
        axes[i].set_ylabel('Count')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    plt.show()


def plot_fairness_variance_comparison(methods, variances, save_path=None):
    """绘制公平性方差对比"""
    plt.figure(figsize=(10, 6))
    bars = plt.bar(methods, variances, color=['#2ecc71', '#3498db', '#e74c3c', '#9b59b6'])
    plt.ylabel('Fairness Variance')
    plt.title('Fairness Variance Comparison')
    plt.xticks(rotation=45)
    
    # 添加数值标签
    for bar, var in zip(bars, variances):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{var:.2f}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    plt.show()
```

---

## 快速开始指南

```bash
# 1. 创建项目目录
mkdir FairDPFL-SCS
cd FairDPFL-SCS

# 2. 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 3. 安装依赖
pip install torch torchvision numpy matplotlib pyyaml tqdm scipy seaborn

# 4. 创建目录结构
mkdir -p configs data models server client utils results/models results/logs

# 5. 将上述代码保存到对应文件

# 6. 运行实验
python main.py --config configs/config.yaml
```

---

这个代码框架提供了FairDPFL-SCS的完整实现结构，你可以根据需要进一步扩展和优化！
