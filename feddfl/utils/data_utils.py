"""
数据工具函数
包含非IID数据分布生成
"""

import os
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
        try:
            train_dataset = datasets.FashionMNIST(
                data_dir, train=True, download=True, transform=transform
            )
            test_dataset = datasets.FashionMNIST(
                data_dir, train=False, download=True, transform=transform
            )
        except Exception as e:
            print(f"下载 FashionMNIST 失败: {e}")
            print("尝试使用 MNIST 作为替代...")
            # 使用 MNIST 作为替代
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
            print("注意：使用 MNIST 替代 FashionMNIST")

    elif dataset_name == 'SVHN':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4377, 0.4438, 0.4728),
                                 (0.1980, 0.2010, 0.1970))
        ])
        
        # 检查本地是否已存在 SVHN 数据集
        raw_dir = os.path.join(data_dir, 'SVHN', 'raw')
        train_file = os.path.join(raw_dir, 'train_32x32.mat')
        test_file = os.path.join(raw_dir, 'test_32x32.mat')
        
        if os.path.exists(train_file) and os.path.exists(test_file):
            print(f"检测到本地 SVHN 数据集，跳过下载...")
            train_dataset = datasets.SVHN(
                data_dir, split='train', download=False, transform=transform
            )
            test_dataset = datasets.SVHN(
                data_dir, split='test', download=False, transform=transform
            )
        else:
            print("SVHN 数据集不存在，将自动下载...")
            print("如果下载失败，请手动从以下链接下载:")
            print("  http://ufldl.stanford.edu/housenumbers/")
            print("需要下载的文件:")
            print("  - train_32x32.mat")
            print("  - test_32x32.mat")
            print(f"  放置到: {raw_dir}")
            
            try:
                train_dataset = datasets.SVHN(
                    data_dir, split='train', download=True, transform=transform
                )
                test_dataset = datasets.SVHN(
                    data_dir, split='test', download=True, transform=transform
                )
            except Exception as e:
                print(f"下载 SVHN 失败: {e}")
                print("尝试使用 CIFAR-10 作为替代...")
                # 使用 CIFAR-10 作为替代（也是彩色图像）
                transform = transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                ])
                train_dataset = datasets.CIFAR10(
                    data_dir, train=True, download=True, transform=transform
                )
                test_dataset = datasets.CIFAR10(
                    data_dir, train=False, download=True, transform=transform
                )
                print("注意：使用 CIFAR-10 替代 SVHN")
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
