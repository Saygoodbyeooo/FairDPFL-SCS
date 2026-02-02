"""
Experiment 1: 三种模型对比实验
- 数据集: MNIST
- 训练轮数: 100
- 初始学习率: 0.01
- 对比模型: CNN, VGG, MLP
"""

import yaml
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict
from tqdm import tqdm
import os

# 导入自定义模块
from models.cnn import CNN
from models.vgg import VGG
from models.mlp import MLP
from server.server import FairDPFLServer
from client.client import FairDPFLClient
from utils.data_utils import load_dataset, create_non_iid_data, ClientDataset


def load_config(config_path):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def plot_single_model(history, model_name, save_path):
    """绘制单个模型的训练曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    rounds = range(1, len(history['accuracy']) + 1)

    # 绘制准确率
    ax1.plot(rounds, history['accuracy'], 'b-o', linewidth=2, markersize=4, markevery=5)
    ax1.set_xlabel('Round', fontsize=12)
    ax1.set_ylabel('Accuracy (%)', fontsize=12)
    ax1.set_title(f'{model_name} - Global Model Accuracy', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 100])

    # 绘制损失
    ax2.plot(rounds, history['loss'], 'r-s', linewidth=2, markersize=4, markevery=5)
    ax2.set_xlabel('Round', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.set_title(f'{model_name} - Global Model Loss', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"    {model_name} 训练曲线图已保存: {save_path}")


def plot_comparison(histories, save_path='./results/plots/experiment1_comparison.png'):
    """绘制三种模型的对比图"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    colors = {'CNN': 'blue', 'VGG': 'red', 'MLP': 'green'}
    markers = {'CNN': 'o', 'VGG': 's', 'MLP': '^'}

    # 绘制准确率对比
    for model_name, history in histories.items():
        rounds = range(1, len(history['accuracy']) + 1)
        ax1.plot(rounds, history['accuracy'],
                 color=colors[model_name],
                 marker=markers[model_name],
                 linewidth=2,
                 markersize=4,
                 markevery=10,
                 label=model_name)

    ax1.set_xlabel('Round', fontsize=14)
    ax1.set_ylabel('Accuracy (%)', fontsize=14)
    ax1.set_title('Global Model Accuracy Comparison', fontsize=16, fontweight='bold')
    ax1.legend(fontsize=12, loc='lower right')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 100])

    # 绘制损失对比
    for model_name, history in histories.items():
        rounds = range(1, len(history['loss']) + 1)
        ax2.plot(rounds, history['loss'],
                 color=colors[model_name],
                 marker=markers[model_name],
                 linewidth=2,
                 markersize=4,
                 markevery=10,
                 label=model_name)

    ax2.set_xlabel('Round', fontsize=14)
    ax2.set_ylabel('Loss', fontsize=14)
    ax2.set_title('Global Model Loss Comparison', fontsize=16, fontweight='bold')
    ax2.legend(fontsize=12, loc='upper right')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f"\n对比图已保存: {save_path}")


def train_model(model_name, model_class, model_config, config, train_dataset, test_dataset, device):
    """训练单个模型并返回训练历史"""
    print(f"\n{'='*60}")
    print(f"开始训练模型: {model_name}")
    print(f"{'='*60}")

    # 创建非IID数据分布
    client_indices = create_non_iid_data(
        train_dataset,
        config['federated']['num_clients'],
        alpha=config['data']['dirichlet_alpha'],
        seed=config['system']['random_seed']
    )

    client_datasets = [
        ClientDataset(train_dataset, indices)
        for indices in client_indices
    ]

    # 初始化服务器
    fairness_config = {
        'alpha': config['fairness']['alpha'],
        'beta': config['fairness']['beta']
    }

    server = FairDPFLServer(
        model_class, model_config, fairness_config, device
    )

    # 初始化客户端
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

    # 创建测试数据加载器
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False
    )

    # 联邦学习训练
    criterion = torch.nn.CrossEntropyLoss()
    history = {
        'accuracy': [],
        'loss': [],
        'rounds': []
    }

    # 使用tqdm进度条
    pbar = tqdm(range(config['federated']['num_rounds']), desc=f"Training {model_name}")
    for round_num in pbar:
        # 选择客户端
        selected_client_ids = server.select_clients(
            round_num=round_num,
            clients=clients,
            num_select=config['federated']['clients_per_round']
        )

        # 获取全局模型状态（训练前）
        global_model_state_before = server.get_global_model_state()

        # 本地训练
        local_updates = []
        for client_id in selected_client_ids:
            client = clients[client_id]
            client.train_local_model(global_model_state_before)
            update = client.get_model_update()
            local_updates.append(update)

        # 聚合更新（传入训练前的全局模型状态）
        server.aggregate_updates(local_updates, global_model_state_before)

        # 评估
        accuracy, loss = server.evaluate_global_model(test_loader, criterion)
        history['accuracy'].append(accuracy)
        history['loss'].append(loss)
        history['rounds'].append(round_num + 1)

        # 更新进度条描述
        pbar.set_postfix({'Acc': f'{accuracy:.2f}%', 'Loss': f'{loss:.4f}'})

    # 最终评估
    final_accuracy, final_loss = server.evaluate_global_model(test_loader, criterion)
    print(f"\n{model_name} 最终准确率: {final_accuracy:.2f}%")
    print(f"{model_name} 最终损失: {final_loss:.4f}")

    # 保存模型
    torch.save(server.global_model.state_dict(),
               f'./results/models/{model_name.lower()}_model.pth')

    # 保存训练历史到文件
    history_file = f'./results/metrics/{model_name.lower()}_history.txt'
    os.makedirs(os.path.dirname(history_file), exist_ok=True)
    with open(history_file, 'w') as f:
        f.write(f"Round,Accuracy,Loss\n")
        for i in range(len(history['rounds'])):
            f.write(f"{history['rounds'][i]},{history['accuracy'][i]:.4f},{history['loss'][i]:.6f}\n")
    print(f"    训练历史已保存: {history_file}")

    # 绘制单个模型的训练曲线
    print(f"\n生成 {model_name} 训练曲线图...")
    plot_single_model(history, model_name, f'./results/plots/{model_name.lower()}_training_curves.png')

    return history, final_accuracy, final_loss


def main():
    print("="*70)
    print("Experiment 1: 三种模型对比实验 (CNN vs VGG vs MLP)")
    print("="*70)
    print("\n实验配置:")
    print("  数据集: MNIST")
    print("  训练轮数: 100")
    print("  初始学习率: 0.01")
    print("  客户端数: 100")
    print("  每轮选择: 10个客户端")

    # 加载基础配置
    base_config = load_config('configs/config.yaml')

    # 修改配置
    base_config['data']['dataset'] = 'MNIST'
    base_config['federated']['num_rounds'] = 100
    base_config['training']['learning_rate'] = 0.01
    base_config['system']['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"  设备: {base_config['system']['device']}")
    print("="*70)

    # 设置随机种子
    torch.manual_seed(base_config['system']['random_seed'])
    np.random.seed(base_config['system']['random_seed'])

    # 加载数据集
    print("\n加载 MNIST 数据集...")
    train_dataset, test_dataset = load_dataset(
        'MNIST',
        base_config['data']['data_dir']
    )
    print(f"  训练集大小: {len(train_dataset)}")
    print(f"  测试集大小: {len(test_dataset)}")

    device = torch.device(base_config['system']['device'])

    # 定义三种模型
    models_config = {
        'CNN': {
            'class': CNN,
            'config': {'num_classes': 10, 'input_channels': 1}
        },
        'VGG': {
            'class': VGG,
            'config': {'num_classes': 10, 'input_channels': 1, 'input_size': 28}
        },
        'MLP': {
            'class': MLP,
            'config': {'num_classes': 10, 'input_channels': 1, 'input_size': 28}
        }
    }

    # 存储所有模型的训练历史
    all_histories = {}
    final_results = {}

    # 检查是否已有 CNN 结果
    cnn_history_file = './results/metrics/cnn_history.txt'
    cnn_model_file = './results/models/cnn_model.pth'

    if os.path.exists(cnn_history_file) and os.path.exists(cnn_model_file):
        print("\n检测到已存在的 CNN 训练结果，跳过 CNN 训练...")
        # 读取 CNN 历史数据
        cnn_history = {'rounds': [], 'accuracy': [], 'loss': []}
        with open(cnn_history_file, 'r') as f:
            next(f)  # 跳过表头
            for line in f:
                parts = line.strip().split(',')
                if len(parts) == 3:
                    cnn_history['rounds'].append(int(parts[0]))
                    cnn_history['accuracy'].append(float(parts[1]))
                    cnn_history['loss'].append(float(parts[2]))
        all_histories['CNN'] = cnn_history
        final_results['CNN'] = {
            'accuracy': cnn_history['accuracy'][-1],
            'loss': cnn_history['loss'][-1]
        }
        print(f"  CNN 最终准确率: {final_results['CNN']['accuracy']:.2f}%")
        models_to_train = ['VGG', 'MLP']
    else:
        print("\n未检测到 CNN 训练结果，将训练所有模型...")
        models_to_train = ['CNN', 'VGG', 'MLP']

    # 训练模型（跳过已存在的）
    for model_name in models_to_train:
        model_info = models_config[model_name]
        history, final_acc, final_loss = train_model(
            model_name,
            model_info['class'],
            model_info['config'],
            base_config,
            train_dataset,
            test_dataset,
            device
        )
        all_histories[model_name] = history
        final_results[model_name] = {
            'accuracy': final_acc,
            'loss': final_loss
        }

    # 绘制对比图
    print("\n" + "="*70)
    print("生成三种模型对比图...")
    print("="*70)
    plot_comparison(all_histories)

    # 打印最终对比结果
    print("\n" + "="*70)
    print("实验结果总结:")
    print("="*70)
    print(f"{'Model':<10} {'Final Accuracy':<20} {'Final Loss':<15}")
    print("-"*70)
    for model_name in ['CNN', 'VGG', 'MLP']:
        acc = final_results[model_name]['accuracy']
        loss = final_results[model_name]['loss']
        print(f"{model_name:<10} {acc:>10.2f}%{'':<9} {loss:>10.4f}")
    print("="*70)

    # 找出最佳模型
    best_model = max(final_results.keys(),
                     key=lambda x: final_results[x]['accuracy'])
    print(f"\n最佳模型: {best_model}")
    print(f"  准确率: {final_results[best_model]['accuracy']:.2f}%")
    print(f"  损失: {final_results[best_model]['loss']:.4f}")

    print("\n" + "="*70)
    print("Experiment 1 完成!")
    print("="*70)
    print("\n生成的文件:")
    print("  训练历史:")
    print("    - ./results/metrics/cnn_history.txt")
    print("    - ./results/metrics/vgg_history.txt")
    print("    - ./results/metrics/mlp_history.txt")
    print("  单个模型训练曲线:")
    print("    - ./results/plots/cnn_training_curves.png")
    print("    - ./results/plots/vgg_training_curves.png")
    print("    - ./results/plots/mlp_training_curves.png")
    print("  三种模型对比图:")
    print("    - ./results/plots/experiment1_comparison.png")
    print("  模型权重:")
    print("    - ./results/models/cnn_model.pth")
    print("    - ./results/models/vgg_model.pth")
    print("    - ./results/models/mlp_model.pth")
    print("="*70)


if __name__ == '__main__':
    main()
