"""
FairDPFL-SCS 快速测试脚本（带可视化）
"""

import yaml
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt

# 导入自定义模块
from models.cnn import CNN
from server.server import FairDPFLServer
from client.client import FairDPFLClient
from utils.data_utils import load_dataset, create_non_iid_data, ClientDataset


def load_config(config_path):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def plot_training_curves(history, save_path='./results/plots/training_curves.png'):
    """绘制训练曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    rounds = range(1, len(history['accuracy']) + 1)

    # 绘制准确率
    ax1.plot(rounds, history['accuracy'], 'b-o', linewidth=2, markersize=6)
    ax1.set_xlabel('Round', fontsize=12)
    ax1.set_ylabel('Accuracy (%)', fontsize=12)
    ax1.set_title('Global Model Accuracy over Rounds', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 100])

    # 绘制损失
    ax2.plot(rounds, history['loss'], 'r-s', linewidth=2, markersize=6)
    ax2.set_xlabel('Round', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.set_title('Global Model Loss over Rounds', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"    训练曲线图已保存: {save_path}")


def plot_client_data_distribution(client_datasets, num_clients=20, save_path='./results/plots/client_data_distribution.png'):
    """绘制客户端数据分布"""
    rows = (num_clients + 4) // 5
    fig, axes = plt.subplots(rows, 5, figsize=(15, 3*rows))
    axes = axes.flatten()

    for i in range(min(num_clients, len(client_datasets))):
        dist = client_datasets[i].get_distribution()
        classes = list(dist.keys())
        counts = list(dist.values())

        axes[i].bar(classes, counts, color='steelblue', alpha=0.7)
        axes[i].set_title(f'Client {i}', fontsize=10, fontweight='bold')
        axes[i].set_xlabel('Class', fontsize=8)
        axes[i].set_ylabel('Count', fontsize=8)
        axes[i].grid(True, alpha=0.3, axis='y')

    # 隐藏多余的子图
    for i in range(num_clients, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"    客户端数据分布图已保存: {save_path}")


def main():
    print("="*50)
    print("FairDPFL-SCS 快速测试 (5轮)")
    print("="*50)

    # 1. 加载配置
    config = load_config('configs/test_config.yaml')
    print(f"\n配置信息:")
    print(f"  数据集: {config['data']['dataset']}")
    print(f"  模型: {config['model']['name']}")
    print(f"  客户端数: {config['federated']['num_clients']}")
    print(f"  训练轮数: {config['federated']['num_rounds']}")

    # 2. 设置随机种子
    torch.manual_seed(config['system']['random_seed'])
    np.random.seed(config['system']['random_seed'])

    # 3. 设置设备
    device = torch.device(config['system']['device'] if torch.cuda.is_available() else 'cpu')
    print(f"  设备: {device}")

    # 4. 加载数据集
    print("\n[1/6] 加载数据集...")
    train_dataset, test_dataset = load_dataset(
        config['data']['dataset'],
        config['data']['data_dir']
    )
    print(f"  训练集大小: {len(train_dataset)}")
    print(f"  测试集大小: {len(test_dataset)}")

    # 5. 创建非IID数据分布
    print("\n[2/6] 创建非IID数据分布...")
    client_indices = create_non_iid_data(
        train_dataset,
        config['federated']['num_clients'],
        alpha=config['data']['dirichlet_alpha'],
        seed=config['system']['random_seed']
    )
    print(f"  已分配给 {len(client_indices)} 个客户端")

    # 6. 创建客户端数据集
    client_datasets = [
        ClientDataset(train_dataset, indices)
        for indices in client_indices
    ]

    # 7. 绘制客户端数据分布图
    print("\n[3/6] 生成客户端数据分布图...")
    plot_client_data_distribution(client_datasets, num_clients=20)

    # 8. 初始化服务器
    print("\n[4/6] 初始化服务器...")
    model_class = CNN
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
    print("  服务器初始化完成")

    # 9. 初始化客户端
    print("\n[5/6] 初始化客户端...")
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
    print(f"  已初始化 {len(clients)} 个客户端")

    # 10. 创建测试数据加载器
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False
    )

    # 11. 联邦学习主循环
    print("\n[6/6] 开始联邦学习训练...")
    print("-"*50)
    criterion = torch.nn.CrossEntropyLoss()

    # 记录训练历史
    history = {
        'accuracy': [],
        'loss': []
    }

    for round_num in range(config['federated']['num_rounds']):
        print(f"\n  Round {round_num + 1}/{config['federated']['num_rounds']}")

        # 11.1 服务器选择客户端
        selected_client_ids = server.select_clients(
            round_num=round_num,
            clients=clients,
            num_select=config['federated']['clients_per_round']
        )
        print(f"    选中客户端: {selected_client_ids}")

        # 11.2 获取全局模型状态
        global_model_state = server.get_global_model_state()

        # 11.3 被选中的客户端进行本地训练
        print(f"    本地训练中...", end='')
        local_updates = []
        for client_id in selected_client_ids:
            client = clients[client_id]
            client.train_local_model(global_model_state)
            update = client.get_model_update()
            local_updates.append(update)
        print(" 完成")

        # 11.4 服务器聚合更新
        server.aggregate_updates(local_updates)

        # 11.5 评估全局模型
        accuracy, loss = server.evaluate_global_model(test_loader, criterion)
        print(f"    全局准确率: {accuracy:.2f}%, 损失: {loss:.4f}")

        # 记录历史
        history['accuracy'].append(accuracy)
        history['loss'].append(loss)

    # 12. 生成训练曲线图
    print("\n生成训练曲线图...")
    plot_training_curves(history)

    # 13. 最终评估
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
    print("\n微调个性化模型...")
    personalized_accuracies = []
    for i, client in enumerate(clients[:5]):  # 只评估前5个客户端
        client.fine_tune(server.get_global_model_state())
        acc, _ = client.evaluate_personalized_model(test_loader)
        personalized_accuracies.append(acc)
        print(f"  客户端 {i} 个性化模型准确率: {acc:.2f}%")

    # 计算公平性方差
    fairness_variance = np.var(personalized_accuracies)
    print(f"\n公平性方差: {fairness_variance:.2f}")

    # 14. 保存结果
    print("\n保存结果...")
    torch.save(server.global_model.state_dict(),
               './results/models/global_model.pth')

    print("\n" + "="*50)
    print("测试完成!")
    print("生成的图片:")
    print("  - ./results/plots/training_curves.png")
    print("  - ./results/plots/client_data_distribution.png")
    print("="*50)


if __name__ == '__main__':
    main()
