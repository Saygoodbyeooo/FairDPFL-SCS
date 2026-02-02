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
    with open(config_path, 'r', encoding='utf-8') as f:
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

        # 10.2 获取全局模型状态（训练前）
        global_model_state_before = server.get_global_model_state()

        # 10.3 被选中的客户端进行本地训练
        local_updates = []
        for client_id in selected_client_ids:
            client = clients[client_id]

            # 本地训练
            client.train_local_model(global_model_state_before)

            # 获取模型更新
            update = client.get_model_update()
            local_updates.append(update)

        # 10.4 服务器聚合更新（传入训练前的全局模型状态）
        server.aggregate_updates(local_updates, global_model_state_before)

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
