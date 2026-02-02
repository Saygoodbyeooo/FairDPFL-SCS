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
