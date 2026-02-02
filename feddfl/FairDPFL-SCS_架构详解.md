# FairDPFL-SCS 网络架构与项目结构详解

## 一、论文核心概念

**FairDPFL-SCS** (Fair Dynamic Personalized Federated Learning with Strategic Client Selection) 是一种**公平动态个性化联邦学习框架**，主要解决联邦学习中非独立同分布(non-IID)数据的挑战。

### 1.1 核心创新点

| 组件 | 功能 | 解决的问题 |
|------|------|-----------|
| **战略客户端选择** | 基于公平性分数选择参与训练的客户端 | 数据异构性、公平性 |
| **动态学习率调整** | 根据训练表现自适应调整学习率 | 收敛速度、模型稳定性 |
| **伪标签技术** | 利用模型预测生成额外训练信号 | 数据稀缺、半监督学习 |
| **本地模型微调** | 全局模型个性化适配本地数据 | 个性化性能 |

---

## 二、系统架构图

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           中央服务器 (Server)                             │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐           │
│  │  全局模型 F     │  │  客户端选择器    │  │  聚合模块        │           │
│  │  (Global Model) │  │ (Client Selector)│  │  (Aggregator)   │           │
│  └────────┬────────┘  └────────┬────────┘  └────────┬────────┘           │
│           │                    │                    │                    │
│           │  发送全局模型       │  选择客户端         │  接收本地更新       │
│           │  (Broadcast)       │  (Select)          │  (Aggregate)       │
└───────────┼────────────────────┼────────────────────┼────────────────────┘
            │                    │                    │
            ▼                    ▼                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                           通信层 (Communication Layer)                    │
│                    (gRPC / HTTP-based APIs)                              │
└─────────────────────────────────────────────────────────────────────────┘
            │                    │                    │
            ▼                    ▼                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                          客户端节点 (Clients)                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │
│  │   Client 1   │  │   Client 2   │  │   Client 3   │  │  Client N    │ │
│  │ ┌──────────┐ │  │ ┌──────────┐ │  │ ┌──────────┐ │  │ ┌──────────┐ │ │
│  │ │本地模型 f₁│ │  │ │本地模型 f₂│ │  │ │本地模型 f₃│ │  │ │本地模型 fₙ│ │ │
│  │ │本地数据 D₁│ │  │ │本地数据 D₂│ │  │ │本地数据 D₃│ │  │ │本地数据 Dₙ│ │ │
│  │ │伪标签生成 │ │  │ │伪标签生成 │ │  │ │伪标签生成 │ │  │ │伪标签生成 │ │ │
│  │ │动态学习率 │ │  │ │动态学习率 │ │  │ │动态学习率 │ │  │ │动态学习率 │ │ │
│  │ └──────────┘ │  │ └──────────┘ │  │ └──────────┘ │  │ └──────────┘ │ │
│  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘ │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 三、核心算法流程

### 3.1 主算法流程 (Algorithm 1)

```
初始化全局模型 F₀
初始化客户端参与历史 Hᵢ = 0

对于每一轮训练 t = 1, 2, ..., T:
    
    【服务器端 - 客户端选择】
    对于每个客户端 i:
        计算数据多样性 diversityᵢ = -Σ pᵢⱼ log(pᵢⱼ)  (熵)
        计算参与频率 frequencyᵢ = Hᵢ / t
        计算公平性分数 scoreᵢ = α·diversityᵢ + β·(1-frequencyᵢ)
    
    选择得分最高的 m 个客户端组成集合 Sₜ
    
    【服务器 → 客户端】发送全局模型 Fₜ₋₁ 和学习率参数
    
    【客户端端 - 本地训练】
    对于每个被选中的客户端 i ∈ Sₜ (并行执行):
        用 Fₜ₋₁ 初始化本地模型 fᵢᵗ
        动态调整学习率 ηₜ
        
        对于每个本地 epoch e = 1, 2, ..., E:
            计算真实损失: L_true = Loss(fᵢᵗ(Dᵢ), Y)
            生成伪标签: Ŷ = argmax(fᵢᵗ(Dᵢ))
            计算伪损失: L_pseudo = Loss(fᵢᵗ(Dᵢ), Ŷ)
            总损失: L_total = L_true + L_pseudo
            更新模型参数
        
        发送模型更新 Δfᵢᵗ = fᵢᵗ - Fₜ₋₁ 到服务器
        更新参与历史 Hᵢ = Hᵢ + 1
    
    【服务器端 - 模型聚合】
    聚合更新: Fₜ = Fₜ₋₁ + (1/|Sₜ|) Σ Δfᵢᵗ
    
    【个性化微调】
    对于每个客户端 i:
        基于全局模型 Fₜ 微调本地个性化模型 Mᵢ
```

---

## 四、神经网络架构详解

### 4.1 支持的模型架构

论文使用了三种神经网络架构：

#### 4.1.1 CNN (卷积神经网络)

```
输入: 28×28×1 (MNIST/FashionMNIST) 或 32×32×3 (SVHN)
│
├─ Conv2d(1→32, 3×3) + ReLU
├─ MaxPool2d(2×2)
├─ Conv2d(32→64, 3×3) + ReLU
├─ MaxPool2d(2×2)
├─ Dropout(0.25)
├─ Flatten
├─ Linear(64*7*7 → 128) + ReLU
├─ Dropout(0.5)
└─ Linear(128 → 10)  [输出层，10个类别]
```

**PyTorch实现参考:**
```python
class CNN(nn.Module):
    def __init__(self, num_classes=10, input_channels=1):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)
    
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return x
```

#### 4.1.2 VGG (Visual Geometry Group)

```
VGG-11 简化版架构:

输入: 根据数据集调整
│
├─ Conv2d(3→64, 3×3) + BatchNorm + ReLU
├─ MaxPool2d(2×2)
├─ Conv2d(64→128, 3×3) + BatchNorm + ReLU
├─ MaxPool2d(2×2)
├─ Conv2d(128→256, 3×3) + BatchNorm + ReLU
├─ Conv2d(256→256, 3×3) + BatchNorm + ReLU
├─ MaxPool2d(2×2)
├─ Conv2d(256→512, 3×3) + BatchNorm + ReLU
├─ Conv2d(512→512, 3×3) + BatchNorm + ReLU
├─ MaxPool2d(2×2)
├─ Flatten
├─ Linear(512 → 4096) + ReLU + Dropout
├─ Linear(4096 → 4096) + ReLU + Dropout
└─ Linear(4096 → 10)
```

#### 4.1.3 MLP (多层感知机)

```
输入: 28×28 = 784 (展平后)
│
├─ Linear(784 → 512) + ReLU + Dropout
├─ Linear(512 → 256) + ReLU + Dropout
├─ Linear(256 → 128) + ReLU
└─ Linear(128 → 10)
```

---

## 五、项目完整目录结构

```
FairDPFL-SCS/
│
├── 📁 configs/                          # 配置文件目录
│   ├── config.yaml                      # 主配置文件
│   ├── mnist_cnn.yaml                   # MNIST + CNN 配置
│   ├── mnist_vgg.yaml                   # MNIST + VGG 配置
│   ├── fashion_cnn.yaml                 # FashionMNIST + CNN 配置
│   └── svhn_vgg.yaml                    # SVHN + VGG 配置
│
├── 📁 data/                             # 数据目录
│   ├── 📁 raw/                          # 原始数据
│   │   ├── mnist/
│   │   ├── fashion_mnist/
│   │   └── svhn/
│   └── 📁 processed/                    # 处理后的数据
│       └── non_iid_distributions/       # 非IID数据分布
│
├── 📁 models/                           # 模型定义
│   ├── __init__.py
│   ├── cnn.py                           # CNN架构
│   ├── vgg.py                           # VGG架构
│   ├── mlp.py                           # MLP架构
│   └── base_model.py                    # 基础模型类
│
├── 📁 server/                           # 服务器端代码
│   ├── __init__.py
│   ├── server.py                        # 主服务器类
│   ├── aggregator.py                    # 聚合模块
│   ├── client_selector.py               # 客户端选择器
│   └── communication.py                 # 通信模块
│
├── 📁 client/                           # 客户端代码
│   ├── __init__.py
│   ├── client.py                        # 客户端类
│   ├── local_trainer.py                 # 本地训练器
│   ├── pseudo_labeler.py                # 伪标签生成器
│   └── data_handler.py                  # 数据处理
│
├── 📁 utils/                            # 工具函数
│   ├── __init__.py
│   ├── data_utils.py                    # 数据工具
│   │   └── create_non_iid_data()        # 生成非IID数据
│   ├── fairness_metrics.py              # 公平性指标
│   ├── visualization.py                 # 可视化工具
│   └── logger.py                        # 日志工具
│
├── 📁 experiments/                      # 实验脚本
│   ├── run_mnist_experiment.py
│   ├── run_fashion_experiment.py
│   └── run_svhn_experiment.py
│
├── 📁 results/                          # 实验结果
│   ├── 📁 models/                       # 保存的模型
│   ├── 📁 logs/                         # 训练日志
│   ├── 📁 plots/                        # 可视化图表
│   └── 📁 metrics/                      # 评估指标
│
├── 📁 tests/                            # 单元测试
│   ├── test_models.py
│   ├── test_aggregation.py
│   └── test_client_selection.py
│
├── 📁 docs/                             # 文档
│   ├── architecture.md
│   └── api_reference.md
│
├── requirements.txt                     # 依赖包
├── setup.py                             # 安装脚本
├── main.py                              # 主入口
└── README.md                            # 项目说明
```

---

## 六、核心模块代码架构

### 6.1 服务器端核心类

```python
# server/server.py

class FairDPFLServer:
    """
    FairDPFL-SCS 服务器类
    
    职责:
    1. 管理全局模型
    2. 执行客户端选择
    3. 聚合本地更新
    4. 协调训练流程
    """
    
    def __init__(self, config):
        self.global_model = None          # 全局模型 F
        self.client_selector = None       # 客户端选择器
        self.aggregator = None            # 聚合器
        self.participation_history = {}   # 参与历史 H
        
    def initialize(self, model_class, num_clients):
        """初始化全局模型和组件"""
        pass
    
    def select_clients(self, round_num, num_select):
        """
        战略客户端选择
        
        计算公平性分数: score_i = α * diversity_i + β * (1 - frequency_i)
        选择得分最高的客户端
        """
        pass
    
    def aggregate_updates(self, local_updates):
        """
        聚合本地模型更新
        
        F_t = F_{t-1} + (1/|S_t|) * Σ Δf_i^t
        """
        pass
    
    def run_training_round(self, round_num):
        """执行一轮联邦学习"""
        pass
```

### 6.2 客户端核心类

```python
# client/client.py

class FairDPFLClient:
    """
    FairDPFL-SCS 客户端类
    
    职责:
    1. 本地模型训练
    2. 伪标签生成
    3. 动态学习率调整
    4. 模型微调
    """
    
    def __init__(self, client_id, local_data, config):
        self.client_id = client_id        # 客户端ID
        self.local_data = local_data      # 本地数据 D_i
        self.local_model = None           # 本地模型 f_i
        self.optimizer = None             # 优化器
        self.scheduler = None             # 学习率调度器
        
    def calculate_diversity(self):
        """
        计算数据多样性 (熵)
        
        diversity_i = -Σ_j p_ij * log(p_ij)
        其中 p_ij 是客户端i中类别j的数据比例
        """
        pass
    
    def train_local_model(self, global_model, epochs, lr):
        """
        本地模型训练 (Algorithm 4)
        
        总损失: L_total = L_true + L_pseudo
        - L_true: 真实标签损失
        - L_pseudo: 伪标签损失
        """
        pass
    
    def generate_pseudo_labels(self, data):
        """生成伪标签"""
        pass
    
    def fine_tune(self, global_model, epochs, lr):
        """微调个性化模型 (Algorithm 8)"""
        pass
    
    def get_model_update(self):
        """获取模型更新 Δf_i"""
        pass
```

### 6.3 数据分布模块

```python
# utils/data_utils.py

def create_non_iid_data(dataset, num_clients, alpha):
    """
    使用Dirichlet分布创建非IID数据 (Algorithm 3)
    
    参数:
        dataset: 原始数据集
        num_clients: 客户端数量
        alpha: Dirichlet分布浓度参数 (越小越偏斜)
    
    返回:
        client_data_indices: 每个客户端的数据索引
    
    数学原理:
        P_ij = exp(α_j) / Σ_k exp(α_k) * |indices_i|
    """
    pass
```

---

## 七、关键超参数

| 参数 | 符号 | 论文设置值 | 说明 |
|------|------|-----------|------|
| 客户端数量 | N | 100, 150, 300, 500 | 模拟不同规模 |
| 每轮选择比例 | r | 10% | 选择10%的客户端参与 |
| 训练轮数 | T | 100 | 联邦学习总轮数 |
| 本地epoch数 | E | 50 | 每个客户端本地训练轮数 |
| 初始学习率 | η₀ | 0.01 | 动态调整的初始值 |
| 学习率步长 | step_size | 1 | 学习率调度步长 |
| 学习率衰减率 | γ | 0.99 | 每epoch衰减1% |
| 多样性权重 | α | 0.5 | 公平性分数中多样性权重 |
| 频率权重 | β | 0.5 | 公平性分数中频率权重 |
| Dirichlet参数 | α | 0.5 | 控制非IID程度 |

---

## 八、训练流程详解

### 8.1 完整的训练循环

```python
# main.py 伪代码

def main():
    # 1. 加载配置
    config = load_config('config.yaml')
    
    # 2. 准备数据
    dataset = load_dataset(config.dataset)
    client_data = create_non_iid_data(
        dataset, 
        num_clients=config.num_clients,
        alpha=config.dirichlet_alpha
    )
    
    # 3. 初始化服务器
    server = FairDPFLServer(config)
    server.initialize(
        model_class=get_model(config.model),
        num_clients=config.num_clients
    )
    
    # 4. 初始化客户端
    clients = []
    for i in range(config.num_clients):
        client = FairDPFLClient(
            client_id=i,
            local_data=client_data[i],
            config=config
        )
        clients.append(client)
    
    # 5. 联邦学习主循环
    for round_num in range(config.num_rounds):
        print(f"=== Round {round_num + 1}/{config.num_rounds} ===")
        
        # 5.1 服务器选择客户端
        selected_clients = server.select_clients(
            round_num=round_num,
            num_select=int(config.num_clients * config.selection_ratio)
        )
        
        # 5.2 服务器广播全局模型
        global_model_state = server.get_global_model_state()
        
        # 5.3 被选中的客户端进行本地训练
        local_updates = []
        for client_id in selected_clients:
            client = clients[client_id]
            
            # 本地训练
            client.train_local_model(
                global_model=global_model_state,
                epochs=config.local_epochs,
                lr=config.learning_rate
            )
            
            # 获取模型更新
            update = client.get_model_update()
            local_updates.append(update)
        
        # 5.4 服务器聚合更新
        server.aggregate_updates(local_updates)
        
        # 5.5 评估全局模型
        global_accuracy = server.evaluate_global_model()
        print(f"Global Accuracy: {global_accuracy:.2f}%")
        
        # 5.6 客户端微调个性化模型
        for client in clients:
            client.fine_tune(
                global_model=server.global_model,
                epochs=config.finetune_epochs,
                lr=config.finetune_lr
            )
    
    # 6. 保存结果
    server.save_models()
    save_results(server.history)

if __name__ == '__main__':
    main()
```

---

## 九、公平性度量

### 9.1 公平性方差 (Fairness Variance)

论文使用**公平性方差**来评估模型在不同客户端之间的公平性：

```
Fairness Variance = Var(Accuracy_i) 对所有客户端i

较低的方差表示模型在不同客户端上表现更加一致和公平
```

### 9.2 公平性分数计算

```python
def calculate_fairness_score(client):
    """
    计算客户端的公平性分数
    
    score_i = α * diversity_i + β * (1 - frequency_i)
    
    其中:
    - diversity_i: 数据多样性 (熵)
    - frequency_i: 参与频率 (H_i / t)
    - α, β: 权重参数
    """
    diversity = calculate_entropy(client.data_distribution)
    frequency = client.participation_count / current_round
    
    score = alpha * diversity + beta * (1 - frequency)
    return score
```

---

## 十、实验结果对比

| 方法 | MNIST | FashionMNIST | SVHN |
|------|-------|--------------|------|
| FedAvg | ~95% | ~80% | ~74% |
| FedProx | ~90% | ~80% | ~48% |
| Ditto | ~75% | ~72% | ~70% |
| **FairDPFL-SCS (CNN)** | **98.39%** | **85.06%** | **88.05%** |
| **FairDPFL-SCS (VGG)** | **99.04%** | **89.19%** | **90.90%** |

**公平性方差对比:**
- FairDPFL-SCS: **1.50** (最优)
- FedAvg-MLP: 8.39
- FedAvg-CNN: 15.93
- FedAvg-VGG: 43.35

---

## 十一、实现建议

### 11.1 环境要求

```bash
# requirements.txt

# 深度学习框架
torch>=1.12.0
torchvision>=0.13.0

# 数据处理
numpy>=1.21.0
scipy>=1.7.0

# 可视化
matplotlib>=3.5.0
seaborn>=0.11.0

# 进度条
tqdm>=4.62.0

# 配置管理
pyyaml>=6.0

# 日志
tensorboard>=2.10.0
```

### 11.2 快速开始

```bash
# 1. 克隆项目
git clone https://github.com/your-repo/FairDPFL-SCS.git
cd FairDPFL-SCS

# 2. 安装依赖
pip install -r requirements.txt

# 3. 运行MNIST实验
python main.py --config configs/mnist_cnn.yaml

# 4. 运行FashionMNIST实验
python main.py --config configs/fashion_cnn.yaml
```

---

## 十二、常见问题 (FAQ)

**Q1: 为什么要使用伪标签？**
> 伪标签允许模型从自己的预测中学习，这在数据稀缺或半监督场景下特别有用，可以增强模型的泛化能力。

**Q2: 动态学习率如何工作？**
> 使用StepLR调度器，每`step_size`个epoch将学习率乘以`gamma`（0.99），实现渐进式衰减。

**Q3: 如何处理系统异构性？**
> 通过战略客户端选择，优先选择计算能力较强的客户端，同时确保公平性。

**Q4: Dirichlet参数α的作用？**
> α越小，数据分布越偏斜（更non-IID）；α越大，分布越均匀。论文使用α=0.5模拟真实场景。

---

希望这份详细的架构解析能帮助你理解FairDPFL-SCS的完整实现！如有疑问，欢迎继续探讨。
