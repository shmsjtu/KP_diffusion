# Diffusion Model for 0-1 Knapsack Problem

基于Transformer架构的扩散模型求解0-1背包组合优化问题。

## 核心思想

1. **问题表示**: 将背包问题的解表示为 {0,1}^N 向量
2. **扩散模型**: 使用扩散过程学习从噪声到最优解的映射
3. **热图生成**: 模型输出连续值热图，表示每个物品被选中的概率
4. **贪心解码**: 从热图通过贪心算法解码得到可行的二进制解

## 架构设计

### 1. 扩散模型架构
- **输入**:
  - 噪声解 x_t ∈ R^N
  - 时间步 t
  - 物品特征 (价值, 重量) ∈ R^{N×2}
  - 背包容量 C
- **编码器**: Transformer编码器 (multi-head attention)
- **输出**: 噪声预测 ε_θ(x_t, t)

### 2. 扩散过程
- **前向过程**: q(x_t | x_0) = N(√(α̅_t)x_0, (1-α̅_t)I)
- **反向过程**: p_θ(x_{t-1} | x_t) 通过神经网络参数化
- **训练目标**: 最小化噪声预测误差 ||ε - ε_θ(x_t, t)||²

### 3. 贪心解码
从生成的热图按概率从高到低选择物品，直到超过容量限制。

## 文件结构

```
KP_diffusion/
├── Model.py              # 扩散模型定义
│   ├── KnapsackDiffusionModel   # Transformer-based扩散模型
│   ├── DiffusionScheduler       # 扩散调度器
│   └── greedy_decode            # 贪心解码算法
├── dataset.py            # 数据集生成
│   └── KnapsackDataset          # 0-1背包问题数据集
├── train.py              # 训练脚本
├── inference.py          # 推理脚本
└── README.md             # 说明文档
```

## 使用方法

### 1. 训练模型

```bash
python train.py \
    --n_items 20 \
    --train_samples 10000 \
    --val_samples 1000 \
    --d_model 256 \
    --n_heads 8 \
    --n_layers 6 \
    --num_timesteps 100 \
    --batch_size 64 \
    --epochs 100 \
    --lr 1e-4
```

**主要参数**:
- `--n_items`: 物品数量 (默认: 20)
- `--d_model`: Transformer隐藏维度 (默认: 256)
- `--n_heads`: 注意力头数 (默认: 8)
- `--n_layers`: Transformer层数 (默认: 6)
- `--num_timesteps`: 扩散步数 (默认: 100)
- `--batch_size`: 批次大小 (默认: 64)
- `--epochs`: 训练轮数 (默认: 100)

### 2. 测试单个实例

```bash
python inference.py \
    --checkpoint checkpoints/best_model.pt \
    --show_heatmap
```

### 3. 在测试集上评估

```bash
python inference.py \
    --checkpoint checkpoints/best_model.pt \
    --test_dataset \
    --num_test_samples 1000 \
    --batch_size 64
```

### 4. 测试数据集生成

```bash
python dataset.py
```

## 模型参数

### 默认配置
- **模型维度**: d_model=256
- **注意力头数**: n_heads=8
- **Transformer层数**: n_layers=6
- **前馈网络维度**: d_ff=1024
- **扩散步数**: T=100
- **噪声调度**: β_start=1e-4, β_end=0.02

### 数据集配置
- **物品数量**: N=20
- **价值范围**: [1, 100]
- **重量范围**: [1, 50]
- **容量比例**: 0.5 (总重量的50%)

## 实验结果

模型训练后的预期性能:
- **优化间隙**: < 5% (与最优解的差距)
- **可行性率**: > 95% (生成的解满足容量约束)

## 扩展方向

1. **更复杂的约束**: 多约束背包问题、多维背包
2. **更大规模**: 增加物品数量到100+
3. **其他组合优化问题**:
   - 旅行商问题 (TSP)
   - 车辆路径问题 (VRP)
   - 图着色问题
4. **改进解码策略**:
   - Beam search
   - 动态规划后处理
   - 修复启发式

## 依赖库

```bash
pip install torch numpy tqdm
```

## 引用

如果使用本代码，请考虑引用相关工作:
- Denoising Diffusion Probabilistic Models (DDPM)
- Transformer架构
- 组合优化的学习方法

## License

MIT License
