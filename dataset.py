import torch
import numpy as np
from torch.utils.data import Dataset
from typing import Tuple


class KnapsackDataset(Dataset):
    """
    0-1背包问题数据集

    每个实例包含:
        - N个物品，每个物品有价值和重量
        - 背包容量C
        - 最优解 (通过动态规划求得)
    """
    def __init__(
        self,
        n_items=20,
        num_samples=10000,
        value_range=(1, 100),
        weight_range=(1, 50),
        capacity_ratio=0.5,
        seed=42
    ):
        """
        Args:
            n_items: 物品数量
            num_samples: 数据集样本数
            value_range: 价值范围 (min, max)
            weight_range: 重量范围 (min, max)
            capacity_ratio: 容量占总重量的比例
            seed: 随机种子
        """
        self.n_items = n_items
        self.num_samples = num_samples
        self.value_range = value_range
        self.weight_range = weight_range
        self.capacity_ratio = capacity_ratio

        np.random.seed(seed)
        torch.manual_seed(seed)

        # 生成数据
        self.data = self._generate_data()

    def _generate_data(self):
        """生成背包问题实例和最优解"""
        data = []

        for _ in range(self.num_samples):
            # 随机生成物品价值和重量
            values = np.random.randint(
                self.value_range[0],
                self.value_range[1] + 1,
                size=self.n_items
            )
            weights = np.random.randint(
                self.weight_range[0],
                self.weight_range[1] + 1,
                size=self.n_items
            )

            # 根据总重量设置容量
            total_weight = np.sum(weights)
            capacity = int(total_weight * self.capacity_ratio)

            # 求解最优解
            optimal_solution, optimal_value = self._solve_knapsack(
                values, weights, capacity
            )

            data.append({
                'values': torch.FloatTensor(values),
                'weights': torch.FloatTensor(weights),
                'capacity': torch.FloatTensor([capacity]),
                'optimal_solution': torch.FloatTensor(optimal_solution),
                'optimal_value': torch.FloatTensor([optimal_value])
            })

        return data

    def _solve_knapsack(self, values, weights, capacity):
        """
        动态规划求解0-1背包问题

        Returns:
            solution: 最优解二进制向量
            max_value: 最优值
        """
        n = len(values)

        # DP表: dp[i][w] = 前i个物品，容量为w时的最大价值
        dp = np.zeros((n + 1, capacity + 1), dtype=np.int32)

        for i in range(1, n + 1):
            for w in range(capacity + 1):
                # 不选第i个物品
                dp[i][w] = dp[i-1][w]

                # 选第i个物品
                if weights[i-1] <= w:
                    dp[i][w] = max(
                        dp[i][w],
                        dp[i-1][w - weights[i-1]] + values[i-1]
                    )

        # 回溯找到解
        solution = np.zeros(n, dtype=np.float32)
        w = capacity
        for i in range(n, 0, -1):
            if dp[i][w] != dp[i-1][w]:
                solution[i-1] = 1
                w -= weights[i-1]

        max_value = dp[n][capacity]

        return solution, max_value

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.data[idx]

    def get_problem_features(self, idx):
        """获取问题特征用于模型输入"""
        item = self.data[idx]

        # 拼接价值和重量 (N, 2)
        features = torch.stack([item['values'], item['weights']], dim=-1)

        return {
            'features': features,
            'capacity': item['capacity'],
            'optimal_solution': item['optimal_solution'],
            'optimal_value': item['optimal_value']
        }


def collate_fn(batch):
    """DataLoader的collate函数"""
    values = torch.stack([item['values'] for item in batch])
    weights = torch.stack([item['weights'] for item in batch])
    capacity = torch.stack([item['capacity'] for item in batch])
    optimal_solution = torch.stack([item['optimal_solution'] for item in batch])
    optimal_value = torch.stack([item['optimal_value'] for item in batch])

    # 组合特征 (batch, N, 2)
    features = torch.stack([values, weights], dim=-1)

    return {
        'features': features,
        'capacity': capacity,
        'optimal_solution': optimal_solution,
        'optimal_value': optimal_value,
        'values': values,
        'weights': weights
    }


if __name__ == '__main__':
    # 测试数据集
    dataset = KnapsackDataset(n_items=20, num_samples=100)
    print(f"Dataset size: {len(dataset)}")

    sample = dataset[0]
    print(f"\nSample 0:")
    print(f"Values: {sample['values']}")
    print(f"Weights: {sample['weights']}")
    print(f"Capacity: {sample['capacity']}")
    print(f"Optimal solution: {sample['optimal_solution']}")
    print(f"Optimal value: {sample['optimal_value']}")

    # 验证解的可行性
    total_weight = torch.sum(sample['weights'] * sample['optimal_solution'])
    total_value = torch.sum(sample['values'] * sample['optimal_solution'])
    print(f"Total weight: {total_weight} / {sample['capacity']}")
    print(f"Total value: {total_value}")
