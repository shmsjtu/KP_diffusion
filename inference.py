import torch
import argparse
import numpy as np
from tqdm import tqdm

from Model import KnapsackDiffusionModel, DiffusionScheduler, greedy_decode
from dataset import KnapsackDataset, collate_fn
from torch.utils.data import DataLoader


@torch.no_grad()
def generate_solution(
    model,
    scheduler,
    features,
    capacity,
    device,
    num_inference_steps=None
):
    """
    生成背包问题的解

    Args:
        model: 扩散模型
        scheduler: 调度器
        features: (batch, N, 2) - 问题特征
        capacity: (batch, 1) - 容量
        device: 设备
        num_inference_steps: 推理步数 (默认使用训练时的步数)

    Returns:
        heatmap: (batch, N) - 生成的热图
        intermediate_steps: 中间步骤的热图列表
    """
    model.eval()
    batch_size, n_items, _ = features.shape

    if num_inference_steps is None:
        num_inference_steps = scheduler.num_timesteps

    # 从纯噪声开始
    x_t = torch.randn(batch_size, n_items, device=device)

    # 保存中间步骤
    intermediate_steps = []
    save_interval = max(num_inference_steps // 10, 1)

    # 逐步去噪
    for i, t in enumerate(tqdm(reversed(range(num_inference_steps)), desc='Generating', total=num_inference_steps)):
        t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
        x_t, x_0_pred = scheduler.denoise_step(model, x_t, t_batch, features, capacity)

        # 保存中间结果
        if i % save_interval == 0:
            intermediate_steps.append(x_0_pred.cpu().clone())

    heatmap = x_t
    return heatmap, intermediate_steps


def visualize_solution(values, weights, capacity, solution, optimal_solution=None):
    """可视化解"""
    print("\n" + "="*60)
    print("SOLUTION VISUALIZATION")
    print("="*60)

    n_items = len(values)

    print(f"\nCapacity: {capacity:.0f}")
    print(f"Number of items: {n_items}")

    # 计算解的统计信息
    selected_items = np.where(solution > 0.5)[0]
    total_value = np.sum(values[selected_items])
    total_weight = np.sum(weights[selected_items])

    print(f"\nGenerated Solution:")
    print(f"  Selected items: {len(selected_items)}")
    print(f"  Total value: {total_value:.0f}")
    print(f"  Total weight: {total_weight:.0f} / {capacity:.0f}")
    print(f"  Feasible: {'Yes' if total_weight <= capacity else 'No'}")

    if optimal_solution is not None:
        opt_items = np.where(optimal_solution > 0.5)[0]
        opt_value = np.sum(values[opt_items])
        opt_weight = np.sum(weights[opt_items])
        gap = (opt_value - total_value) / opt_value * 100

        print(f"\nOptimal Solution:")
        print(f"  Selected items: {len(opt_items)}")
        print(f"  Total value: {opt_value:.0f}")
        print(f"  Total weight: {opt_weight:.0f} / {capacity:.0f}")
        print(f"\nOptimality Gap: {gap:.2f}%")

    # 显示选中的物品
    print(f"\nSelected items details:")
    print(f"{'Item':<6} {'Value':<8} {'Weight':<8} {'Selected':<10}")
    print("-" * 35)
    for i in range(n_items):
        selected = "✓" if solution[i] > 0.5 else ""
        print(f"{i:<6} {values[i]:<8.0f} {weights[i]:<8.0f} {selected:<10}")

    print("="*60)


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # 加载checkpoint
    print(f'Loading model from {args.checkpoint}...')
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model_args = checkpoint['args']

    # 创建模型
    model = KnapsackDiffusionModel(
        n_items=model_args['n_items'],
        d_model=model_args['d_model'],
        n_heads=model_args['n_heads'],
        n_layers=model_args['n_layers'],
        d_ff=model_args['d_ff'],
        dropout=model_args['dropout'],
        max_timesteps=model_args['num_timesteps']
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    print('Model loaded successfully!')

    # 创建调度器
    scheduler = DiffusionScheduler(
        num_timesteps=model_args['num_timesteps'],
        beta_start=model_args['beta_start'],
        beta_end=model_args['beta_end']
    ).to(device)

    if args.test_dataset:
        # 在测试集上评估
        print('Creating test dataset...')
        test_dataset = KnapsackDataset(
            n_items=model_args['n_items'],
            num_samples=args.num_test_samples,
            capacity_ratio=model_args['capacity_ratio'],
            seed=999
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_fn
        )

        print('Evaluating on test set...')
        total_gap = 0
        total_feasible = 0
        num_samples = 0

        for batch in tqdm(test_loader, desc='Testing'):
            features = batch['features'].to(device)
            capacity = batch['capacity'].to(device)
            optimal_value = batch['optimal_value'].to(device)
            values = batch['values'].to(device)
            weights = batch['weights'].to(device)

            # 生成解
            heatmap, _ = generate_solution(
                model, scheduler, features, capacity, device,
                num_inference_steps=args.num_inference_steps
            )

            # 贪心解码
            pred_solution, pred_value = greedy_decode(
                heatmap, values, weights, capacity.squeeze(-1)
            )

            # 统计
            gap = (optimal_value.squeeze(-1) - pred_value) / (optimal_value.squeeze(-1) + 1e-8)
            total_gap += gap.sum().item()

            total_weight = torch.sum(weights * pred_solution, dim=1)
            feasible = (total_weight <= capacity.squeeze(-1)).float()
            total_feasible += feasible.sum().item()

            num_samples += features.shape[0]

        avg_gap = total_gap / num_samples * 100
        feasibility_rate = total_feasible / num_samples * 100

        print(f'\nTest Results:')
        print(f'  Optimality Gap: {avg_gap:.2f}%')
        print(f'  Feasibility Rate: {feasibility_rate:.2f}%')

    else:
        # 单个实例演示
        print('\nGenerating a random knapsack instance...')
        np.random.seed(args.seed)

        n_items = model_args['n_items']
        values = np.random.randint(1, 101, size=n_items)
        weights = np.random.randint(1, 51, size=n_items)
        capacity = int(np.sum(weights) * model_args['capacity_ratio'])

        # 求最优解
        from dataset import KnapsackDataset
        dataset = KnapsackDataset(n_items=n_items, num_samples=1)
        optimal_solution, optimal_value = dataset._solve_knapsack(values, weights, capacity)

        # 准备输入
        features = torch.FloatTensor(np.stack([values, weights], axis=-1)).unsqueeze(0).to(device)
        capacity_tensor = torch.FloatTensor([[capacity]]).to(device)

        # 生成解
        print('Generating solution with diffusion model...')
        heatmap, intermediate_steps = generate_solution(
            model, scheduler, features, capacity_tensor, device,
            num_inference_steps=args.num_inference_steps
        )

        # 贪心解码
        pred_solution, pred_value = greedy_decode(
            heatmap,
            torch.FloatTensor(values).unsqueeze(0).to(device),
            torch.FloatTensor(weights).unsqueeze(0).to(device),
            torch.FloatTensor([capacity]).to(device)
        )

        # 可视化
        visualize_solution(
            values, weights, capacity,
            pred_solution[0].cpu().numpy(),
            optimal_solution
        )

        # 显示热图
        if args.show_heatmap:
            print("\nHeatmap values (sigmoid probabilities):")
            probs = torch.sigmoid(heatmap[0]).cpu().numpy()
            for i, p in enumerate(probs):
                print(f"Item {i}: {p:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Inference with Diffusion Model')

    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pt',
                        help='Path to model checkpoint')
    parser.add_argument('--num_inference_steps', type=int, default=None,
                        help='Number of inference steps (default: same as training)')
    parser.add_argument('--test_dataset', action='store_true',
                        help='Evaluate on test dataset')
    parser.add_argument('--num_test_samples', type=int, default=1000,
                        help='Number of test samples')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for testing')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for single instance demo')
    parser.add_argument('--show_heatmap', action='store_true',
                        help='Show heatmap values')

    args = parser.parse_args()
    main(args)
