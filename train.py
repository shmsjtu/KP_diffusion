import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import argparse

from Model import KnapsackDiffusionModel, DiffusionScheduler, greedy_decode
from dataset import KnapsackDataset, collate_fn


def train_epoch(model, scheduler, dataloader, optimizer, device, epoch):
    """训练一个epoch"""
    model.train()
    total_loss = 0

    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    for batch_idx, batch in enumerate(pbar):
        # 移动到设备
        features = batch['features'].to(device)
        capacity = batch['capacity'].to(device)
        optimal_solution = batch['optimal_solution'].to(device)

        batch_size = features.shape[0]

        # 随机采样时间步
        t = torch.randint(0, scheduler.num_timesteps, (batch_size,), device=device)

        # 前向扩散: 给最优解加噪
        noise = torch.randn_like(optimal_solution)
        x_t, _ = scheduler.add_noise(optimal_solution, t, noise)

        # 预测噪声
        noise_pred = model(x_t, t.float(), features, capacity)

        # 计算损失 (MSE)
        loss = nn.functional.mse_loss(noise_pred, noise)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})

    avg_loss = total_loss / len(dataloader)
    return avg_loss


@torch.no_grad()
def evaluate(model, scheduler, dataloader, device):
    """评估模型性能"""
    model.eval()

    total_gap = 0
    total_feasible = 0
    num_samples = 0

    for batch in tqdm(dataloader, desc='Evaluating'):
        features = batch['features'].to(device)
        capacity = batch['capacity'].to(device)
        optimal_solution = batch['optimal_solution'].to(device)
        optimal_value = batch['optimal_value'].to(device)
        values = batch['values'].to(device)
        weights = batch['weights'].to(device)

        batch_size = features.shape[0]

        # 从纯噪声开始反向生成
        x_t = torch.randn_like(optimal_solution)

        # 逐步去噪
        for t in reversed(range(scheduler.num_timesteps)):
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
            x_t, _ = scheduler.denoise_step(model, x_t, t_batch, features, capacity)

        # x_t 现在是预测的热图
        heatmap = x_t

        # 贪心解码
        pred_solution, pred_value = greedy_decode(
            heatmap, values, weights, capacity.squeeze(-1)
        )

        # 计算优化间隙
        gap = (optimal_value.squeeze(-1) - pred_value) / (optimal_value.squeeze(-1) + 1e-8)
        total_gap += gap.sum().item()

        # 检查可行性
        total_weight = torch.sum(weights * pred_solution, dim=1)
        feasible = (total_weight <= capacity.squeeze(-1)).float()
        total_feasible += feasible.sum().item()

        num_samples += batch_size

    avg_gap = total_gap / num_samples * 100
    feasibility_rate = total_feasible / num_samples * 100

    return avg_gap, feasibility_rate


def main(args):
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # 创建数据集
    print('Creating datasets...')
    train_dataset = KnapsackDataset(
        n_items=args.n_items,
        num_samples=args.train_samples,
        capacity_ratio=args.capacity_ratio,
        seed=42
    )
    val_dataset = KnapsackDataset(
        n_items=args.n_items,
        num_samples=args.val_samples,
        capacity_ratio=args.capacity_ratio,
        seed=123
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn
    )

    # 创建模型
    print('Creating model...')
    model = KnapsackDiffusionModel(
        n_items=args.n_items,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        max_timesteps=args.num_timesteps
    ).to(device)

    # 扩散调度器
    scheduler = DiffusionScheduler(
        num_timesteps=args.num_timesteps,
        beta_start=args.beta_start,
        beta_end=args.beta_end
    ).to(device)

    # 优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # 学习率调度
    lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.01
    )

    # 训练循环
    print('Starting training...')
    best_gap = float('inf')

    for epoch in range(1, args.epochs + 1):
        # 训练
        train_loss = train_epoch(model, scheduler, train_loader, optimizer, device, epoch)
        print(f'Epoch {epoch}: Train Loss = {train_loss:.4f}')

        # 验证
        if epoch % args.eval_interval == 0:
            avg_gap, feasibility = evaluate(model, scheduler, val_loader, device)
            print(f'Validation - Gap: {avg_gap:.2f}%, Feasibility: {feasibility:.2f}%')

            # 保存最佳模型
            if avg_gap < best_gap:
                best_gap = avg_gap
                os.makedirs('checkpoints', exist_ok=True)
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'gap': avg_gap,
                    'args': vars(args)
                }, 'checkpoints/best_model.pt')
                print(f'Saved best model with gap {avg_gap:.2f}%')

        # 更新学习率
        lr_scheduler.step()

        # 定期保存checkpoint
        if epoch % args.save_interval == 0:
            os.makedirs('checkpoints', exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'args': vars(args)
            }, f'checkpoints/checkpoint_epoch_{epoch}.pt')

    print('Training completed!')
    print(f'Best validation gap: {best_gap:.2f}%')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Diffusion Model for Knapsack Problem')

    # 数据参数
    parser.add_argument('--n_items', type=int, default=20, help='Number of items')
    parser.add_argument('--train_samples', type=int, default=10000, help='Training samples')
    parser.add_argument('--val_samples', type=int, default=1000, help='Validation samples')
    parser.add_argument('--capacity_ratio', type=float, default=0.5, help='Capacity ratio')

    # 模型参数
    parser.add_argument('--d_model', type=int, default=256, help='Model dimension')
    parser.add_argument('--n_heads', type=int, default=8, help='Number of attention heads')
    parser.add_argument('--n_layers', type=int, default=6, help='Number of transformer layers')
    parser.add_argument('--d_ff', type=int, default=1024, help='Feed-forward dimension')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')

    # 扩散参数
    parser.add_argument('--num_timesteps', type=int, default=100, help='Number of diffusion steps')
    parser.add_argument('--beta_start', type=float, default=1e-4, help='Beta start')
    parser.add_argument('--beta_end', type=float, default=0.02, help='Beta end')

    # 训练参数
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader workers')

    # 其他
    parser.add_argument('--eval_interval', type=int, default=5, help='Evaluation interval')
    parser.add_argument('--save_interval', type=int, default=10, help='Save interval')

    args = parser.parse_args()
    main(args)
