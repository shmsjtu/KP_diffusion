import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SinusoidalPositionalEncoding(nn.Module):
    """正弦位置编码，用于时间步嵌入"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class TransformerBlock(nn.Module):
    """Transformer编码器块"""
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x, mask=None):
        # Self-attention
        attn_out, _ = self.attention(x, x, x, attn_mask=mask)
        x = self.norm1(x + attn_out)

        # Feed-forward
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x


class KnapsackDiffusionModel(nn.Module):
    """
    基于Transformer的扩散模型用于0-1背包问题

    输入:
        - x_t: shape (batch, N) - 噪声解向量 [0,1]范围
        - t: shape (batch,) - 时间步
        - problem_features: shape (batch, N, 2) - 每个物品的[价值, 重量]
        - capacity: shape (batch, 1) - 背包容量

    输出:
        - 噪声预测: shape (batch, N) - 预测的噪声
    """
    def __init__(
        self,
        n_items,
        d_model=256,
        n_heads=8,
        n_layers=6,
        d_ff=1024,
        dropout=0.1,
        max_timesteps=1000
    ):
        super().__init__()
        self.n_items = n_items
        self.d_model = d_model
        self.max_timesteps = max_timesteps

        # 时间步嵌入
        self.time_embed = nn.Sequential(
            SinusoidalPositionalEncoding(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model)
        )

        # 物品特征编码 (价值, 重量)
        self.item_feature_embed = nn.Linear(2, d_model)

        # 当前解状态嵌入 (x_t)
        self.solution_embed = nn.Linear(1, d_model)

        # 容量嵌入
        self.capacity_embed = nn.Linear(1, d_model)

        # 位置编码
        self.pos_encoding = nn.Parameter(torch.randn(1, n_items + 1, d_model) * 0.02)

        # Transformer编码器
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        # 输出层: 预测噪声
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1)
        )

    def forward(self, x_t, t, problem_features, capacity):
        """
        前向传播

        Args:
            x_t: (batch, N) - 当前噪声解
            t: (batch,) - 时间步
            problem_features: (batch, N, 2) - [价值, 重量]
            capacity: (batch, 1) - 容量

        Returns:
            noise_pred: (batch, N) - 预测的噪声
        """
        batch_size = x_t.shape[0]

        # 时间步嵌入 (batch, d_model)
        t_embed = self.time_embed(t)

        # 物品特征嵌入 (batch, N, d_model)
        item_embed = self.item_feature_embed(problem_features)

        # 当前解嵌入 (batch, N, d_model)
        sol_embed = self.solution_embed(x_t.unsqueeze(-1))

        # 组合物品特征和解状态
        x = item_embed + sol_embed

        # 添加位置编码
        x = x + self.pos_encoding[:, 1:, :]

        # 容量token (batch, 1, d_model)
        cap_token = self.capacity_embed(capacity.unsqueeze(1))
        cap_token = cap_token + self.pos_encoding[:, :1, :]

        # 时间步信息融入
        t_embed_expanded = t_embed.unsqueeze(1).expand(-1, self.n_items, -1)
        x = x + t_embed_expanded

        # 拼接容量token和物品tokens
        x = torch.cat([cap_token, x], dim=1)  # (batch, N+1, d_model)

        # Transformer编码
        for block in self.transformer_blocks:
            x = block(x)

        # 取出物品tokens (去掉容量token)
        x = x[:, 1:, :]  # (batch, N, d_model)

        # 预测噪声
        noise_pred = self.output_proj(x).squeeze(-1)  # (batch, N)

        return noise_pred


class DiffusionScheduler:
    """
    扩散过程调度器 - 管理前向和反向过程
    使用线性噪声调度
    """
    def __init__(self, num_timesteps=1000, beta_start=1e-4, beta_end=0.02):
        self.num_timesteps = num_timesteps

        # 线性beta调度
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)

        # 计算方差
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        # 后验方差
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )

    def add_noise(self, x_0, t, noise=None):
        """
        前向扩散: q(x_t | x_0)

        Args:
            x_0: (batch, N) - 原始解
            t: (batch,) - 时间步
            noise: (batch, N) - 噪声 (可选)

        Returns:
            x_t: 加噪后的解
            noise: 使用的噪声
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        sqrt_alpha_prod = self.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alpha_prod = self.sqrt_one_minus_alphas_cumprod[t]

        # 扩展维度以匹配x_0
        sqrt_alpha_prod = sqrt_alpha_prod.view(-1, 1)
        sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.view(-1, 1)

        x_t = sqrt_alpha_prod * x_0 + sqrt_one_minus_alpha_prod * noise
        return x_t, noise

    def denoise_step(self, model, x_t, t, problem_features, capacity):
        """
        反向去噪一步: p(x_{t-1} | x_t)

        Args:
            model: 扩散模型
            x_t: (batch, N) - 当前噪声解
            t: (batch,) - 当前时间步
            problem_features: (batch, N, 2)
            capacity: (batch, 1)

        Returns:
            x_{t-1}: 去噪后的解
        """
        # 预测噪声
        noise_pred = model(x_t, t.float(), problem_features, capacity)

        # 获取系数
        alpha = self.alphas[t].view(-1, 1)
        alpha_cumprod = self.alphas_cumprod[t].view(-1, 1)
        beta = self.betas[t].view(-1, 1)

        # 计算 x_0 预测
        sqrt_alpha_cumprod = self.sqrt_alphas_cumprod[t].view(-1, 1)
        sqrt_one_minus_alpha_cumprod = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)

        x_0_pred = (x_t - sqrt_one_minus_alpha_cumprod * noise_pred) / sqrt_alpha_cumprod

        # 计算均值
        alpha_cumprod_prev = self.alphas_cumprod_prev[t].view(-1, 1)
        sqrt_alpha_cumprod_prev = torch.sqrt(alpha_cumprod_prev)

        # 后验均值
        coef1 = beta * sqrt_alpha_cumprod_prev / (1.0 - alpha_cumprod)
        coef2 = (1.0 - alpha_cumprod_prev) * torch.sqrt(alpha) / (1.0 - alpha_cumprod)
        mean = coef1 * x_0_pred + coef2 * x_t

        # 添加噪声 (t > 0时)
        if t[0] > 0:
            variance = self.posterior_variance[t].view(-1, 1)
            noise = torch.randn_like(x_t)
            x_prev = mean + torch.sqrt(variance) * noise
        else:
            x_prev = mean

        return x_prev, x_0_pred

    def to(self, device):
        """将所有张量移动到指定设备"""
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        self.alphas_cumprod_prev = self.alphas_cumprod_prev.to(device)
        self.sqrt_alphas_cumprod = self.sqrt_alphas_cumprod.to(device)
        self.sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod.to(device)
        self.posterior_variance = self.posterior_variance.to(device)
        return self


def greedy_decode(heatmap, values, weights, capacity):
    """
    贪心解码: 从热图得到可行解

    Args:
        heatmap: (batch, N) - 模型输出的热图 (连续值)
        values: (batch, N) - 物品价值
        weights: (batch, N) - 物品重量
        capacity: (batch,) - 背包容量

    Returns:
        solution: (batch, N) - 二进制解 {0, 1}^N
        total_value: (batch,) - 总价值
    """
    batch_size, n_items = heatmap.shape
    device = heatmap.device

    # 将热图映射到 [0, 1]
    probs = torch.sigmoid(heatmap)

    # 按概率排序
    sorted_indices = torch.argsort(probs, dim=1, descending=True)

    solution = torch.zeros_like(heatmap)
    total_value = torch.zeros(batch_size, device=device)
    current_weight = torch.zeros(batch_size, device=device)

    # 贪心选择
    for i in range(n_items):
        for b in range(batch_size):
            item_idx = sorted_indices[b, i]
            item_weight = weights[b, item_idx]
            item_value = values[b, item_idx]

            if current_weight[b] + item_weight <= capacity[b]:
                solution[b, item_idx] = 1
                current_weight[b] += item_weight
                total_value[b] += item_value

    return solution, total_value
