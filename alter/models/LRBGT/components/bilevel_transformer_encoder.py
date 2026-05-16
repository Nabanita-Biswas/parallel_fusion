from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def build_sequential_patch_index(num_nodes: int, patch_size: int) -> Tensor:
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    patch_count = (num_nodes + patch_size - 1) // patch_size
    patch = torch.full((patch_count, patch_size), num_nodes - 1, dtype=torch.long)
    for node_idx in range(num_nodes):
        patch[node_idx // patch_size, node_idx % patch_size] = node_idx
    return patch


class ScaledDotProductAttention(nn.Module):
    def __init__(self, temperature: float, dropout: float = 0.1):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(dropout)

    def forward(self, q: Tensor, k: Tensor, v: Tensor, mask: Optional[Tensor] = None):
        attn = torch.matmul(q / self.temperature, k.transpose(-2, -1))
        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)
        attn = self.dropout(F.softmax(attn, dim=-1))
        output = torch.matmul(attn, v)
        return output, attn


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, channels: int, n_head: int, dropout: float = 0.1):
        super().__init__()
        if channels % n_head != 0:
            raise ValueError(f"channels={channels} must be divisible by n_head={n_head}")
        self.channels = channels
        self.n_head = n_head
        self.head_dim = channels // n_head
        self.w_qs = nn.Linear(channels, channels, bias=False)
        self.w_ks = nn.Linear(channels, channels, bias=False)
        self.w_vs = nn.Linear(channels, channels, bias=False)
        self.fc = nn.Linear(channels, channels, bias=False)
        self.attention = ScaledDotProductAttention(self.head_dim ** 0.5, dropout)

    def forward(self, x: Tensor, mask: Optional[Tensor] = None):
        batch_size, token_count, _ = x.shape
        residual = x

        q = self.w_qs(x).view(batch_size, token_count, self.n_head, self.head_dim).transpose(1, 2)
        k = self.w_ks(x).view(batch_size, token_count, self.n_head, self.head_dim).transpose(1, 2)
        v = self.w_vs(x).view(batch_size, token_count, self.n_head, self.head_dim).transpose(1, 2)

        if mask is not None:
            mask = mask.unsqueeze(1)
        q, attn = self.attention(q, k, v, mask=mask)
        q = q.transpose(1, 2).contiguous().view(batch_size, token_count, self.channels)
        q = self.fc(q)
        return q + residual, attn


class FeedForwardBlock(nn.Module):
    def __init__(self, channels: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.dropout = nn.Dropout(dropout)
        self.lin1 = nn.Linear(channels, dim_feedforward)
        self.lin2 = nn.Linear(dim_feedforward, channels)

    def forward(self, x: Tensor):
        residual = x
        x = self.norm(x)
        x = self.dropout(x)
        x = F.relu(self.lin1(x))
        x = self.lin2(x)
        return x + residual


class BiLevelTransformerEncoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        patch_size: int = 16,
        use_patch_attn: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.patch_size = patch_size
        self.use_patch_attn = use_patch_attn
        self.node_norm = nn.LayerNorm(d_model)
        self.node_transformer = MultiHeadSelfAttention(d_model, nhead, dropout)
        self.patch_norm = nn.LayerNorm(d_model)
        self.patch_transformer = MultiHeadSelfAttention(d_model, nhead, dropout)
        self.node_ffn = FeedForwardBlock(d_model, dim_feedforward, dropout)
        self.patch_ffn = FeedForwardBlock(d_model, dim_feedforward, dropout)
        self.fuse_lin = nn.Linear(2 * d_model, d_model)
        self.attention_weights: Optional[Tensor] = None

    def _get_patch_index(self, num_nodes: int, device: torch.device) -> Tensor:
        return build_sequential_patch_index(num_nodes, self.patch_size).to(device)

    def _scatter_back(self, base: Tensor, patch_index: Tensor, patch_x: Tensor) -> Tensor:
        output = base.clone()
        batch_size = base.shape[0]
        patch_count, patch_width = patch_index.shape
        batch_idx = torch.arange(batch_size, device=base.device).view(batch_size, 1, 1)
        batch_idx = batch_idx.expand(batch_size, patch_count, patch_width)
        node_idx = patch_index.unsqueeze(0).expand(batch_size, patch_count, patch_width)
        output[batch_idx, node_idx] = patch_x
        return output

    def forward(self, x: Tensor) -> Tensor:
        batch_size, num_nodes, _ = x.shape
        patch_index = self._get_patch_index(num_nodes, x.device)
        patch_count, patch_width = patch_index.shape

        mask = (patch_index != (num_nodes - 1)).float().unsqueeze(-1)
        attn_mask = torch.matmul(mask, mask.transpose(1, 2)).int()

        x_norm = self.node_norm(x)
        patch_x = x_norm[:, patch_index, :]
        patch_x = patch_x.reshape(batch_size * patch_count, patch_width, self.d_model)
        patch_attn_mask = attn_mask.unsqueeze(0).expand(batch_size, patch_count, patch_width, patch_width)
        patch_attn_mask = patch_attn_mask.reshape(batch_size * patch_count, patch_width, patch_width)

        patch_x, attn = self.node_transformer(patch_x, patch_attn_mask)
        patch_x = self.node_ffn(patch_x)
        patch_x = patch_x.reshape(batch_size, patch_count, patch_width, self.d_model)

        if self.use_patch_attn:
            patch_repr = patch_x.mean(dim=2)
            patch_repr = self.patch_norm(patch_repr)
            patch_repr, _ = self.patch_transformer(patch_repr)
            patch_repr = self.patch_ffn(patch_repr)
            patch_repr = patch_repr.unsqueeze(2).expand(-1, -1, patch_width, -1)
            fused = torch.cat([patch_x, patch_repr], dim=-1)
            patch_x = F.relu(self.fuse_lin(fused)) + patch_x

        x_out = self._scatter_back(x, patch_index, patch_x)

        mean_attn = attn.mean(dim=1).reshape(batch_size, patch_count, patch_width, patch_width)
        full_attn = torch.zeros(batch_size, num_nodes, num_nodes, device=x.device)
        for p in range(patch_count):
            idx = patch_index[p]
            full_attn[:, idx.unsqueeze(1), idx.unsqueeze(0)] = mean_attn[:, p]
        self.attention_weights = full_attn
        return x_out

    def get_attention_weights(self) -> Optional[Tensor]:
        return self.attention_weights
