import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def build_sequential_patch_layout(num_nodes: int, patch_size: int) -> Tuple[Tensor, Tensor]:
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    patch_count = (num_nodes + patch_size - 1) // patch_size
    patch = torch.zeros((patch_count, patch_size), dtype=torch.long)
    mask = torch.zeros((patch_count, patch_size), dtype=torch.bool)
    for node_idx in range(num_nodes):
        patch[node_idx // patch_size, node_idx % patch_size] = node_idx
        mask[node_idx // patch_size, node_idx % patch_size] = True
    return patch, mask


def build_layout_from_cluster_ids(cluster_ids: Tensor, num_nodes: int) -> Tuple[Tensor, Tensor]:
    cluster_ids = cluster_ids.to(torch.long).view(-1)
    if cluster_ids.numel() != num_nodes:
        raise ValueError(
            f"Expected {num_nodes} cluster ids, got {cluster_ids.numel()}"
        )

    unique_ids = torch.unique(cluster_ids, sorted=True)
    clusters = []
    for cluster_id in unique_ids.tolist():
        members = torch.where(cluster_ids == cluster_id)[0]
        if members.numel() == 0:
            continue
        clusters.append(members)

    if not clusters:
        raise ValueError("Cluster file did not produce any non-empty clusters")

    total_members = sum(cluster.numel() for cluster in clusters)
    if total_members != num_nodes:
        raise ValueError(
            f"Cluster layout does not cover all nodes exactly once: {total_members} vs {num_nodes}"
        )

    max_cluster_size = max(cluster.numel() for cluster in clusters)
    cluster_index = torch.zeros((len(clusters), max_cluster_size), dtype=torch.long)
    cluster_mask = torch.zeros((len(clusters), max_cluster_size), dtype=torch.bool)
    for cluster_idx, members in enumerate(clusters):
        cluster_index[cluster_idx, : members.numel()] = members
        cluster_mask[cluster_idx, : members.numel()] = True
    return cluster_index, cluster_mask


def load_cluster_layout(cluster_file: str, num_nodes: int) -> Tuple[Tensor, Tensor]:
    path = Path(cluster_file)
    if not path.exists():
        raise FileNotFoundError(f"Cluster file not found: {cluster_file}")

    if path.suffix == ".json":
        payload = json.loads(path.read_text())
        if "cluster_ids" not in payload:
            raise ValueError("JSON cluster file must contain 'cluster_ids'")
        cluster_ids = torch.tensor(payload["cluster_ids"], dtype=torch.long)
        return build_layout_from_cluster_ids(cluster_ids, num_nodes)

    if path.suffix == ".npy":
        loaded = torch.from_numpy(np.load(path, allow_pickle=True))
        if loaded.ndim == 1:
            return build_layout_from_cluster_ids(loaded, num_nodes)
        raise ValueError("NPY cluster file must contain a 1D cluster id array")

    if path.suffix == ".npz":
        npz = np.load(path, allow_pickle=True)
        if "cluster_index" in npz and "cluster_mask" in npz:
            cluster_index = torch.as_tensor(npz["cluster_index"], dtype=torch.long)
            cluster_mask = torch.as_tensor(npz["cluster_mask"], dtype=torch.bool)
            return cluster_index, cluster_mask
        if "cluster_ids" in npz:
            cluster_ids = torch.as_tensor(npz["cluster_ids"], dtype=torch.long)
            return build_layout_from_cluster_ids(cluster_ids, num_nodes)
        raise ValueError(
            "NPZ cluster file must contain either cluster_index/cluster_mask or cluster_ids"
        )

    raise ValueError(
        f"Unsupported cluster file format for {cluster_file}. Use .json, .npy, or .npz."
    )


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
        num_nodes: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        patch_size: int = 16,
        use_patch_attn: bool = True,
        cluster_file: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_nodes = num_nodes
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

        if cluster_file:
            cluster_index, cluster_mask = load_cluster_layout(cluster_file, num_nodes)
        else:
            cluster_index, cluster_mask = build_sequential_patch_layout(num_nodes, patch_size)

        self.register_buffer("cluster_index", cluster_index, persistent=False)
        self.register_buffer("cluster_mask", cluster_mask, persistent=False)

    def _scatter_back(self, base: Tensor, patch_index: Tensor, patch_mask: Tensor, patch_x: Tensor) -> Tensor:
        output = base.clone()
        patch_count = patch_index.shape[0]
        for patch_id in range(patch_count):
            valid = patch_mask[patch_id]
            idx = patch_index[patch_id, valid]
            output[:, idx, :] = patch_x[:, patch_id, valid, :]
        return output

    def forward(self, x: Tensor) -> Tensor:
        batch_size, num_nodes, _ = x.shape
        if num_nodes != self.num_nodes:
            raise ValueError(
                f"BiLevelTransformerEncoder expected num_nodes={self.num_nodes}, got {num_nodes}"
            )

        patch_index = self.cluster_index.to(x.device)
        patch_mask = self.cluster_mask.to(x.device)
        patch_count, patch_width = patch_index.shape

        mask = patch_mask.unsqueeze(0).unsqueeze(-1).to(x.dtype)
        # Build a per-patch token mask of shape [patch_count, patch_width, patch_width].
        # Each patch only attends within its own valid (non-padded) members.
        attn_mask = (patch_mask.unsqueeze(2) & patch_mask.unsqueeze(1)).int()

        x_norm = self.node_norm(x)
        patch_x = x_norm[:, patch_index, :]
        patch_x = patch_x * mask
        patch_x = patch_x.reshape(batch_size * patch_count, patch_width, self.d_model)
        patch_attn_mask = attn_mask.unsqueeze(0).expand(batch_size, patch_count, patch_width, patch_width)
        patch_attn_mask = patch_attn_mask.reshape(batch_size * patch_count, patch_width, patch_width)

        patch_x, attn = self.node_transformer(patch_x, patch_attn_mask)
        patch_x = self.node_ffn(patch_x)
        patch_x = patch_x.reshape(batch_size, patch_count, patch_width, self.d_model)
        patch_x = patch_x * mask

        if self.use_patch_attn:
            valid_counts = mask.sum(dim=2).clamp(min=1.0)
            patch_repr = patch_x.sum(dim=2) / valid_counts
            patch_repr = self.patch_norm(patch_repr)
            patch_repr, _ = self.patch_transformer(patch_repr)
            patch_repr = self.patch_ffn(patch_repr)
            patch_repr = patch_repr.unsqueeze(2).expand(-1, -1, patch_width, -1)
            fused = torch.cat([patch_x, patch_repr], dim=-1)
            patch_x = F.relu(self.fuse_lin(fused)) + patch_x
            patch_x = patch_x * mask

        x_out = self._scatter_back(x, patch_index, patch_mask, patch_x)

        mean_attn = attn.mean(dim=1).reshape(batch_size, patch_count, patch_width, patch_width)
        full_attn = torch.zeros(batch_size, num_nodes, num_nodes, device=x.device)
        for p in range(patch_count):
            valid = patch_mask[p]
            idx = patch_index[p, valid]
            patch_attn = mean_attn[:, p][:, valid][:, :, valid]
            full_attn[:, idx.unsqueeze(1), idx.unsqueeze(0)] = patch_attn
        self.attention_weights = full_attn
        return x_out

    def get_attention_weights(self) -> Optional[Tensor]:
        return self.attention_weights
