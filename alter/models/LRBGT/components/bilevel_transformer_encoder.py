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


def load_cluster_layout(cluster_file: str, num_nodes: int) -> Tuple[Tensor, Tensor, Tensor]:
    path = Path(cluster_file)
    if not path.exists():
        raise FileNotFoundError(f"Cluster file not found: {cluster_file}")

    if path.suffix == ".json":
        payload = json.loads(path.read_text())
        if "cluster_ids" not in payload:
            raise ValueError("JSON cluster file must contain 'cluster_ids'")
        cluster_ids = torch.tensor(payload["cluster_ids"], dtype=torch.long)
        cluster_index, cluster_mask = build_layout_from_cluster_ids(cluster_ids, num_nodes)
        return cluster_index, cluster_mask, cluster_mask.to(torch.float32)

    if path.suffix == ".npy":
        loaded = torch.from_numpy(np.load(path, allow_pickle=True))
        if loaded.ndim == 1:
            cluster_index, cluster_mask = build_layout_from_cluster_ids(loaded, num_nodes)
            return cluster_index, cluster_mask, cluster_mask.to(torch.float32)
        raise ValueError("NPY cluster file must contain a 1D cluster id array")

    if path.suffix == ".npz":
        npz = np.load(path, allow_pickle=True)
        if "cluster_index" in npz and "cluster_mask" in npz:
            cluster_index = torch.as_tensor(npz["cluster_index"], dtype=torch.long)
            cluster_mask = torch.as_tensor(npz["cluster_mask"], dtype=torch.bool)
            if "cluster_weight" in npz:
                cluster_weight = torch.as_tensor(npz["cluster_weight"], dtype=torch.float32)
            else:
                cluster_weight = cluster_mask.to(torch.float32)
            if cluster_weight.shape != cluster_index.shape:
                raise ValueError(
                    f"cluster_weight must match cluster_index shape, got {tuple(cluster_weight.shape)} "
                    f"vs {tuple(cluster_index.shape)}"
                )
            return cluster_index, cluster_mask, cluster_weight
        if "cluster_ids" in npz:
            cluster_ids = torch.as_tensor(npz["cluster_ids"], dtype=torch.long)
            cluster_index, cluster_mask = build_layout_from_cluster_ids(cluster_ids, num_nodes)
            return cluster_index, cluster_mask, cluster_mask.to(torch.float32)
        raise ValueError(
            "NPZ cluster file must contain either cluster_index/cluster_mask or cluster_ids"
        )

    raise ValueError(
        f"Unsupported cluster file format for {cluster_file}. Use .json, .npy, or .npz."
    )


def load_cluster_group_graph(cluster_file: Optional[str], num_nodes: int) -> Optional[Tensor]:
    if not cluster_file:
        return None
    path = Path(cluster_file)
    if path.suffix != ".npz" or not path.exists():
        return None
    npz = np.load(path, allow_pickle=True)
    if "group_graph" not in npz:
        return None
    graph = torch.as_tensor(npz["group_graph"], dtype=torch.float32)
    if graph.shape != (num_nodes, num_nodes):
        raise ValueError(
            f"group_graph must have shape {(num_nodes, num_nodes)}, got {tuple(graph.shape)}"
        )
    return graph


def compute_cluster_quality(
    cluster_index: Tensor,
    cluster_mask: Tensor,
    group_graph: Optional[Tensor],
    num_nodes: int,
    min_weight: float,
    alpha: float,
) -> Tensor:
    if group_graph is None:
        return torch.ones(cluster_index.shape[0], dtype=torch.float32)
    if not 0.0 <= min_weight <= 1.0:
        raise ValueError("cluster quality min_weight must be between 0 and 1")
    if alpha <= 0.0:
        raise ValueError("cluster quality alpha must be positive")

    graph = group_graph.abs().to(torch.float32)
    all_nodes = torch.arange(num_nodes)
    separations = []
    for patch_id in range(cluster_index.shape[0]):
        valid = cluster_mask[patch_id]
        members = cluster_index[patch_id, valid]
        outside_mask = torch.ones(num_nodes, dtype=torch.bool)
        outside_mask[members] = False
        outsiders = all_nodes[outside_mask]

        if members.numel() > 1:
            internal = graph[members][:, members]
            internal_mask = ~torch.eye(members.numel(), dtype=torch.bool)
            internal_score = internal[internal_mask].mean()
        else:
            internal_score = torch.tensor(0.0, dtype=torch.float32)

        if outsiders.numel() > 0:
            external_score = graph[members][:, outsiders].mean()
        else:
            external_score = torch.tensor(0.0, dtype=torch.float32)
        separations.append(internal_score / (external_score + 1e-6))

    sep = torch.stack(separations)
    if torch.isclose(sep.max(), sep.min()):
        normalized = torch.ones_like(sep)
    else:
        normalized = (sep - sep.min()) / (sep.max() - sep.min())
    quality = min_weight + (1.0 - min_weight) * normalized.pow(alpha)
    return quality.to(torch.float32)


class ScaledDotProductAttention(nn.Module):
    def __init__(self, temperature: float, dropout: float = 0.1):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(dropout)

    def forward(self, q: Tensor, k: Tensor, v: Tensor, mask: Optional[Tensor] = None):
        attn = torch.matmul(q / self.temperature, k.transpose(-2, -1))
        if mask is not None:
            mask = mask.to(device=attn.device, dtype=torch.bool)
            attn = attn.masked_fill(~mask, torch.finfo(attn.dtype).min)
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
        residual_gate: bool = False,
        gate_init: float = 0.25,
        gate_type: str = "global",
        cluster_quality_weighting: bool = False,
        cluster_quality_alpha: float = 1.0,
        cluster_quality_min: float = 0.25,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_nodes = num_nodes
        self.patch_size = patch_size
        self.use_patch_attn = use_patch_attn
        self.residual_gate = residual_gate
        self.gate_type = gate_type
        self.cluster_quality_weighting = cluster_quality_weighting
        self.node_norm = nn.LayerNorm(d_model)
        self.node_transformer = MultiHeadSelfAttention(d_model, nhead, dropout)
        self.patch_norm = nn.LayerNorm(d_model)
        self.patch_transformer = MultiHeadSelfAttention(d_model, nhead, dropout)
        self.node_ffn = FeedForwardBlock(d_model, dim_feedforward, dropout)
        self.patch_ffn = FeedForwardBlock(d_model, dim_feedforward, dropout)
        self.fuse_lin = nn.Linear(2 * d_model, d_model)
        self.attention_weights: Optional[Tensor] = None

        if cluster_file:
            cluster_index, cluster_mask, cluster_weight = load_cluster_layout(cluster_file, num_nodes)
        else:
            cluster_index, cluster_mask = build_sequential_patch_layout(num_nodes, patch_size)
            cluster_weight = cluster_mask.to(torch.float32)

        self.register_buffer("cluster_index", cluster_index, persistent=False)
        self.register_buffer("cluster_mask", cluster_mask, persistent=False)
        self.register_buffer("cluster_weight", cluster_weight, persistent=False)
        group_graph = load_cluster_group_graph(cluster_file, num_nodes)
        cluster_quality = compute_cluster_quality(
            cluster_index=cluster_index,
            cluster_mask=cluster_mask,
            group_graph=group_graph,
            num_nodes=num_nodes,
            min_weight=cluster_quality_min,
            alpha=cluster_quality_alpha,
        )
        self.register_buffer("cluster_quality", cluster_quality, persistent=False)
        if residual_gate:
            if not 0.0 < gate_init < 1.0:
                raise ValueError("gate_init must be between 0 and 1")
            if gate_type not in {"global", "node", "cluster"}:
                raise ValueError("gate_type must be one of: global, node, cluster")
            gate_logit = torch.logit(torch.tensor(float(gate_init)))
            if gate_type == "global":
                self.gate_logit = nn.Parameter(gate_logit)
            elif gate_type == "node":
                self.gate_logit = nn.Parameter(gate_logit.expand(1, num_nodes, 1).clone())
            else:
                self.gate_logit = nn.Parameter(gate_logit.expand(cluster_index.shape[0]).clone())
        else:
            self.register_parameter("gate_logit", None)

    def _scatter_back(
        self,
        base: Tensor,
        patch_index: Tensor,
        patch_mask: Tensor,
        patch_weight: Tensor,
        patch_x: Tensor,
    ) -> Tensor:
        output_sum = torch.zeros_like(base)
        output_weight = torch.zeros(base.shape[1], dtype=base.dtype, device=base.device)
        patch_count = patch_index.shape[0]
        for patch_id in range(patch_count):
            valid = patch_mask[patch_id]
            idx = patch_index[patch_id, valid]
            weight = patch_weight[patch_id, valid].to(dtype=base.dtype, device=base.device)
            output_sum[:, idx, :] += patch_x[:, patch_id, valid, :] * weight.view(1, -1, 1)
            output_weight[idx] += weight
        output = base.clone()
        covered = output_weight > 0
        output[:, covered, :] = output_sum[:, covered, :] / output_weight[covered].view(1, -1, 1)
        return output

    def forward(self, x: Tensor) -> Tensor:
        batch_size, num_nodes, _ = x.shape
        if num_nodes != self.num_nodes:
            raise ValueError(
                f"BiLevelTransformerEncoder expected num_nodes={self.num_nodes}, got {num_nodes}"
            )

        patch_index = self.cluster_index.to(device=x.device)
        patch_mask = self.cluster_mask.to(device=x.device)
        patch_weight = self.cluster_weight.to(device=x.device, dtype=x.dtype)
        patch_count, patch_width = patch_index.shape

        mask = patch_mask.unsqueeze(0).unsqueeze(-1).to(x.dtype)
        weight_mask = patch_weight.unsqueeze(0).unsqueeze(-1) * mask
        # Build a per-patch token mask of shape [patch_count, patch_width, patch_width].
        # Each patch only attends within its own valid (non-padded) members.
        attn_mask = patch_mask.unsqueeze(2) & patch_mask.unsqueeze(1)

        x_norm = self.node_norm(x)
        patch_x = x_norm[:, patch_index, :]
        patch_x = patch_x * mask
        patch_x = patch_x.reshape(batch_size * patch_count, patch_width, self.d_model)
        patch_attn_mask = attn_mask.unsqueeze(0).expand(batch_size, patch_count, patch_width, patch_width)
        patch_attn_mask = patch_attn_mask.reshape(batch_size * patch_count, patch_width, patch_width)
        #Intra_cluster happens here 

        patch_x, attn = self.node_transformer(patch_x, patch_attn_mask)
        patch_x = self.node_ffn(patch_x)
        patch_x = patch_x.reshape(batch_size, patch_count, patch_width, self.d_model)
        patch_x = patch_x * mask
        #inter_cluster attention happens here if use_patch_attn is True, otherwise we skip directly to scattering back the node features without inter-cluster communication

        if self.use_patch_attn:
            valid_counts = weight_mask.sum(dim=2).clamp(min=1e-6)
            patch_repr = (patch_x * weight_mask).sum(dim=2) / valid_counts
            patch_repr = self.patch_norm(patch_repr)
            patch_repr, _ = self.patch_transformer(patch_repr)
            patch_repr = self.patch_ffn(patch_repr)
            patch_repr = patch_repr.unsqueeze(2).expand(-1, -1, patch_width, -1)
            fused = torch.cat([patch_x, patch_repr], dim=-1)
            patch_x = F.relu(self.fuse_lin(fused)) + patch_x
            patch_x = patch_x * mask
        #cluster to ROI_level features  

        x_out = self._scatter_back(x, patch_index, patch_mask, patch_weight, patch_x)
        if self.cluster_quality_weighting:
            quality_gate = self._cluster_quality_gate_values(x, patch_index, patch_mask)
            x_out = x + quality_gate * (x_out - x)
        if self.residual_gate:
            gate = self._residual_gate_values(x, patch_index, patch_mask)
            x_out = x + gate * (x_out - x)

        mean_attn = attn.mean(dim=1).reshape(batch_size, patch_count, patch_width, patch_width)
        full_attn = torch.zeros(batch_size, num_nodes, num_nodes, device=x.device, dtype=x.dtype)
        for p in range(patch_count):
            valid = patch_mask[p]
            idx = patch_index[p, valid]
            patch_attn = mean_attn[:, p][:, valid][:, :, valid]
            full_attn[:, idx.unsqueeze(1), idx.unsqueeze(0)] = patch_attn
        self.attention_weights = full_attn
        return x_out

    def _residual_gate_values(self, x: Tensor, patch_index: Tensor, patch_mask: Tensor) -> Tensor:
        if self.gate_type in {"global", "node"}:
            return torch.sigmoid(self.gate_logit).to(dtype=x.dtype, device=x.device)

        cluster_gates = torch.sigmoid(self.gate_logit).to(dtype=x.dtype, device=x.device)
        node_gates = torch.zeros(self.num_nodes, dtype=x.dtype, device=x.device)
        for patch_id in range(patch_index.shape[0]):
            valid = patch_mask[patch_id]
            idx = patch_index[patch_id, valid]
            node_gates[idx] = cluster_gates[patch_id]
        return node_gates.view(1, self.num_nodes, 1)

    def _cluster_quality_gate_values(self, x: Tensor, patch_index: Tensor, patch_mask: Tensor) -> Tensor:
        cluster_quality = self.cluster_quality.to(dtype=x.dtype, device=x.device)
        node_quality = torch.ones(self.num_nodes, dtype=x.dtype, device=x.device)
        for patch_id in range(patch_index.shape[0]):
            valid = patch_mask[patch_id]
            idx = patch_index[patch_id, valid]
            node_quality[idx] = cluster_quality[patch_id]
        return node_quality.view(1, self.num_nodes, 1)

    def get_attention_weights(self) -> Optional[Tensor]:
        return self.attention_weights
