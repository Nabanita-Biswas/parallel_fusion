import torch
import torch.nn as nn
from torch.nn import TransformerEncoderLayer
from .ptdec import DEC
from typing import List
from .components import InterpretableTransformerEncoder, BiLevelTransformerEncoder
from omegaconf import DictConfig
from ..base import BaseModel
import torch.nn.functional as F
import numpy as np

def add_full_rrwp(data, walk_length):
    pes = []
    for ids in range(data.shape[0]):
        dt = data[ids].squeeze()
        pe = add_every_rrwp(dt, walk_length)
        pes.append(pe)
    return torch.stack(pes)

def add_every_rrwp(data,

                  walk_length=8,
                  add_identity=True,
                  spd=False,
                  **kwargs
                  ):
    edge_index = torch.column_stack(torch.where(data > 0.0)).T.contiguous()

    device = data.device
    dtype = data.dtype
    num_nodes = data.shape[0]
    edge_weight = data[edge_index[0], edge_index[1]]
    adj = torch.sparse_coo_tensor(
        edge_index,
        edge_weight,
        (num_nodes, num_nodes),
        device=device,
        dtype=dtype,
    )
    adj = adj.to_dense()
    # Compute D^{-1} A:
    deg = adj.sum(dim=1)
    deg_inv = 1.0 / adj.sum(dim=1)
    deg_inv[deg_inv == float('inf')] = 0
    adj = adj * deg_inv.view(-1, 1)
    adj = adj.to_dense()

    pe_list = []
    i = 0
    if add_identity:
        pe_list.append(torch.eye(num_nodes, dtype=dtype, device=device))
        i = i + 1

    out = adj
    pe_list.append(adj)

    if walk_length > 2:
        for j in range(i + 1, walk_length):
            out = out @ adj
            pe_list.append(out)

    pe = torch.stack(pe_list, dim=-1)  # n x n x k

    abs_pe = pe.diagonal().transpose(0, 1)  # n x k


    return abs_pe

class TransPoolingEncoder(nn.Module):
    """
    Transformer encoder with Pooling mechanism.
    Input size: (batch_size, input_node_num, input_feature_size)
    Output size: (batch_size, output_node_num, input_feature_size)
    """

    def __init__(
        self,
        input_feature_size,
        input_node_num,
        hidden_size,
        output_node_num,
        pooling=True,
        orthogonal=True,
        freeze_center=False,
        project_assignment=True,
        use_bga=False,
        bga_patch_size=16,
        bga_use_patch_attn=True,
        bga_dropout=0.1,
        bga_cluster_file=None,
        bga_residual_gate=False,
        bga_gate_init=0.25,
        bga_gate_type="global",
        bga_cluster_quality_weighting=False,
        bga_cluster_quality_alpha=1.0,
        bga_cluster_quality_min=0.25,
        bga_parallel_fusion=False,
        bga_parallel_dropout=0.1,
    ):
        super().__init__()
        self.use_bga = use_bga
        self.bga_parallel_fusion = use_bga and bga_parallel_fusion
        if self.bga_parallel_fusion:
            self.alter_transformer = InterpretableTransformerEncoder(
                d_model=input_feature_size,
                nhead=4,
                dim_feedforward=hidden_size,
                batch_first=True,
            )
            self.bga_transformer = BiLevelTransformerEncoder(
                d_model=input_feature_size,
                nhead=4,
                num_nodes=input_node_num,
                dim_feedforward=hidden_size,
                dropout=bga_dropout,
                patch_size=bga_patch_size,
                use_patch_attn=bga_use_patch_attn,
                cluster_file=bga_cluster_file,
                residual_gate=bga_residual_gate,
                gate_init=bga_gate_init,
                gate_type=bga_gate_type,
                cluster_quality_weighting=bga_cluster_quality_weighting,
                cluster_quality_alpha=bga_cluster_quality_alpha,
                cluster_quality_min=bga_cluster_quality_min,
            )
            self.parallel_fuse = nn.Sequential(
                nn.Linear(input_feature_size * 2, input_feature_size),
                nn.LeakyReLU(),
                nn.Dropout(bga_parallel_dropout),
            )
        elif use_bga:
            self.transformer = BiLevelTransformerEncoder(
                d_model=input_feature_size,
                nhead=4,
                num_nodes=input_node_num,
                dim_feedforward=hidden_size,
                dropout=bga_dropout,
                patch_size=bga_patch_size,
                use_patch_attn=bga_use_patch_attn,
                cluster_file=bga_cluster_file,
                residual_gate=bga_residual_gate,
                gate_init=bga_gate_init,
                gate_type=bga_gate_type,
                cluster_quality_weighting=bga_cluster_quality_weighting,
                cluster_quality_alpha=bga_cluster_quality_alpha,
                cluster_quality_min=bga_cluster_quality_min,
            )
        else:
            self.transformer = InterpretableTransformerEncoder(
                d_model=input_feature_size,
                nhead=4,
                dim_feedforward=hidden_size,
                batch_first=True,
            )

        self.pooling = pooling
        if pooling:
            encoder_hidden_size = 32
            self.encoder = nn.Sequential(
                nn.Linear(input_feature_size *
                          input_node_num, encoder_hidden_size),
                nn.LeakyReLU(),
                nn.Linear(encoder_hidden_size, encoder_hidden_size),
                nn.LeakyReLU(),
                nn.Linear(encoder_hidden_size,
                          input_feature_size * input_node_num),
            )
            self.dec = DEC(cluster_number=output_node_num, hidden_dimension=input_feature_size, encoder=self.encoder,
                           orthogonal=orthogonal, freeze_center=freeze_center, project_assignment=project_assignment)

    def is_pooling_enabled(self):
        return self.pooling

    def forward(self, x):
        if self.bga_parallel_fusion:
            alter_x = self.alter_transformer(x)
            bga_x = self.bga_transformer(x)
            fused_x = self.parallel_fuse(torch.cat([alter_x, bga_x], dim=-1))
            x = alter_x + fused_x
        else:
            x = self.transformer(x)
        if self.pooling:
            x, assignment = self.dec(x)
            return x, assignment
        return x, None

    def get_attention_weights(self):
        if self.bga_parallel_fusion:
            return self.bga_transformer.get_attention_weights()
        return self.transformer.get_attention_weights()

    def loss(self, assignment):
        return self.dec.loss(assignment)


class BrainNetworkTransformer(BaseModel):

    def __init__(self, config: DictConfig):

        super().__init__()

        self.attention_list = nn.ModuleList()
        forward_dim = config.dataset.node_sz
        base_node_dim = config.dataset.node_sz

        self.text_embedding_fusion = getattr(config.model, "text_embedding_fusion", "none")
        self.use_text_embedding = self.text_embedding_fusion in {"concat", "gated"}
        if self.use_text_embedding:
            text_embedding_file = getattr(config.model, "text_embedding_file", None)
            if not text_embedding_file:
                raise ValueError("model.text_embedding_file is required when text_embedding_fusion is enabled")
            text_embedding = np.load(text_embedding_file).astype(np.float32)
            if text_embedding.shape[0] != config.dataset.node_sz:
                raise ValueError(
                    f"Text embedding rows ({text_embedding.shape[0]}) must match node count ({config.dataset.node_sz})"
                )
            self.register_buffer("text_embedding", torch.from_numpy(text_embedding), persistent=False)
            text_dim = int(text_embedding.shape[1])
            self.text_dropout = nn.Dropout(getattr(config.model, "text_embedding_dropout", 0.0))
            self.text_proj = nn.Linear(text_dim, base_node_dim)
            if self.text_embedding_fusion == "concat":
                self.text_concat = nn.Sequential(
                    nn.Linear(base_node_dim * 2, base_node_dim),
                    nn.LeakyReLU(),
                    nn.Dropout(getattr(config.model, "text_embedding_dropout", 0.0)),
                )
            if self.text_embedding_fusion == "gated":
                self.text_gate = nn.Linear(base_node_dim * 2, base_node_dim)

        self.pos_encoding = config.model.pos_encoding
        self.pos_embed_dim = config.model.pos_embed_dim
        if self.pos_encoding == 'identity':
            self.node_identity = nn.Parameter(torch.zeros(
                config.dataset.node_sz, config.model.pos_embed_dim), requires_grad=True)
            forward_dim = config.dataset.node_sz + config.model.pos_embed_dim
            nn.init.kaiming_normal_(self.node_identity)
        if self.pos_encoding == 'rrwp':
            forward_dim = config.dataset.node_sz + config.model.pos_embed_dim



        sizes = config.model.sizes
        sizes[0] = config.dataset.node_sz
        in_sizes = [config.dataset.node_sz] + sizes[:-1]
        do_pooling = config.model.pooling
        self.do_pooling = do_pooling
        for index, size in enumerate(sizes):
            self.attention_list.append(
                TransPoolingEncoder(input_feature_size=forward_dim,
                                    input_node_num=in_sizes[index],
                                    hidden_size=1024,
                                    output_node_num=size,
                                    pooling=do_pooling[index],
                                    orthogonal=config.model.orthogonal,
                                    freeze_center=config.model.freeze_center,
                                    project_assignment=config.model.project_assignment,
                                    use_bga=getattr(config.model, "use_bga", False),
                                    bga_patch_size=getattr(config.model, "bga_patch_size", 16),
                                    bga_use_patch_attn=getattr(config.model, "bga_use_patch_attn", True),
                                    bga_dropout=getattr(config.model, "bga_dropout", 0.1),
                                    bga_cluster_file=getattr(config.model, "bga_cluster_file", None),
                                    bga_residual_gate=getattr(config.model, "bga_residual_gate", False),
                                    bga_gate_init=getattr(config.model, "bga_gate_init", 0.25),
                                    bga_gate_type=getattr(config.model, "bga_gate_type", "global"),
                                    bga_cluster_quality_weighting=getattr(config.model, "bga_cluster_quality_weighting", False),
                                    bga_cluster_quality_alpha=getattr(config.model, "bga_cluster_quality_alpha", 1.0),
                                    bga_cluster_quality_min=getattr(config.model, "bga_cluster_quality_min", 0.25),
                                    bga_parallel_fusion=getattr(config.model, "bga_parallel_fusion", False),
                                    bga_parallel_dropout=getattr(config.model, "bga_parallel_dropout", 0.1)))

        self.dim_reduction = nn.Sequential(
            nn.Linear(forward_dim, 8),
            nn.LeakyReLU()
        )

        self.fc = nn.Sequential(
            nn.Linear(8 * sizes[-1], 256),
            nn.LeakyReLU(),
            nn.Linear(256, 32),
            nn.LeakyReLU(),
            nn.Linear(32, 2)
        )

    def forward(self,
                time_seires: torch.tensor,
                node_feature: torch.tensor):

        bz, _, _, = node_feature.shape

        if self.use_text_embedding:
            text_embedding = self.text_embedding.to(device=node_feature.device, dtype=node_feature.dtype)
            text_embedding = text_embedding.unsqueeze(0).expand(bz, -1, -1)
            text_embedding = self.text_dropout(self.text_proj(text_embedding))
            if self.text_embedding_fusion == "concat":
                node_feature = self.text_concat(torch.cat([node_feature, text_embedding], dim=-1))
            elif self.text_embedding_fusion == "gated":
                gate = torch.sigmoid(self.text_gate(torch.cat([node_feature, text_embedding], dim=-1)))
                node_feature = gate * node_feature + (1.0 - gate) * text_embedding

        if self.pos_encoding == 'identity':
            pos_emb = self.node_identity.expand(bz, *self.node_identity.shape)
            node_feature = torch.cat([node_feature, pos_emb], dim=-1)

        if self.pos_encoding == 'rrwp':
            pos_emb = add_full_rrwp(node_feature, self.pos_embed_dim)
            node_feature = torch.cat([node_feature, pos_emb], dim=-1)

        assignments = []

        for atten in self.attention_list:
            node_feature, assignment = atten(node_feature)
            assignments.append(assignment)

        node_feature = self.dim_reduction(node_feature)
        graph_feature = node_feature.reshape((bz, -1))
        return self.fc(graph_feature)

    def get_attention_weights(self):
        return [atten.get_attention_weights() for atten in self.attention_list]

    def get_cluster_centers(self) -> torch.Tensor:
        """
        Get the cluster centers, as computed by the encoder.

        :return: [number of clusters, hidden dimension] Tensor of dtype float
        """
        return self.dec.get_cluster_centers()

    def loss(self, assignments):
        """
        Compute KL loss for the given assignments. Note that not all encoders contain a pooling layer.
        Inputs: assignments: [batch size, number of clusters]
        Output: KL loss
        """
        decs = list(
            filter(lambda x: x.is_pooling_enabled(), self.attention_list))
        assignments = list(filter(lambda x: x is not None, assignments))
        loss_all = None

        for index, assignment in enumerate(assignments):
            if loss_all is None:
                loss_all = decs[index].loss(assignment)
            else:
                loss_all += decs[index].loss(assignment)
        return loss_all
