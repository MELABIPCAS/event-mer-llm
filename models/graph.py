

import torch
import torch.nn as nn
import torch.nn.functional as F


def deterministic_grid_pool2d(features: torch.Tensor, grid_size: int) -> torch.Tensor:
    if features.dim() != 4:
        raise ValueError(f"expected [B,C,H,W], got {tuple(features.shape)}")
    grid_size = int(grid_size)
    _, _, height, width = features.shape
    if height == grid_size and width == grid_size:
        return features
    if height == 14 and width == 14 and grid_size == 4:
        return F.avg_pool2d(features, 4, 4, 1, count_include_pad=False)
    if height % grid_size == 0 and width % grid_size == 0:
        kernel = (height // grid_size, width // grid_size)
        return F.avg_pool2d(features, kernel_size=kernel, stride=kernel)
    raise ValueError(f"grid_size={grid_size} unsupported for {(height, width)}")


class SpatialTokenGraphLayer(nn.Module):

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.scale = float(d_model) ** -0.5
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.out = nn.Linear(d_model, d_model)
        self.edge_bias = nn.Parameter(torch.zeros(5, 5))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model * 2, d_model),
        )
        self.register_buffer(
            "edge_template",
            torch.tensor([
                [1, 1, 1, 1, 1], [1, 1, 1, 1, 0],
                [1, 1, 1, 0, 1], [1, 1, 0, 1, 0],
                [1, 0, 1, 0, 1],
            ], dtype=torch.bool), persistent=False,
        )

    def forward(self, nodes, node_mask, node_types):
        valid = node_mask.bool()
        q, k = self.q(nodes), self.k(nodes)
        scores = torch.matmul(q, k.transpose(1, 2)) * self.scale
        type_bias = self.edge_bias[node_types.unsqueeze(2), node_types.unsqueeze(1)]
        allowed = self.edge_template[node_types.unsqueeze(2), node_types.unsqueeze(1)]
        valid_edges = allowed & valid.unsqueeze(1) & valid.unsqueeze(2)
        scores = (scores + type_bias).masked_fill(
            ~valid_edges, torch.finfo(scores.dtype).min
        )
        adjacency = torch.softmax(scores, dim=-1)
        adjacency = adjacency * valid_edges.to(adjacency.dtype)
        adjacency = adjacency / adjacency.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        propagated = torch.bmm(adjacency, self.v(nodes))
        hidden = self.norm1(nodes + self.drop(self.out(propagated)))
        hidden = self.norm2(hidden + self.drop(self.ffn(hidden)))
        return hidden * valid.unsqueeze(-1).to(hidden.dtype)
