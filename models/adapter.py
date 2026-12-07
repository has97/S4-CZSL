"""Lightweight bottleneck visual adapter for frozen CLIP transformer blocks."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class VisualAdapter(nn.Module):
    """Intra-layer bottleneck adapter inserted in parallel to ViT sub-layers."""

    def __init__(self, d_model: int, reduction_factor: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.down_size = d_model // reduction_factor
        self.down_proj = nn.Linear(d_model, self.down_size)
        self.up_proj = nn.Linear(self.down_size, d_model)
        self.dropout = dropout

        with torch.no_grad():
            nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
            nn.init.zeros_(self.up_proj.weight)
            nn.init.zeros_(self.down_proj.bias)
            nn.init.zeros_(self.up_proj.bias)

    def forward(self, x: torch.Tensor, add_residual: bool = False) -> torch.Tensor:
        hidden = F.relu(self.down_proj(x))
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        out = self.up_proj(hidden)
        if add_residual:
            return 0.1 * out + x
        return out
