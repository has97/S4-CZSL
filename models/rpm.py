"""Asymmetric Relational Prompt Mixer (RPM) over the compositional co-occurrence graph."""

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RelationalPromptMixer(nn.Module):
    """Direction-specific bipartite message passing between attributes and objects.

    Uses independent parameter sets for the attribute update (A <- O) and
    object update (O <- A) directions, restricted to observed training edges.
    """

    def __init__(self, dim: int, residual_scale: float = 0.1) -> None:
        super().__init__()
        self.dim = dim
        self.residual_scale = residual_scale

        # Attribute update direction (A <- O)
        self.W_q_a = nn.Linear(dim, dim, bias=False)
        self.W_k_o = nn.Linear(dim, dim, bias=False)
        self.W_v_o = nn.Linear(dim, dim, bias=False)
        self.W_o_a = nn.Linear(dim, dim, bias=False)

        # Object update direction (O <- A)
        self.W_q_o = nn.Linear(dim, dim, bias=False)
        self.W_k_a = nn.Linear(dim, dim, bias=False)
        self.W_v_a = nn.Linear(dim, dim, bias=False)
        self.W_a_o = nn.Linear(dim, dim, bias=False)

        # Zero-init output projections for stable residual startup
        nn.init.zeros_(self.W_o_a.weight)
        nn.init.zeros_(self.W_a_o.weight)

    def forward(
        self,
        attr_emb: torch.Tensor,
        obj_emb: torch.Tensor,
        seen_adj: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        scale = math.sqrt(self.dim)

        # 1. Attributes attend to co-occurring objects (A <- O)
        q_a, k_o, v_o = self.W_q_a(attr_emb), self.W_k_o(obj_emb), self.W_v_o(obj_emb)
        scores_a = torch.matmul(q_a, k_o.transpose(-2, -1)) / scale
        scores_a = scores_a.masked_fill(seen_adj == 0, float("-inf"))
        attn_a = torch.nan_to_num(F.softmax(scores_a, dim=-1), nan=0.0)
        attr_refined = attr_emb + self.residual_scale * self.W_o_a(torch.matmul(attn_a, v_o))

        # 2. Objects attend to co-occurring attributes (O <- A)
        q_o, k_a, v_a = self.W_q_o(obj_emb), self.W_k_a(attr_emb), self.W_v_a(attr_emb)
        scores_o = torch.matmul(q_o, k_a.transpose(-2, -1)) / scale
        scores_o = scores_o.masked_fill(seen_adj.transpose(0, 1) == 0, float("-inf"))
        attn_o = torch.nan_to_num(F.softmax(scores_o, dim=-1), nan=0.0)
        obj_refined = obj_emb + self.residual_scale * self.W_a_o(torch.matmul(attn_o, v_a))

        return attr_refined, obj_refined
