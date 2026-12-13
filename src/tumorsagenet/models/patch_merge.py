"""2x2 patch merging (paper p13): concatenate four neighbours, project to D."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class PatchMerging(nn.Module):
    """[B, H, W, C] -> [B, ceil(H/2), ceil(W/2), D]."""

    def __init__(self, in_channels: int, out_dim: int, norm: bool = True) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(4 * in_channels) if norm else nn.Identity()
        self.reduction = nn.Linear(4 * in_channels, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError("PatchMerging expects [B, H, W, C]")
        _, h, w, _ = x.shape
        if h % 2 or w % 2:  # pad bottom/right with zeros to an even grid
            x = F.pad(x, (0, 0, 0, w % 2, 0, h % 2))
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        return self.reduction(self.norm(torch.cat([x0, x1, x2, x3], dim=-1)))
