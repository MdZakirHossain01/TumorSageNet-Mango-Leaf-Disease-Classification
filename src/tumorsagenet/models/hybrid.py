"""Hybrid EfficientNet-B7 + patch merging + W-MSA + SW-MSA + spatial LSTM (p12-14, Fig. 8).

Tensor contract (defaults; D, heads and LSTM width are reproduction assumptions):

    input            [B, 3, 528, 528]
    B7 features      [B, 2560, 17, 17]   torchvision B7 at 528 px (paper says ~16x16)
    grid alignment   [B, 2560, 16, 16]   adaptive average pooling, recorded, optional
    patch merge      [B, 8, 8, D]        2x2 concat -> LayerNorm(4C) -> Linear(4C, D)
    W-MSA            [B, 8, 8, D]        four 4x4 windows, 16 tokens each
    SW-MSA           [B, 8, 8, D]        cyclic shift 2, region mask, reverse shift
    row-major tokens [B, 64, D]
    LSTM             [B, 64, H]          readout: last step (default) or mean
    logits           [B, K]

The LSTM runs over *spatial* tokens of one static image (paper p14). It does not
model disease progression over time and the code makes no such claim.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .backbones import TinySmokeBackbone, efficientnet_b7_features
from .patch_merge import PatchMerging
from .window_attention import SwinBlock

MODES = ("full", "backbone_only", "attention_no_lstm", "lstm_no_attention")


class HybridNet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        backbone: str = "efficientnet_b7",
        pretrained: bool = True,
        grid: int = 16,
        align: str = "adaptive_avg",
        embed_dim: int = 256,
        heads: int = 8,
        window: int = 4,
        shift: int = 2,
        lstm_hidden: int = 128,
        lstm_layers: int = 1,
        readout: str = "last",
        dropout: float = 0.5,
        mode: str = "full",
        use_wmsa: bool = True,
        use_swmsa: bool = True,
        trainable_backbone: bool = True,
    ) -> None:
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if align not in ("adaptive_avg", "none"):
            raise ValueError("align must be 'adaptive_avg' or 'none'")
        if readout not in ("last", "mean"):
            raise ValueError("readout must be 'last' or 'mean'")
        if grid % 2 or (grid // 2) % window:
            raise ValueError(f"grid {grid} -> {grid // 2} after merging must be divisible by window {window}")
        if backbone == "efficientnet_b7":
            self.backbone, channels = efficientnet_b7_features(pretrained)
        elif backbone == "smoke_tiny":
            self.backbone, channels = TinySmokeBackbone(32), 32
        else:
            raise ValueError(f"unknown hybrid backbone {backbone}")
        for p in self.backbone.parameters():
            p.requires_grad = trainable_backbone
        self.backbone_name, self.channels = backbone, channels
        self.grid, self.align, self.mode, self.readout = grid, align, mode, readout
        self.gradcam_target = self.backbone[-1]
        self.last_shapes: dict[str, tuple[int, ...]] = {}
        self.dropout = nn.Dropout(dropout)
        self.config: dict = {"mode": mode, "grid": grid, "align": align, "readout": readout}
        if mode == "backbone_only":
            self.head = nn.Linear(channels, num_classes)
            return
        self.merge = PatchMerging(channels, embed_dim)
        blocks: list[nn.Module] = []
        if mode in ("full", "attention_no_lstm"):
            if use_wmsa:
                blocks.append(SwinBlock(embed_dim, heads, window, shift=0, drop=0.0))
            if use_swmsa:
                blocks.append(SwinBlock(embed_dim, heads, window, shift=shift, drop=0.0))
        self.blocks = nn.ModuleList(blocks)
        if mode in ("full", "lstm_no_attention"):
            self.lstm: nn.LSTM | None = nn.LSTM(embed_dim, lstm_hidden, lstm_layers, batch_first=True)
            self.head = nn.Linear(lstm_hidden, num_classes)
        else:
            self.lstm = None
            self.head = nn.Linear(embed_dim, num_classes)
        self.config.update(embed_dim=embed_dim, heads=heads, window=window, shift=shift,
                           lstm_hidden=lstm_hidden, lstm_layers=lstm_layers,
                           use_wmsa=use_wmsa, use_swmsa=use_swmsa)

    def _record(self, name: str, t: torch.Tensor) -> None:
        self.last_shapes[name] = tuple(t.shape)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        self._record("input", x)
        f = self.backbone(x)
        self._record("backbone_features", f)
        if self.mode == "backbone_only":
            z = f.mean(dim=(2, 3))
            self._record("pooled", z)
            return z
        if f.shape[-2:] != (self.grid, self.grid):
            if self.align == "none":
                raise ValueError(f"backbone grid {tuple(f.shape[-2:])} != {self.grid} and align='none'")
            f = F.adaptive_avg_pool2d(f, self.grid)
        self._record("aligned_grid", f)
        t = self.merge(f.permute(0, 2, 3, 1))
        self._record("patch_merged", t)
        for i, blk in enumerate(self.blocks):
            t = blk(t)
            self._record(f"attention_block_{i}", t)
        b, h, w, d = t.shape
        seq = t.reshape(b, h * w, d)  # row-major spatial order
        self._record("token_sequence", seq)
        if self.lstm is None:
            z = seq.mean(dim=1)
        else:
            out, _ = self.lstm(seq)
            self._record("lstm_output", out)
            z = out[:, -1] if self.readout == "last" else out.mean(dim=1)
        self._record("readout", z)
        return z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.head(self.dropout(self.forward_features(x)))
        self._record("logits", logits)
        return logits
