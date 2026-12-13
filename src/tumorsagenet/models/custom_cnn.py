"""Proposed custom CNN (paper p12, Step 1 and p17-18 regularisation).

Paper-specified: three Conv2D layers each followed by max-pooling, a dense
feature layer, Adam, cross-entropy, batch normalisation and dropout 0.5.
Reproduction assumptions (the paper gives no widths, kernels or head size):
filters 32/64/128, 3x3 padded convolutions, ReLU, 2x2 pooling, global average
pooling, dense 256.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class CustomCNN(nn.Module):
    def __init__(
        self,
        num_classes: int,
        in_channels: int = 3,
        widths: Sequence[int] = (32, 64, 128),
        kernel_size: int = 3,
        dense: int = 256,
        dropout: float = 0.5,
        pooling: str = "gap",
        input_size: int = 224,
        batch_norm: bool = True,
    ) -> None:
        super().__init__()
        if len(widths) != 3:
            raise ValueError("the paper specifies exactly three convolutional stages")
        layers: list[nn.Module] = []
        c_in = in_channels
        for w in widths:
            layers.append(nn.Conv2d(c_in, w, kernel_size, padding=kernel_size // 2, bias=not batch_norm))
            if batch_norm:
                layers.append(nn.BatchNorm2d(w))
            layers.append(nn.ReLU(inplace=False))
            layers.append(nn.MaxPool2d(2))
            c_in = w
        self.features = nn.Sequential(*layers)
        # Grad-CAM target: activation of the last convolution, before pooling.
        self.gradcam_target = self.features[-2]
        if pooling == "gap":
            self.pool: nn.Module = nn.AdaptiveAvgPool2d(1)
            flat = widths[-1]
        elif pooling == "flatten":
            self.pool = nn.Identity()
            side = input_size // 8
            flat = widths[-1] * side * side
        else:
            raise ValueError("pooling must be 'gap' or 'flatten'")
        self.embedding = nn.Sequential(nn.Flatten(), nn.Linear(flat, dense), nn.ReLU(inplace=False))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(dense, num_classes)
        self.embedding_dim = dense

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.embedding(self.pool(self.features(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.dropout(self.forward_features(x)))
