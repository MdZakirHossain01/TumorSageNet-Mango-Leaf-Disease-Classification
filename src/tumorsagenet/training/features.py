"""Dense-layer embeddings (paper p12, Steps 2-3: features fed to other classifiers)."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


@torch.no_grad()
def extract_embeddings(model: nn.Module, loader: DataLoader,
                       device: torch.device | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not hasattr(model, "forward_features"):
        raise TypeError("model does not expose forward_features()")
    device = device or next(model.parameters()).device
    model.to(device).eval()
    feats, ys, idxs = [], [], []
    for x, y, idx in loader:
        feats.append(model.forward_features(x.to(device)).float().cpu().numpy())
        ys.append(y.numpy())
        idxs.append(idx.numpy())
    return np.concatenate(idxs), np.concatenate(ys), np.concatenate(feats)
