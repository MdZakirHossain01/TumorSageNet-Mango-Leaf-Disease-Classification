"""Optimizers compared on p14 (SGD, RMSprop, Adam, Nadam), all at lr = 0.001."""

from __future__ import annotations

from collections.abc import Iterable

import torch

OPTIMIZERS = ("sgd", "rmsprop", "adam", "nadam")


def build_optimizer(name: str, params: Iterable[torch.nn.Parameter], lr: float = 1e-3,
                    weight_decay: float = 0.0) -> torch.optim.Optimizer:
    params = [p for p in params if p.requires_grad]
    if not params:
        raise ValueError("no trainable parameters")
    name = name.lower()
    if name == "sgd":  # momentum 0.9 is a reproduction assumption
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "nadam":
        return torch.optim.NAdam(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"optimizer must be one of {OPTIMIZERS}")
