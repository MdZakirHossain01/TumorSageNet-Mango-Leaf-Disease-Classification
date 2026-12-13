"""Training loop with validation-only model selection.

* Selection uses validation loss only; the test split is never seen here.
* Early stopping on validation loss (patience/min_delta from config).
* Best-validation weights are restored before returning.
* AMP and gradient accumulation are used only on CUDA; the effective batch
  size is logged so a memory-saving setting is never mistaken for the paper's.
"""

from __future__ import annotations

import copy
import logging
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ..config import TrainConfig
from .optimizers import build_optimizer

log = logging.getLogger(__name__)


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return torch.device(requested)


@dataclass
class EarlyStopping:
    patience: int = 10
    min_delta: float = 0.0
    best: float = math.inf
    best_epoch: int = -1
    bad_epochs: int = 0

    def step(self, value: float, epoch: int) -> bool:
        """Record a validation loss; return True when training should stop."""
        if not math.isfinite(value):
            raise FloatingPointError(f"non-finite validation loss at epoch {epoch}")
        if value < self.best - self.min_delta:
            self.best, self.best_epoch, self.bad_epochs = value, epoch, 0
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience


@dataclass
class FitResult:
    history: list[dict] = field(default_factory=list)
    best_epoch: int = -1
    best_val_loss: float = math.inf
    stopped_early: bool = False
    effective_batch_size: int = 0
    seconds: float = 0.0


def _run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, grad_accum=1,
               amp=False, max_batches=None) -> tuple[float, float]:
    train = optimizer is not None
    model.train(train)
    total_loss, correct, seen, pending = 0.0, 0, 0, 0
    if train:
        optimizer.zero_grad(set_to_none=True)
    for step, (x, y, _) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train), torch.autocast(device.type, enabled=amp):
            logits = model(x)
            loss = criterion(logits.float(), y)
        if train:
            scaler.scale(loss / grad_accum).backward()
            pending += 1
            if pending == grad_accum:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                pending = 0
        total_loss += float(loss.detach()) * len(y)
        correct += int((logits.argmax(1) == y).sum())
        seen += len(y)
    if train and pending:
        scaler.step(optimizer)  # flush a partial accumulation window
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    if seen == 0:
        raise RuntimeError("empty data loader")
    return total_loss / seen, correct / seen


def fit(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, cfg: TrainConfig,
        device: torch.device | None = None) -> FitResult:
    device = device or resolve_device(cfg.device)
    model.to(device)
    amp = bool(cfg.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    optimizer = build_optimizer(cfg.optimizer, model.parameters(), cfg.lr, cfg.weight_decay)
    criterion = nn.CrossEntropyLoss()
    stopper = EarlyStopping(cfg.patience, cfg.min_delta)
    result = FitResult(effective_batch_size=cfg.batch_size * cfg.grad_accum)
    best_state = copy.deepcopy(model.state_dict())
    start = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        for ds in (train_loader.dataset,):
            if hasattr(ds, "set_epoch"):
                ds.set_epoch(epoch)
        tr_loss, tr_acc = _run_epoch(model, train_loader, criterion, device, optimizer, scaler,
                                     cfg.grad_accum, amp, cfg.max_train_batches)
        va_loss, va_acc = _run_epoch(model, val_loader, criterion, device, amp=amp,
                                     max_batches=cfg.max_train_batches)
        row = {"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": va_loss,
               "val_acc": va_acc, "lr": optimizer.param_groups[0]["lr"],
               "seconds": round(time.perf_counter() - t0, 3)}
        result.history.append(row)
        log.info("epoch %d train_loss %.4f train_acc %.4f val_loss %.4f val_acc %.4f",
                 epoch, tr_loss, tr_acc, va_loss, va_acc)
        improved_before = stopper.best
        stop = stopper.step(va_loss, epoch)
        if stopper.best < improved_before:
            best_state = copy.deepcopy(model.state_dict())
        if stop:
            result.stopped_early = True
            break
    model.load_state_dict(best_state)
    result.best_epoch, result.best_val_loss = stopper.best_epoch, stopper.best
    result.seconds = round(time.perf_counter() - start, 2)
    return result


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device | None = None,
            amp: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (row_indices, y_true, probabilities[N, K]) in loader order."""
    device = device or next(model.parameters()).device
    model.to(device).eval()
    idx_all, y_all, p_all = [], [], []
    for x, y, idx in loader:
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            logits = model(x.to(device))
        p_all.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        y_all.append(y.numpy())
        idx_all.append(idx.numpy())
    probs = np.concatenate(p_all).astype(np.float64)
    if not np.isfinite(probs).all():
        raise FloatingPointError("non-finite probabilities")
    probs /= probs.sum(axis=1, keepdims=True)  # float32 softmax -> exact float64 simplex
    return np.concatenate(idx_all), np.concatenate(y_all), probs
