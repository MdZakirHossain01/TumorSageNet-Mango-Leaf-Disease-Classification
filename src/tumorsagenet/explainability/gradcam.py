"""Grad-CAM for the CNN models and the hybrid backbone.

* Hooks capture the target layer's activation and its gradient; nothing is
  monkey-patched, and hooks are removed after every call.
* A map with no dynamic range (all gradients zero) is returned as zeros and
  flagged ``degenerate`` instead of being stretched into noise.
* ``randomization_check`` is the model-parameter randomization test of
  Adebayo et al. (2018): if the map barely changes when the trained weights
  are replaced by random ones, the map does not explain the trained model.
* Grad-CAM is a visual aid. It is not evidence of clinical or agronomic validity.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch import nn

EPS = 1e-8


@dataclass
class CamResult:
    cams: np.ndarray  # [B, H, W] in [0, 1]
    class_idx: np.ndarray  # class explained per sample
    probs: np.ndarray  # [B, K]
    degenerate: np.ndarray  # [B] bool
    activation_shape: tuple[int, ...]


def target_layer(model: nn.Module) -> nn.Module:
    layer = getattr(model, "gradcam_target", None)
    if layer is None:
        raise ValueError(f"{type(model).__name__} has no gradcam_target; Grad-CAM not applicable")
    return layer


def grad_cam(model: nn.Module, x: torch.Tensor, class_idx: int | list[int] | None = None,
             layer: nn.Module | None = None) -> CamResult:
    layer = layer or target_layer(model)
    store: dict[str, torch.Tensor] = {}

    def fwd_hook(_m, _inp, out):
        out = out if isinstance(out, torch.Tensor) else out[0]
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = layer.register_forward_hook(fwd_hook)
    was_training = model.training
    model.eval()
    try:
        x = x.clone().requires_grad_(True)
        logits = model(x)
        probs = torch.softmax(logits.float(), 1)
        if class_idx is None:
            idx = logits.argmax(1)
        elif isinstance(class_idx, int):
            idx = torch.full((x.shape[0],), class_idx, device=logits.device, dtype=torch.long)
        else:
            idx = torch.as_tensor(class_idx, device=logits.device, dtype=torch.long)
        model.zero_grad(set_to_none=True)
        logits.gather(1, idx[:, None]).sum().backward()
    finally:
        handle.remove()
        model.train(was_training)
    act, grad = store["act"].detach().float(), store["grad"].detach().float()
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * act).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam_np = cam.cpu().numpy()
    lo = cam_np.reshape(len(cam_np), -1).min(1)
    hi = cam_np.reshape(len(cam_np), -1).max(1)
    rng = hi - lo
    degenerate = rng < EPS
    norm = np.where(degenerate[:, None, None], 0.0,
                    (cam_np - lo[:, None, None]) / np.maximum(rng, EPS)[:, None, None])
    return CamResult(norm.astype(np.float32), idx.cpu().numpy(), probs.detach().cpu().numpy(),
                     degenerate, tuple(act.shape))


def overlay(rgb_uint8: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Jet heat map over an RGB image (both resized to the image's size)."""
    h, w = rgb_uint8.shape[:2]
    heat = cv2.resize((np.clip(cam, 0, 1) * 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
    heat = cv2.cvtColor(cv2.applyColorMap(heat, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return np.clip((1 - alpha) * rgb_uint8 + alpha * heat, 0, 255).astype(np.uint8)


def randomize_weights(model: nn.Module, seed: int = 0) -> nn.Module:
    """Deep copy with every parameter re-initialised (cascading randomization, full depth)."""
    clone = copy.deepcopy(model)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in clone.parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * 0.02)
    return clone


def randomization_check(model: nn.Module, x: torch.Tensor, seed: int = 0) -> dict:
    """Spearman rank correlation between trained and randomized-model maps."""
    trained = grad_cam(model, x)
    rand_model = randomize_weights(model, seed).to(x.device)
    random = grad_cam(rand_model, x, class_idx=trained.class_idx.tolist(),
                      layer=target_layer(rand_model))
    rhos = []
    for a, b in zip(trained.cams, random.cams, strict=True):
        if a.std() < EPS or b.std() < EPS:
            rhos.append(float("nan"))
            continue
        rhos.append(float(spearmanr(a.ravel(), b.ravel()).statistic))
    finite = [r for r in rhos if np.isfinite(r)]
    return {"spearman_per_sample": rhos,
            "mean_spearman": float(np.mean(finite)) if finite else float("nan"),
            "interpretation": "High correlation (>0.5) means the map is largely independent of the "
                              "learned weights and should not be read as an explanation."}


def select_samples(pred_df, per_class: int = 1) -> list[int]:
    """Row indices: the most confident correct prediction per class plus every error (capped)."""
    prob_cols = [c for c in pred_df.columns if c.startswith("prob_")]
    conf = pred_df[prob_cols].max(axis=1)
    chosen: list[int] = []
    correct = pred_df.true_id == pred_df.pred_id
    for _, grp in pred_df[correct].assign(conf=conf).groupby("true_id"):
        chosen += grp.sort_values("conf", ascending=False).index[:per_class].tolist()
    chosen += pred_df[~correct].index[:8].tolist()
    return chosen
