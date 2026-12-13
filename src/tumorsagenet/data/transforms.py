"""Preprocessing: resizing, train-only augmentation and colour-space conversion.

Paper pages 6-10 specify resizing, random horizontal/vertical flips, rotation in
[-25, +25] degrees, zoom up to 20 %, contrast variation and RGB -> HSL / LAB /
XYZ / YCbCr conversion with OpenCV. Two OpenCV traps are handled explicitly:

* ``COLOR_RGB2HLS`` returns channels in H, L, S order; HSL needs H, S, L.
* ``COLOR_RGB2YCrCb`` returns Y, Cr, Cb; YCbCr needs Y, Cb, Cr.

All conversions operate on 8-bit images, so OpenCV's 8-bit encodings apply:
H in [0, 180), L* scaled to [0, 255], a*/b* offset by 128, XYZ scaled to [0, 255].
The paper does not say how a converted image is fed to a network or whether
spaces are fused; this pipeline feeds one three-channel space at a time and
standardises it with statistics fitted on the training split only.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from ..config import AugmentConfig

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_INTERP = {"area": cv2.INTER_AREA, "linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC}
_BORDER = {"constant": cv2.BORDER_CONSTANT, "reflect": cv2.BORDER_REFLECT_101}
# divisor that maps each 8-bit OpenCV channel to [0, 1]
CHANNEL_SCALE = {
    "rgb": (255.0, 255.0, 255.0),
    "hsl": (180.0, 255.0, 255.0),
    "lab": (255.0, 255.0, 255.0),
    "xyz": (255.0, 255.0, 255.0),
    "ycbcr": (255.0, 255.0, 255.0),
}
CHANNEL_NAMES = {
    "rgb": ("R", "G", "B"),
    "hsl": ("H", "S", "L"),
    "lab": ("L*", "a*", "b*"),
    "xyz": ("X", "Y", "Z"),
    "ycbcr": ("Y", "Cb", "Cr"),
}


def to_color_space(rgb: np.ndarray, space: str) -> np.ndarray:
    """Convert an HxWx3 uint8 RGB image to ``space`` (uint8, channel order as named)."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("expected HxWx3 uint8 RGB array")
    if space == "rgb":
        return rgb
    if space == "hsl":
        return np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2HLS)[..., [0, 2, 1]])
    if space == "lab":
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    if space == "xyz":
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2XYZ)
    if space == "ycbcr":
        return np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)[..., [0, 2, 1]])
    raise ValueError(f"unknown colour space: {space}")


def resize(img: np.ndarray, size: int, interpolation: str = "area") -> np.ndarray:
    if img.shape[0] == size and img.shape[1] == size:
        return img
    interp = _INTERP[interpolation]
    if interpolation == "area" and (img.shape[0] < size or img.shape[1] < size):
        interp = cv2.INTER_LINEAR  # INTER_AREA is meant for shrinking
    return cv2.resize(img, (size, size), interpolation=interp)


def augment_rgb(img: np.ndarray, cfg: AugmentConfig, rng: np.random.Generator) -> np.ndarray:
    """Random flips, rotation, zoom and contrast on an RGB uint8 image."""
    out = img
    if rng.random() < cfg.hflip_p:
        out = out[:, ::-1]
    if rng.random() < cfg.vflip_p:
        out = out[::-1, :]
    angle = float(rng.uniform(-cfg.rotation_deg, cfg.rotation_deg))
    scale = float(rng.uniform(1.0 - cfg.zoom, 1.0 + cfg.zoom))
    if angle != 0.0 or scale != 1.0:
        h, w = out.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        out = cv2.warpAffine(
            np.ascontiguousarray(out), m, (w, h), flags=cv2.INTER_LINEAR,
            borderMode=_BORDER[cfg.border_mode], borderValue=(0, 0, 0),
        )
    if cfg.contrast > 0:
        factor = float(rng.uniform(1.0 - cfg.contrast, 1.0 + cfg.contrast))
        mean = out.reshape(-1, 3).mean(axis=0)
        out = np.clip((out.astype(np.float32) - mean) * factor + mean, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(out)


@dataclass
class ImagePipeline:
    """RGB uint8 image -> normalised float tensor [3, S, S]."""

    image_size: int = 224
    color_space: str = "rgb"
    normalization: str = "imagenet"  # imagenet | channel_stats | unit
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD
    augment: AugmentConfig | None = None
    interpolation: str = "area"

    def __post_init__(self) -> None:
        if self.normalization == "imagenet" and self.color_space != "rgb":
            raise ValueError(
                "ImageNet statistics only describe RGB; use channel_stats for "
                f"{self.color_space}"
            )

    def to_unit(self, rgb: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        img = resize(rgb, self.image_size, self.interpolation)
        if self.augment is not None and self.augment.enabled and rng is not None:
            img = augment_rgb(img, self.augment, rng)
        img = to_color_space(img, self.color_space)
        return img.astype(np.float32) / np.array(CHANNEL_SCALE[self.color_space], dtype=np.float32)

    def __call__(self, rgb: np.ndarray, rng: np.random.Generator | None = None) -> torch.Tensor:
        x = self.to_unit(rgb, rng)
        if self.normalization in ("imagenet", "channel_stats"):
            x = (x - np.array(self.mean, np.float32)) / np.array(self.std, np.float32)
        elif self.normalization != "unit":
            raise ValueError(f"unknown normalization {self.normalization}")
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def fit_channel_stats(
    images: Iterable[np.ndarray], pipeline: ImagePipeline
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Per-channel mean/std of the unit-scaled training images (no augmentation)."""
    total = np.zeros(3)
    total_sq = np.zeros(3)
    count = 0
    for rgb in images:
        x = pipeline.to_unit(rgb, rng=None).reshape(-1, 3).astype(np.float64)
        total += x.sum(axis=0)
        total_sq += (x**2).sum(axis=0)
        count += x.shape[0]
    if count == 0:
        raise ValueError("no images supplied for channel statistics")
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean**2, 1e-12))
    return tuple(float(v) for v in mean), tuple(float(max(v, 1e-6)) for v in std)


def resolve_normalization(requested: str, color_space: str, pretrained: bool) -> str:
    if requested != "auto":
        return requested
    return "imagenet" if (color_space == "rgb" and pretrained) else "channel_stats"
