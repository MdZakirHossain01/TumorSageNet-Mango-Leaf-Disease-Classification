"""Result figures. Every function takes artifacts written by a run (or the
published reference JSON) and stamps the provenance status on the figure."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..evaluation.calibration import reliability_table
from .style import PALETTE, apply_style, save, stamp


def training_curves(history: pd.DataFrame, out_dir, stem: str, status: str, title: str) -> list[Path]:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, metric in zip(axes, ("loss", "acc"), strict=True):
        ax.plot(history.epoch, history[f"train_{metric}"], marker="o", ms=2.5, label="train")
        ax.plot(history.epoch, history[f"val_{metric}"], marker="s", ms=2.5, label="validation")
        ax.set_xlabel("epoch")
        ax.set_ylabel("cross-entropy" if metric == "loss" else "accuracy")
    best = int(history.val_loss.idxmin())
    axes[0].axvline(history.epoch[best], color="#777777", ls=":", lw=0.8)
    axes[0].annotate("best val loss", (history.epoch[best], history.val_loss[best]), fontsize=7,
                     xytext=(4, 8), textcoords="offset points")
    axes[1].legend()
    fig.suptitle(title, fontsize=9)
    stamp(fig, status)
    return save(fig, out_dir, stem)


def confusion_figure(cm: np.ndarray, class_names: Sequence[str], out_dir, stem: str, status: str,
                     title: str) -> list[Path]:
    apply_style()
    cm = np.asarray(cm)
    row = cm.sum(1, keepdims=True)
    norm = np.divide(cm, row, out=np.zeros_like(cm, dtype=float), where=row > 0)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for ax, data, fmt, ttl in ((axes[0], cm, "d", "counts"), (axes[1], norm, ".2f", "row-normalised")):
        im = ax.imshow(data, cmap="Blues", vmin=0)
        for i in range(len(cm)):
            for j in range(len(cm)):
                v = data[i, j]
                ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=6.5,
                        color="white" if v > data.max() * 0.6 else "black")
        ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(class_names)), class_names, fontsize=7)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(ttl)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"{title}  (n = {int(cm.sum())})", fontsize=9)
    stamp(fig, status)
    return save(fig, out_dir, stem)


def roc_figure(roc_points: pd.DataFrame, out_dir, stem: str, status: str, title: str,
               aucs: dict | None = None) -> list[Path]:
    apply_style()
    aucs = aucs or {}
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    for i, (cls, grp) in enumerate(roc_points.groupby("class", sort=False)):
        summary = cls in ("micro", "macro_interp")
        style = {"lw": 1.6, "color": "black"} if summary else {"lw": 1.0, "color": PALETTE[i % len(PALETTE)]}
        auc = aucs.get(cls)
        lbl = f"{cls} (AUC {auc:.3f})" if auc is not None else str(cls)
        ax.plot(grp.x, grp.y, label=lbl, ls="--" if cls == "macro_interp" else "-", **style)
    ax.plot([0, 1], [0, 1], color="#AAAAAA", lw=0.6, ls=":")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.legend(fontsize=6.3, loc="lower right")
    ax.set_title(title)
    stamp(fig, status)
    return save(fig, out_dir, stem)


def reliability_figure(y: np.ndarray, probs: np.ndarray, out_dir, stem: str, status: str,
                       title: str, n_bins: int = 15) -> list[Path]:
    apply_style()
    t = reliability_table(y, probs, n_bins)
    t = t[t["count"] > 0]
    fig, ax = plt.subplots(figsize=(4.0, 3.8))
    ax.plot([0, 1], [0, 1], color="#AAAAAA", lw=0.6, ls=":")
    ax.bar(t.confidence, t.accuracy, width=1.0 / n_bins, alpha=0.6, edgecolor="#333333",
           label="accuracy per confidence bin")
    ax.set_xlabel("top-label confidence")
    ax.set_ylabel("accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title(title)
    ax.legend(fontsize=7)
    stamp(fig, status)
    return save(fig, out_dir, stem)


def model_comparison(summary: pd.DataFrame, out_dir, stem: str, status: str, title: str) -> list[Path]:
    """Accuracy with bootstrap interval per model (one status per figure)."""
    apply_style()
    s = summary.sort_values("accuracy")
    fig, ax = plt.subplots(figsize=(5.5, 0.38 * len(s) + 1.2))
    y = np.arange(len(s))
    lo = (s.accuracy - s.acc_ci_low.astype(float)).clip(lower=0)
    hi = (s.acc_ci_high.astype(float) - s.accuracy).clip(lower=0)
    ax.errorbar(s.accuracy, y, xerr=[lo, hi], fmt="o", color=PALETTE[0], capsize=3)
    ax.set_yticks(y, [f"{m} (seed {sd})" for m, sd in zip(s.model, s.seed, strict=True)], fontsize=7)
    ax.set_xlabel("test accuracy (95% bootstrap interval)")
    ax.set_title(title)
    stamp(fig, status)
    return save(fig, out_dir, stem)


def published_figure(published: dict, out_dir, stem: str = "published_reference_accuracy") -> list[Path]:
    """Narrative vs Table 5 vs figure-derived accuracy, as printed in the article."""
    apply_style()
    t5 = published["table5_summary"]["rows"]
    narrative = {"custom_cnn": 100.0, "hybrid": 99.87, "alexnet": 92.0, "efficientnet_b7": 94.7,
                 "vgg19": 93.5, "vgg16": 93.0}
    f12 = published["fig12_multiclass_confusion"]
    from_fig = {}
    for panel, model in (("custom_cnn_w", "custom_cnn"), ("vgg19_u", "vgg19"), ("vgg16_v", "vgg16")):
        m = np.asarray(f12[panel]["matrix"])
        from_fig[model] = 100 * np.trace(m) / m.sum()
    models = list(narrative)
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    ax.bar(x - 0.27, [narrative[m] for m in models], 0.27, label="narrative text")
    ax.bar(x, [100 * t5[m][5] for m in models], 0.27, label="Table 5 test accuracy")
    ax.bar(x + 0.27, [from_fig.get(m, np.nan) for m in models], 0.27,
           label="trace of Fig. 12 matrix (transcribed)")
    ax.set_xticks(x, models, fontsize=7.5)
    ax.set_ylim(70, 101)
    ax.set_ylabel("accuracy (%)")
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title("Three sources inside the article report different accuracies for the same model")
    stamp(fig, "PUBLISHED_REFERENCE")
    return save(fig, out_dir, stem)


def color_space_panel(rgb: np.ndarray, out_dir, stem: str, status: str,
                      spaces: Sequence[str] = ("rgb", "hsl", "lab", "xyz", "ycbcr")) -> list[Path]:
    from ..data.transforms import CHANNEL_NAMES, CHANNEL_SCALE, to_color_space

    apply_style()
    fig, axes = plt.subplots(len(spaces), 4, figsize=(7.0, 1.6 * len(spaces)))
    for r, space in enumerate(spaces):
        conv = to_color_space(rgb, space).astype(float) / np.array(CHANNEL_SCALE[space])
        axes[r, 0].imshow(rgb)
        axes[r, 0].set_ylabel(space.upper(), fontsize=8)
        for c in range(3):
            axes[r, c + 1].imshow(conv[..., c], cmap="gray", vmin=0, vmax=1)
            axes[r, c + 1].set_title(CHANNEL_NAMES[space][c], fontsize=7)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Colour-space channels used by the preprocessing pipeline", fontsize=9)
    stamp(fig, status)
    return save(fig, out_dir, stem)


def augmentation_panel(rgb: np.ndarray, pipeline, out_dir, stem: str, status: str, n: int = 6,
                       seed: int = 0) -> list[Path]:
    apply_style()
    fig, axes = plt.subplots(1, n + 1, figsize=(1.35 * (n + 1), 1.6))
    axes[0].imshow(pipeline.to_unit(rgb, None))
    axes[0].set_title("resized", fontsize=7)
    for i in range(n):
        axes[i + 1].imshow(pipeline.to_unit(rgb, np.random.default_rng([seed, i])))
        axes[i + 1].set_title(f"aug {i + 1}", fontsize=7)
    for ax in axes:
        ax.axis("off")
    stamp(fig, status)
    return save(fig, out_dir, stem)


def gradcam_grid(images: list[np.ndarray], overlays: list[np.ndarray], captions: list[str], out_dir,
                 stem: str, status: str, title: str) -> list[Path]:
    apply_style()
    n = len(images)
    fig, axes = plt.subplots(2, n, figsize=(1.5 * n + 0.4, 3.4), squeeze=False)
    for i in range(n):
        axes[0, i].imshow(images[i])
        axes[1, i].imshow(overlays[i])
        axes[0, i].set_title(captions[i], fontsize=6)
        for r in range(2):
            axes[r, i].axis("off")
    fig.suptitle(title, fontsize=9)
    stamp(fig, status)
    return save(fig, out_dir, stem)
