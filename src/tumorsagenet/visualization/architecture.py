"""Architecture diagrams drawn from shapes recorded during a real forward pass.

Nothing in these figures is typed in by hand: every tensor shape comes from
``HybridNet.last_shapes`` or from forward hooks on the custom CNN, so a figure
cannot drift away from the code it describes.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from torch import nn

from .style import PALETTE, apply_style, save

_HYBRID_LABELS = {
    "input": "Input\nimage",
    "backbone_features": "EfficientNet\n-B7\nfeatures",
    "aligned_grid": "Grid\nalignment\n(avg pool)",
    "patch_merged": "Patch\nmerging 2x2\n+ LN + Linear",
    "attention_block_0": "W-MSA\n(4x4\nwindows)",
    "attention_block_1": "SW-MSA\n(shift 2,\nmasked)",
    "token_sequence": "Row-major\ntoken\nsequence",
    "lstm_output": "Spatial\nLSTM",
    "readout": "Sequence\nreadout",
    "pooled": "Global\naverage\npool",
    "logits": "Linear\nclassifier",
}
_COLORS = {"input": "#DDDDDD", "backbone_features": PALETTE[0], "aligned_grid": PALETTE[5],
           "patch_merged": PALETTE[2], "attention_block_0": PALETTE[1], "attention_block_1": PALETTE[1],
           "token_sequence": PALETTE[4], "lstm_output": PALETTE[3], "readout": PALETTE[4],
           "pooled": PALETTE[5], "logits": "#444444"}


@torch.no_grad()
def trace_hybrid(model: nn.Module, input_size: int, device: str = "cpu") -> dict[str, tuple]:
    model.eval().to(device)
    model(torch.zeros(1, 3, input_size, input_size, device=device))
    return dict(model.last_shapes)


@torch.no_grad()
def trace_sequential(model: nn.Module, input_size: int) -> list[tuple[str, tuple]]:
    """Shapes after each top-level child of ``model.features`` plus the head (custom CNN)."""
    shapes: list[tuple[str, tuple]] = [("input", (1, 3, input_size, input_size))]
    hooks = []
    for i, layer in enumerate(model.features):
        name = f"{i}:{type(layer).__name__}"
        hooks.append(layer.register_forward_hook(
            lambda _m, _i, out, n=name: shapes.append((n, tuple(out.shape)))))
    model.eval()
    try:
        logits = model(torch.zeros(1, 3, input_size, input_size))
    finally:
        for h in hooks:
            h.remove()
    shapes.append(("logits", tuple(logits.shape)))
    return shapes


def _box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                                linewidth=0.8, edgecolor="#333333", facecolor=color, alpha=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.6, linespacing=1.15,
            color="white" if color not in ("#DDDDDD", PALETTE[5], PALETTE[6]) else "black")


def _arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8,
                                 linewidth=0.8, color="#333333"))


def _fmt_shape(shape: tuple) -> str:
    return "x".join(str(s) for s in shape[1:])


def hybrid_diagram(shapes: dict[str, tuple], out_dir: str | Path, stem: str = "hybrid_architecture",
                   title: str | None = None) -> list[Path]:
    apply_style()
    keys = [k for k in _HYBRID_LABELS if k in shapes]
    n = len(keys)
    fig, ax = plt.subplots(figsize=(max(7.5, 1.05 * n), 2.4))
    w, h, gap = 1.0, 0.9, 0.3
    for i, k in enumerate(keys):
        x = i * (w + gap)
        shape = shapes[k]
        note = _fmt_shape(shape)
        if k in ("token_sequence", "lstm_output"):
            note = f"{shape[1]}x{shape[2]} (seq)"
        if k in ("backbone_features", "aligned_grid"):
            note = f"{shape[2]}x{shape[3]}x{shape[1]}"
        _box(ax, x, 0.6, w, h, _HYBRID_LABELS[k], _COLORS.get(k, PALETTE[0]))
        ax.text(x + w / 2, 0.42, note, ha="center", va="top", fontsize=6.6, family="monospace")
        if i:
            _arrow(ax, x - gap, 0.6 + h / 2, x, 0.6 + h / 2)
    ax.set_xlim(-0.1, n * (w + gap))
    ax.set_ylim(0, 1.9)
    ax.axis("off")
    ax.set_title(title or "Hybrid model: shapes recorded from a forward pass of this repository's code",
                 fontsize=9)
    return save(fig, out_dir, stem)


def sequential_diagram(shapes: list[tuple[str, tuple]], out_dir: str | Path,
                       stem: str = "custom_cnn_architecture", title: str | None = None) -> list[Path]:
    apply_style()
    keep = [(n, s) for n, s in shapes if not n.split(":")[-1].startswith(("ReLU", "Dropout"))]
    n = len(keep)
    cols = min(n, 8)
    rows = (n + cols - 1) // cols
    fig, ax = plt.subplots(figsize=(1.2 * cols + 0.5, 1.55 * rows + 0.4))
    w, h, gx, gy = 0.95, 0.7, 0.25, 0.75
    for i, (name, shape) in enumerate(keep):
        r, c = divmod(i, cols)
        x, y = c * (w + gx), (rows - 1 - r) * (h + gy)
        kind = name.split(":")[-1]
        color = {"Conv2d": PALETTE[0], "BatchNorm2d": PALETTE[5], "MaxPool2d": PALETTE[2],
                 "input": "#DDDDDD", "logits": "#444444"}.get(kind, PALETTE[1])
        _box(ax, x, y, w, h, "Classifier\nhead" if kind == "logits" else kind, color)
        ax.text(x + w / 2, y - 0.05, _fmt_shape(shape), ha="center", va="top", fontsize=6.3,
                family="monospace")
        if c:
            _arrow(ax, x - gx, y + h / 2, x, y + h / 2)
    ax.set_xlim(-0.1, cols * (w + gx))
    ax.set_ylim(-0.4, rows * (h + gy))
    ax.axis("off")
    ax.set_title(title or "Custom CNN: layer outputs recorded from a forward pass", fontsize=9)
    return save(fig, out_dir, stem)


def shapes_markdown(shapes: dict[str, tuple] | list[tuple[str, tuple]]) -> str:
    items = shapes.items() if isinstance(shapes, dict) else shapes
    lines = ["| stage | shape (batch first) |", "|---|---|"]
    lines += [f"| {k} | {tuple(v)} |" for k, v in items]
    return "\n".join(lines) + "\n"
