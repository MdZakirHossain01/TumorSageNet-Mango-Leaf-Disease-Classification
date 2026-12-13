"""Ablation plans.

Table 8 of the article mixes two backbones in one chain (custom CNN rows, then
hybrid rows) and Table 9 prints placeholders. This module therefore defines
three separate, single-factor chains instead of copying either table:

* ``cnn_chain``: custom CNN, RGB without augmentation -> RGB with augmentation ->
  each colour space with augmentation (paper Table 8 rows 1-3).
* ``hybrid_chain``: EfficientNet-B7 backbone only -> + W-MSA/SW-MSA -> + LSTM
  (paper Table 9 rows 1, 2, 4; Table 8 rows 4-5).
* ``extensions``: components the paper does not isolate (LSTM without
  attention, W-MSA only, SW-MSA only, mean readout) and the optimiser grid the
  paper says it compared (SGD, RMSprop, Adam, Nadam).

Every entry is a config override; ``scripts/run_ablations.py`` runs them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..config import VALID_COLOR_SPACES


@dataclass(frozen=True)
class AblationEntry:
    ablation_id: str
    chain: str
    model: str
    description: str
    paper_row: str
    overrides: dict[str, Any] = field(default_factory=dict)


def cnn_chain() -> list[AblationEntry]:
    rows = [
        AblationEntry("cnn_rgb_noaug", "cnn_chain", "custom_cnn", "Custom CNN, RGB, no augmentation",
                      "Table 8 'Baseline CNN'",
                      {"data": {"color_space": "rgb", "augment": {"enabled": False}}}),
        AblationEntry("cnn_rgb_aug", "cnn_chain", "custom_cnn", "Custom CNN, RGB, augmentation",
                      "Table 8 '+Augmentation'",
                      {"data": {"color_space": "rgb", "augment": {"enabled": True}}}),
    ]
    for space in VALID_COLOR_SPACES:
        if space == "rgb":
            continue
        rows.append(AblationEntry(
            f"cnn_{space}_aug", "cnn_chain", "custom_cnn",
            f"Custom CNN, {space.upper()}, augmentation", "Table 8 '+Color Space' (space not stated)",
            {"data": {"color_space": space, "augment": {"enabled": True}}}))
    return rows


def hybrid_chain() -> list[AblationEntry]:
    return [
        AblationEntry("hyb_backbone_only", "hybrid_chain", "hybrid", "EfficientNet-B7 + linear head",
                      "Table 9 row 1", {"model": {"params": {"mode": "backbone_only"}}}),
        AblationEntry("hyb_attention", "hybrid_chain", "hybrid", "+ patch merging, W-MSA, SW-MSA",
                      "Table 9 row 2; Table 8 '+Attention'",
                      {"model": {"params": {"mode": "attention_no_lstm"}}}),
        AblationEntry("hyb_full", "hybrid_chain", "hybrid", "+ spatial-token LSTM (full model)",
                      "Table 9 row 4; Table 8 '+LSTM'", {"model": {"params": {"mode": "full"}}}),
    ]


def extensions() -> list[AblationEntry]:
    rows = [
        AblationEntry("hyb_lstm_no_attention", "extensions", "hybrid", "Patch merging + LSTM, no attention",
                      "not in paper", {"model": {"params": {"mode": "lstm_no_attention"}}}),
        AblationEntry("hyb_wmsa_only", "extensions", "hybrid", "Full model without SW-MSA", "not in paper",
                      {"model": {"params": {"mode": "full", "use_swmsa": False}}}),
        AblationEntry("hyb_swmsa_only", "extensions", "hybrid", "Full model without W-MSA", "not in paper",
                      {"model": {"params": {"mode": "full", "use_wmsa": False}}}),
        AblationEntry("hyb_mean_readout", "extensions", "hybrid", "Full model, mean-over-tokens readout",
                      "not in paper", {"model": {"params": {"mode": "full", "readout": "mean"}}}),
    ]
    for opt in ("sgd", "rmsprop", "adam", "nadam"):
        rows.append(AblationEntry(f"cnn_opt_{opt}", "extensions", "custom_cnn", f"Custom CNN with {opt}",
                                  "p14 optimiser comparison (results not printed)",
                                  {"train": {"optimizer": opt}}))
    return rows


def ablation_plan(chains: tuple[str, ...] = ("cnn_chain", "hybrid_chain", "extensions")) -> list[AblationEntry]:
    builders = {"cnn_chain": cnn_chain, "hybrid_chain": hybrid_chain, "extensions": extensions}
    unknown = set(chains) - set(builders)
    if unknown:
        raise ValueError(f"unknown ablation chain(s): {sorted(unknown)}")
    out: list[AblationEntry] = []
    for c in chains:
        out.extend(builders[c]())
    ids = [e.ablation_id for e in out]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ablation ids")
    return out


def smoke_overrides(entry: AblationEntry) -> AblationEntry:
    """Swap the 528 px EfficientNet-B7 for the tiny CPU backbone in smoke runs."""
    if entry.model != "hybrid":
        return entry
    return AblationEntry(entry.ablation_id, entry.chain, "hybrid_smoke", entry.description + " [smoke]",
                         entry.paper_row, entry.overrides)
