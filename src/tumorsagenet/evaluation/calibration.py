"""Multiclass Brier score and top-label expected calibration error."""

from __future__ import annotations

import numpy as np
import pandas as pd


def multiclass_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Mean over samples of sum_k (p_k - 1[y=k])^2; range [0, 2]."""
    onehot = np.eye(probs.shape[1])[np.asarray(y_true, int)]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def reliability_table(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> pd.DataFrame:
    """Equal-width confidence bins on the top-label probability."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == np.asarray(y_true, int)).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        rows.append({"bin": b, "lower": edges[b], "upper": edges[b + 1], "count": int(m.sum()),
                     "confidence": float(conf[m].mean()) if m.any() else np.nan,
                     "accuracy": float(correct[m].mean()) if m.any() else np.nan})
    return pd.DataFrame(rows)


def top_label_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    t = reliability_table(y_true, probs, n_bins)
    t = t[t["count"] > 0]
    return float((t["count"] * (t["confidence"] - t["accuracy"]).abs()).sum() / t["count"].sum())
