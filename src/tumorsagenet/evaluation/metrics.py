"""Single-label multiclass metrics.

Definitions follow scikit-learn. Zero denominators (a class never predicted, or
absent from y_true) give 0.0 for that class's precision/recall and the class is
listed in ``undefined_classes`` so a reader can see why. The "samples avg" row
in the paper's KNN tables is a multilabel metric; it is deliberately not
reported here (see ``evaluation.audit`` for how it arises).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, matthews_corrcoef, precision_recall_fscore_support

from .calibration import multiclass_brier, top_label_ece
from .roc import ovr_curves


def confusion(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Rows = true class, columns = predicted class, fixed label order 0..K-1."""
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred differ in length")
    if len(y_true) and (min(y_true.min(), y_pred.min()) < 0 or max(y_true.max(), y_pred.max()) >= num_classes):
        raise ValueError("label outside 0..K-1")
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def per_class_table(cm: np.ndarray, class_names: Sequence[str]) -> pd.DataFrame:
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    total = cm.sum()
    fp, fn = predicted - tp, support - tp
    tn = total - tp - fp - fn
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        recall = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
        specificity = np.where(tn + fp > 0, tn / (tn + fp), 0.0)
    return pd.DataFrame({
        "class": list(class_names), "precision": precision, "recall": recall, "f1": f1,
        "specificity": specificity, "support": support.astype(int), "predicted": predicted.astype(int),
        "tp": tp.astype(int), "fp": fp.astype(int), "fn": fn.astype(int), "tn": tn.astype(int),
    })


def summarize(y_true: np.ndarray, probs: np.ndarray, class_names: Sequence[str]) -> dict:
    """All headline metrics for one cohort. ``probs`` must be [N, K] and sum to 1."""
    y_true = np.asarray(y_true, int)
    probs = np.asarray(probs, float)
    k = len(class_names)
    if probs.shape != (len(y_true), k):
        raise ValueError(f"probs shape {probs.shape} != ({len(y_true)}, {k})")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("probability rows do not sum to 1")
    y_pred = probs.argmax(axis=1)
    cm = confusion(y_true, y_pred, k)
    table = per_class_table(cm, class_names)
    labels = list(range(k))
    present = np.unique(y_true)
    p_m, r_m, f_m, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                       average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                       average="weighted", zero_division=0)
    curves = ovr_curves(y_true, probs, class_names)
    out = {
        "n": int(len(y_true)),
        "correct": int((y_pred == y_true).sum()),
        "accuracy": float((y_pred == y_true).mean()),
        "balanced_accuracy": float(table.loc[present, "recall"].mean()),
        "macro_precision": float(p_m), "macro_recall": float(r_m), "macro_f1": float(f_m),
        "weighted_precision": float(p_w), "weighted_recall": float(r_w), "weighted_f1": float(f_w),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "log_loss": float(log_loss(y_true, np.clip(probs, 1e-15, 1.0), labels=labels)),
        "brier": multiclass_brier(y_true, probs),
        "ece_top_label_15bins": top_label_ece(y_true, probs, n_bins=15),
        "macro_auc_ovr": curves["macro_auc"],
        "micro_auc_ovr": curves["micro_auc"],
        "macro_average_precision": curves["macro_ap"],
        "undefined_classes": [class_names[i] for i in range(k) if i not in set(present.tolist())],
        "confusion_matrix": cm.tolist(),
    }
    return out
