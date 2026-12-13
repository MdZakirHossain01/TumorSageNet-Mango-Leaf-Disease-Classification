"""One-vs-rest ROC and precision-recall from predicted probabilities.

A class with no positives (or no negatives) in the cohort has an undefined
AUC; it is reported as ``None`` and excluded from the macro mean, never set to
0 or 1. Curves are computed from probability columns; computing ROC from hard
labels or a confusion matrix is not supported on purpose.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve

GRID = np.linspace(0.0, 1.0, 201)


def ovr_curves(y_true: np.ndarray, probs: np.ndarray, class_names: Sequence[str]) -> dict:
    y_true = np.asarray(y_true, int)
    k = len(class_names)
    onehot = np.eye(k, dtype=int)[y_true]
    per_class, roc_rows, pr_rows, tprs = [], [], [], []
    for c in range(k):
        pos = onehot[:, c]
        if pos.sum() == 0 or pos.sum() == len(pos):
            per_class.append({"class": class_names[c], "auc": None, "ap": None,
                              "note": "undefined: class absent or only class present"})
            continue
        fpr, tpr, _ = roc_curve(pos, probs[:, c])
        prec, rec, _ = precision_recall_curve(pos, probs[:, c])
        a = float(auc(fpr, tpr))
        ap = float(average_precision_score(pos, probs[:, c]))
        per_class.append({"class": class_names[c], "auc": a, "ap": ap, "note": ""})
        tprs.append(np.interp(GRID, fpr, tpr))
        roc_rows += [{"curve": "roc", "class": class_names[c], "x": float(x), "y": float(y)}
                     for x, y in zip(fpr, tpr, strict=True)]
        pr_rows += [{"curve": "pr", "class": class_names[c], "x": float(x), "y": float(y)}
                    for x, y in zip(rec, prec, strict=True)]
    defined = [p["auc"] for p in per_class if p["auc"] is not None]
    aps = [p["ap"] for p in per_class if p["ap"] is not None]
    micro_auc = None
    if 0 < onehot.sum() < onehot.size:
        fpr, tpr, _ = roc_curve(onehot.ravel(), probs.ravel())
        micro_auc = float(auc(fpr, tpr))
        roc_rows += [{"curve": "roc", "class": "micro", "x": float(x), "y": float(y)}
                     for x, y in zip(fpr, tpr, strict=True)]
    if tprs:
        mean_tpr = np.mean(tprs, axis=0)
        roc_rows += [{"curve": "roc", "class": "macro_interp", "x": float(x), "y": float(y)}
                     for x, y in zip(GRID, mean_tpr, strict=True)]
    return {
        "per_class": per_class,
        "macro_auc": float(np.mean(defined)) if defined else None,
        "micro_auc": micro_auc,
        "macro_ap": float(np.mean(aps)) if aps else None,
        "n_defined_classes": len(defined),
        "roc_points": pd.DataFrame(roc_rows, columns=["curve", "class", "x", "y"]),
        "pr_points": pd.DataFrame(pr_rows, columns=["curve", "class", "x", "y"]),
    }
