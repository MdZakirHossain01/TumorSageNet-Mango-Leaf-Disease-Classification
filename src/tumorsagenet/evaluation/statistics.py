"""Uncertainty and paired hypothesis tests (supplementary; none are in the paper).

* Wilson score intervals use the actual denominator. Images from the same leaf
  or orchard are not independent; when group IDs exist use the cluster
  bootstrap instead and say so.
* Paired tests align models by ``sample_id`` and refuse mismatched cohorts.
* Pairwise p-values are Holm-adjusted across the declared comparison family.
* Seed repeats are summarised separately; they are not independent samples.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2, norm


def wilson_interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    if not 0 <= k <= n:
        raise ValueError("require 0 <= k <= n")
    z = norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # The Wilson bounds are exactly 0 at k == 0 and exactly 1 at k == n; floating-point
    # cancellation otherwise leaves values such as 0.9999999999999999.
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return float(lo), float(hi)


def _resample_indices(n: int, rng: np.random.Generator, groups: np.ndarray | None,
                      strata: np.ndarray | None) -> np.ndarray:
    if groups is not None:
        uniq = np.unique(groups)
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        members = {g: np.flatnonzero(groups == g) for g in uniq}
        return np.concatenate([members[g] for g in chosen])
    if strata is not None:
        parts = [rng.choice(np.flatnonzero(strata == s), size=int((strata == s).sum()), replace=True)
                 for s in np.unique(strata)]
        return np.concatenate(parts)
    return rng.integers(0, n, size=n)


def bootstrap_ci(metric: Callable[[np.ndarray], float], n: int, n_resamples: int = 2000,
                 alpha: float = 0.05, seed: int = 0, groups: np.ndarray | None = None,
                 strata: np.ndarray | None = None) -> dict:
    """Percentile bootstrap. ``metric`` receives an index array into the cohort."""
    rng = np.random.default_rng(seed)
    point = float(metric(np.arange(n)))
    stats = []
    for _ in range(n_resamples):
        v = metric(_resample_indices(n, rng, groups, strata))
        if v is not None and np.isfinite(v):
            stats.append(v)
    if not stats:
        return {"estimate": point, "lower": float("nan"), "upper": float("nan"), "n_valid": 0}
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return {"estimate": point, "lower": float(lo), "upper": float(hi), "n_valid": len(stats),
            "method": "cluster" if groups is not None else ("stratified" if strata is not None else "iid")}


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact (binomial) McNemar test on discordant pairs."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    if a.shape != b.shape:
        raise ValueError("paired arrays differ in length")
    only_a = int((a & ~b).sum())
    only_b = int((~a & b).sum())
    n_disc = only_a + only_b
    p = 1.0 if n_disc == 0 else float(binomtest(only_a, n_disc, 0.5).pvalue)
    return {"a_only_correct": only_a, "b_only_correct": only_b, "discordant": n_disc,
            "n": int(len(a)), "p_value": p, "accuracy_difference": float(a.mean() - b.mean())}


def cochran_q(correct: np.ndarray) -> dict:
    """Cochran's Q for m paired binary outcomes; ``correct`` is [N, m]."""
    x = np.asarray(correct, float)
    n, m = x.shape
    if m < 2:
        raise ValueError("need at least two models")
    col, row = x.sum(axis=0), x.sum(axis=1)
    total = x.sum()
    denom = m * total - (row**2).sum()
    if denom == 0:
        return {"q": float("nan"), "df": m - 1, "p_value": float("nan"),
                "note": "undefined: every sample has identical outcomes across models"}
    q = (m - 1) * (m * (col**2).sum() - total**2) / denom
    return {"q": float(q), "df": m - 1, "p_value": float(chi2.sf(q, m - 1)), "n": n}


def holm(pvalues: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def paired_bootstrap_difference(metric: Callable[[np.ndarray, np.ndarray], float], y_true: np.ndarray,
                                pred_a: np.ndarray, pred_b: np.ndarray, n_resamples: int = 2000,
                                seed: int = 0, groups: np.ndarray | None = None) -> dict:
    """CI for metric(a) - metric(b) on the same resampled cohort; two-sided bootstrap p."""
    n = len(y_true)
    rng = np.random.default_rng(seed)
    point = metric(y_true, pred_a) - metric(y_true, pred_b)
    diffs = []
    for _ in range(n_resamples):
        i = _resample_indices(n, rng, groups, None)
        diffs.append(metric(y_true[i], pred_a[i]) - metric(y_true[i], pred_b[i]))
    diffs = np.asarray(diffs)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    p = float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))
    return {"difference": float(point), "lower": float(lo), "upper": float(hi), "p_value": p}


def align_predictions(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Inner-join two prediction tables on sample_id; reject mismatched cohorts."""
    for name, df in (("a", a), ("b", b)):
        if df["sample_id"].duplicated().any():
            raise ValueError(f"duplicate sample_id in predictions {name}")
    if set(a["sample_id"]) != set(b["sample_id"]):
        raise ValueError("prediction tables cover different samples; cohorts do not match")
    merged = a.merge(b, on="sample_id", suffixes=("_a", "_b"))
    if (merged["true_id_a"] != merged["true_id_b"]).any():
        raise ValueError("true labels disagree between prediction tables")
    return merged
