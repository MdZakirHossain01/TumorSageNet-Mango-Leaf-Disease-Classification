"""Deterministic, group-aware, stratified train/validation/test partitioning.

A *unit* is a connected component of images that share any non-null group key
(tree, leaf, session, duplicate cluster). Whole units are assigned to one split,
so related images can never straddle the train/test boundary. Units are
stratified by label and assigned greedily to the split with the largest
remaining deficit, which keeps counts close to the target fractions.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .manifest import DataValidationError

SPLITS = ("train", "val", "test")


def _units(df: pd.DataFrame, group_keys: Sequence[str]) -> np.ndarray:
    n = len(df)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for key in group_keys:
        if key not in df.columns:
            continue
        values = df[key].to_numpy()
        first_seen: dict = {}
        for pos, value in enumerate(values):
            if pd.isna(value):
                continue
            if value not in first_seen:
                first_seen[value] = pos
                continue
            ri, rj = find(first_seen[value]), find(pos)
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
    return np.array([find(i) for i in range(n)])


def target_counts(n: int, fractions: Sequence[float]) -> list[int]:
    """Largest-remainder rounding: 800 x (0.7, 0.2, 0.1) -> (560, 160, 80)."""
    raw = np.array(fractions, dtype=float) * n
    counts = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - counts))[: n - counts.sum()]:
        counts[i] += 1
    return counts.tolist()


def grouped_stratified_split(
    df: pd.DataFrame,
    fractions: Sequence[float] = (0.7, 0.2, 0.1),
    seed: int = 42,
    group_keys: Sequence[str] = ("tree_id", "leaf_id", "session_id", "duplicate_group"),
    allow_mixed_label_groups: bool = False,
) -> pd.DataFrame:
    """Return a copy of ``df`` with the ``split`` column filled for original images."""
    if abs(sum(fractions) - 1) > 1e-6:
        raise DataValidationError("fractions must sum to 1")
    out = df.copy()
    originals = out[~out["is_augmented"].astype(bool)].copy()
    unit = _units(originals.reset_index(drop=True), group_keys)
    originals = originals.assign(_unit=unit)
    labels_per_unit = originals.groupby("_unit")["label"].nunique()
    if (labels_per_unit > 1).any() and not allow_mixed_label_groups:
        raise DataValidationError(
            f"{int((labels_per_unit > 1).sum())} group(s) contain more than one label; "
            "resolve the labels or pass allow_mixed_label_groups=True"
        )
    unit_label = originals.groupby("_unit")["label"].agg(lambda s: s.mode().iloc[0])
    unit_size = originals.groupby("_unit").size()
    rng = np.random.default_rng(seed)
    assignment: dict[int, str] = {}
    for label in sorted(unit_label.unique()):
        units = unit_label[unit_label == label].index.to_numpy()
        units = units[rng.permutation(len(units))]
        # place big units first so they do not overshoot small splits late
        units = sorted(units, key=lambda u: -unit_size[u])
        targets = np.array(target_counts(int(unit_size[units].sum()), fractions), dtype=float)
        filled = np.zeros(3)
        for u in units:
            deficit = (targets - filled) / np.maximum(targets, 1)
            k = int(np.argmax(deficit))
            assignment[int(u)] = SPLITS[k]
            filled[k] += unit_size[u]
    originals["split"] = originals["_unit"].map(assignment)
    out.loc[originals.index, "split"] = originals["split"]
    out = _inherit_parent_split(out)
    verify_split(out, group_keys)
    return out


def _inherit_parent_split(df: pd.DataFrame) -> pd.DataFrame:
    aug = df["is_augmented"].astype(bool)
    if not aug.any():
        return df
    parent_split = df.set_index("sample_id")["split"]
    df.loc[aug, "split"] = df.loc[aug, "parent_id"].map(parent_split)
    if df.loc[aug, "split"].isna().any():
        raise DataValidationError("Augmented rows reference unknown parent_id")
    if (df.loc[aug, "split"] != "train").any():
        raise DataValidationError("Only training originals may have augmented children")
    return df


def verify_split(df: pd.DataFrame, group_keys: Sequence[str] = ("duplicate_group",)) -> dict:
    """Fail on leakage. Returns a small report of checks performed."""
    if df["split"].isna().any():
        raise DataValidationError("Some rows have no split")
    bad = set(df["split"]) - set(SPLITS)
    if bad:
        raise DataValidationError(f"Unknown split names: {bad}")
    report = {"checked_keys": [], "sha_overlap": 0}
    sha_splits = df.groupby("sha256")["split"].nunique()
    if (sha_splits > 1).any():
        raise DataValidationError(
            f"{int((sha_splits > 1).sum())} identical image(s) appear in more than one split"
        )
    for key in ("orchard_id", *group_keys):
        if key not in df.columns or df[key].isna().all():
            continue
        per = df[df[key].notna()].groupby(key)["split"].nunique()
        if key != "orchard_id" and (per > 1).any():
            raise DataValidationError(f"Group key '{key}' crosses splits for {int((per > 1).sum())} group(s)")
        report["checked_keys"].append(key)
    missing = {
        s: sorted(set(df["label"]) - set(df.loc[df["split"] == s, "label"])) for s in SPLITS
    }
    report["classes_missing_per_split"] = {k: v for k, v in missing.items() if v}
    return report


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    tab = pd.crosstab(df["label"], df["split"]).reindex(columns=list(SPLITS), fill_value=0)
    tab.loc["TOTAL"] = tab.sum()
    return tab
