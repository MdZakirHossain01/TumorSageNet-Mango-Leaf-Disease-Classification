"""Exact and near-duplicate detection.

Exact duplicates share a SHA-256. Near duplicates are found with a 64-bit
difference hash (dHash) computed on the image and on its 90/180/270-degree
rotations and mirror images, so rotated or flipped copies of one leaf - the
typical output of offline augmentation - are clustered together. Zoomed
crops are only caught when the zoom is mild; that limit is reported, not hidden.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def dhash_bits(img: Image.Image, size: int = 8) -> np.ndarray:
    """Return a boolean array of size*size dHash bits for a PIL image."""
    gray = img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    a = np.asarray(gray, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def _pack(bits: np.ndarray) -> np.uint64:
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))


def image_hashes(path: str | Path, invariant: bool = True) -> list[np.uint64]:
    with Image.open(path) as im:
        im = im.convert("RGB")
        variants = [im]
        if invariant:
            variants += [im.rotate(a, expand=True) for a in (90, 180, 270)]
            variants += [im.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
                         im.transpose(Image.Transpose.FLIP_TOP_BOTTOM)]
        return [_pack(dhash_bits(v)) for v in variants]


def hamming_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances between uint64 hash vectors a (n) and b (m)."""
    x = np.bitwise_xor(a[:, None], b[None, :])
    return _POPCOUNT[x.view(np.uint8)].reshape(*x.shape, 8).sum(axis=-1)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[max(ri, rj)] = min(ri, rj)


def find_duplicate_groups(
    df: pd.DataFrame,
    data_root: str | Path,
    threshold: int = 6,
    invariant: bool = True,
    block: int = 1024,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster exact and near duplicates.

    Returns (manifest with ``duplicate_group`` filled, pair report). A singleton
    keeps its own sample_id as group so every row has a group key.
    """
    root = Path(data_root)
    n = len(df)
    uf = _UnionFind(n)
    pairs: list[dict] = []
    ids = df["sample_id"].tolist()
    # exact duplicates
    for _, idx in df.groupby("sha256").indices.items():
        for k in idx[1:]:
            uf.union(int(idx[0]), int(k))
            pairs.append({"a": ids[idx[0]], "b": ids[k], "kind": "exact", "distance": 0})
    # near duplicates: compare original hash of i against all variants of j
    base = np.empty(n, dtype=np.uint64)
    variants: list[list[np.uint64]] = []
    for i, rel in enumerate(df["relative_path"]):
        hs = image_hashes(root / rel, invariant=invariant)
        base[i] = hs[0]
        variants.append(hs)
    n_var = len(variants[0])
    var_mat = np.array(variants, dtype=np.uint64)  # n x n_var
    for start in range(0, n, block):
        stop = min(start + block, n)
        best = np.full((stop - start, n), 64, dtype=np.int64)
        for v in range(n_var):
            best = np.minimum(best, hamming_matrix(base[start:stop], var_mat[:, v]))
        rows, cols = np.nonzero(best <= threshold)
        for r, c in zip(rows, cols, strict=True):
            i = start + int(r)
            j = int(c)
            if j == i:
                continue
            if uf.find(i) != uf.find(j):
                pairs.append({"a": ids[i], "b": ids[j], "kind": "near", "distance": int(best[r, c])})
            uf.union(i, j)
    roots = [uf.find(i) for i in range(n)]
    out = df.copy()
    out["duplicate_group"] = [ids[r] for r in roots]
    report = pd.DataFrame(pairs, columns=["a", "b", "kind", "distance"])
    return out, report


def duplicate_summary(df: pd.DataFrame) -> dict:
    sizes = df.groupby("duplicate_group").size()
    mixed = df.groupby("duplicate_group")["label"].nunique()
    return {
        "n_images": int(len(df)),
        "n_groups": int(len(sizes)),
        "n_images_in_multi_groups": int(sizes[sizes > 1].sum()),
        "largest_group": int(sizes.max()) if len(sizes) else 0,
        "groups_with_conflicting_labels": int((mixed > 1).sum()),
    }
