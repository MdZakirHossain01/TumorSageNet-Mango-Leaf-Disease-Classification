"""Image manifest: one row per original image, checksummed and validated.

The manifest is the single source of truth for labels and splits. Labels are
read from a class-per-folder layout or an explicit label CSV; a folder name is
only accepted as a label when it matches the configured class list, so a
misspelt or unexpected folder fails loudly instead of creating a new class.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError

from ..reproducibility import sha256_file

# Order used by Tables 3, 4, 6 and Fig. 12 of the paper (alphabetical).
REFERENCE_CLASSES_8: tuple[str, ...] = (
    "Anthracnose",
    "Bacterial Canker",
    "Cutting Weevil",
    "Die Back",
    "Gall Midge",
    "Healthy",
    "Powdery Mildew",
    "Sooty Mould",
)
# Page 6 acquisition list (six diseases; no Healthy, no Cutting Weevil).
ACQUISITION_CLASSES_6: tuple[str, ...] = (
    "Anthracnose",
    "Bacterial Canker",
    "Die Back",
    "Gall Midge",
    "Powdery Mildew",
    "Sooty Mould",
)

MANIFEST_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "relative_path",
    "label",
    "class_id",
    "sha256",
    "width",
    "height",
    "source",
    "orchard_id",
    "tree_id",
    "leaf_id",
    "session_id",
    "duplicate_group",
    "split",
    "is_augmented",
    "parent_id",
)
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
ALLOWED_MODES = frozenset({"RGB", "RGBA", "L", "P", "CMYK", "I;16"})
MAX_PIXELS = 50_000_000  # 6000x4000 = 24 MP is the paper's stated capture size


class DataValidationError(ValueError):
    """Raised when the dataset or manifest violates the data contract."""


def normalise_label(name: str) -> str:
    return re.sub(r"[\s_\-]+", " ", name).strip().casefold()


def resolve_class_names(found: Iterable[str], expected: Sequence[str] | None) -> list[str]:
    """Map folder names onto the configured class list (case/spacing-insensitive)."""
    found = sorted(set(found))
    if not expected:
        return found
    lookup = {normalise_label(c): c for c in expected}
    unknown = [f for f in found if normalise_label(f) not in lookup]
    if unknown:
        raise DataValidationError(
            f"Folders {unknown} do not match configured classes {list(expected)}"
        )
    return list(expected)


def safe_join(root: Path, relative: str | Path) -> Path:
    """Resolve ``relative`` under ``root``; reject traversal and escaping symlinks."""
    root_resolved = root.resolve()
    candidate = (root_resolved / relative).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise DataValidationError(f"Path escapes data root: {relative}") from exc
    return candidate


def inspect_image(path: Path) -> tuple[int, int, str]:
    """Return (width, height, mode); raise DataValidationError for corrupt files."""
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            width, height, mode = im.width, im.height, im.mode
            if width * height > MAX_PIXELS:
                raise DataValidationError(f"Image too large ({width}x{height}): {path.name}")
            im.load()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise DataValidationError(f"Corrupt or unreadable image: {path.name}: {exc}") from exc
    if mode not in ALLOWED_MODES:
        raise DataValidationError(f"Unsupported image mode {mode}: {path.name}")
    return width, height, mode


def _sample_id(label: str, sha: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", label.casefold()).strip("-")
    return f"{slug}-{sha[:12]}"


def build_manifest(
    data_root: str | Path,
    class_names: Sequence[str] | None = None,
    source: str = "authorized_original",
    skip_invalid: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Scan a class-per-folder tree. Returns (manifest, rejected-file messages)."""
    root = Path(data_root)
    if not root.is_dir():
        raise DataValidationError(f"Data root does not exist: {root}")
    folders = [p for p in sorted(root.iterdir()) if p.is_dir() and not p.name.startswith(".")]
    if not folders:
        raise DataValidationError(f"No class folders under {root}")
    classes = resolve_class_names([f.name for f in folders], class_names)
    label_of = {normalise_label(c): c for c in classes}
    rows, rejected = [], []
    for folder in folders:
        label = label_of[normalise_label(folder.name)]
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
                continue
            rel = path.relative_to(root)
            try:
                resolved = safe_join(root, rel)  # catches symlinks pointing outside root
                width, height, _ = inspect_image(resolved)
            except DataValidationError as exc:
                if not skip_invalid:
                    raise
                rejected.append(str(exc))
                continue
            sha = sha256_file(resolved)
            rows.append(
                {
                    "sample_id": _sample_id(label, sha),
                    "relative_path": rel.as_posix(),
                    "label": label,
                    "class_id": classes.index(label),
                    "sha256": sha,
                    "width": width,
                    "height": height,
                    "source": source,
                    "orchard_id": None,
                    "tree_id": None,
                    "leaf_id": None,
                    "session_id": None,
                    "duplicate_group": None,
                    "split": None,
                    "is_augmented": False,
                    "parent_id": None,
                }
            )
    if not rows:
        raise DataValidationError(f"No readable images found under {root}")
    df = pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS))
    check_label_conflicts(df)
    # Byte-identical files in the same class share a sha -> make sample_id unique.
    dup = df.duplicated("sample_id", keep=False)
    if dup.any():
        df.loc[dup, "sample_id"] = [
            f"{sid}-{hashlib.sha256(p.encode()).hexdigest()[:6]}"
            for sid, p in zip(df.loc[dup, "sample_id"], df.loc[dup, "relative_path"], strict=True)
        ]
    return df, rejected


def check_label_conflicts(df: pd.DataFrame) -> None:
    """Identical bytes must never carry two different labels."""
    per_hash = df.groupby("sha256")["label"].nunique()
    bad = per_hash[per_hash > 1]
    if len(bad):
        examples = df[df["sha256"].isin(bad.index)][["relative_path", "label"]].head(6)
        raise DataValidationError(
            f"{len(bad)} identical image(s) carry conflicting labels:\n{examples.to_string()}"
        )


def validate_manifest(df: pd.DataFrame, class_names: Sequence[str] | None = None) -> None:
    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"Manifest missing columns: {missing}")
    if df["sample_id"].duplicated().any():
        raise DataValidationError("Duplicate sample_id values in manifest")
    if df["label"].isna().any():
        raise DataValidationError("Manifest contains rows without a label")
    for rel in df["relative_path"]:
        p = Path(str(rel))
        if p.is_absolute() or ".." in p.parts:
            raise DataValidationError(f"relative_path must stay inside data root: {rel}")
    if class_names:
        unknown = set(df["label"]) - set(class_names)
        if unknown:
            raise DataValidationError(f"Labels not in class list: {sorted(unknown)}")
        expected_ids = df["label"].map({c: i for i, c in enumerate(class_names)})
        if (expected_ids != df["class_id"]).any():
            raise DataValidationError("class_id does not match class order")
    check_label_conflicts(df)


def class_names_from_manifest(df: pd.DataFrame) -> list[str]:
    pairs = df[["class_id", "label"]].drop_duplicates().sort_values("class_id")
    if pairs["class_id"].duplicated().any():
        raise DataValidationError("class_id maps to more than one label")
    return pairs["label"].tolist()


def write_manifest(df: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def read_manifest(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise DataValidationError(f"Manifest not found: {path}")
    df = pd.read_csv(path, dtype={"sample_id": str, "relative_path": str, "label": str})
    validate_manifest(df)
    df["is_augmented"] = df["is_augmented"].astype(bool)
    return df


def manifest_hash(df: pd.DataFrame) -> str:
    """Hash of identity, label and split columns: changes iff the cohort changes."""
    cols = ["sample_id", "sha256", "label", "split"]
    payload = df[cols].sort_values("sample_id").to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def class_counts(df: pd.DataFrame) -> pd.DataFrame:
    table = df.pivot_table(index="label", columns="split", values="sample_id", aggfunc="count")
    table = table.fillna(0).astype(int)
    table["total"] = table.sum(axis=1)
    return table
