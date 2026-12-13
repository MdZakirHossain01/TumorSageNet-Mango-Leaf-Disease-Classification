import numpy as np
import pytest
from PIL import Image

from conftest import make_manifest_frame
from tumorsagenet.data.duplicates import find_duplicate_groups
from tumorsagenet.data.manifest import (
    REFERENCE_CLASSES_8,
    DataValidationError,
    build_manifest,
    manifest_hash,
    normalise_label,
    read_manifest,
    resolve_class_names,
    safe_join,
    validate_manifest,
    write_manifest,
)
from tumorsagenet.data.split import (
    grouped_stratified_split,
    split_summary,
    target_counts,
    verify_split,
)


def test_manifest_from_fixture(fixture_manifest):
    df = fixture_manifest
    assert len(df) == 48
    assert sorted(df.label.unique()) == sorted(REFERENCE_CLASSES_8)
    assert df.sample_id.is_unique
    validate_manifest(df, REFERENCE_CLASSES_8)


def test_manifest_roundtrip_and_hash(tmp_path, fixture_manifest):
    p = tmp_path / "m.csv"
    write_manifest(fixture_manifest, p)
    back = read_manifest(p)
    assert manifest_hash(back) == manifest_hash(fixture_manifest)


def test_safe_join_rejects_traversal(tmp_path):
    with pytest.raises(DataValidationError):
        safe_join(tmp_path, "../outside.png")


def test_label_normalisation_and_class_resolution():
    assert normalise_label("Sooty_Mould") == normalise_label("sooty mould")
    with pytest.raises(DataValidationError):
        resolve_class_names(["Anthracnose", "Leaf Rust"], REFERENCE_CLASSES_8)
    assert resolve_class_names(["anthracnose"], REFERENCE_CLASSES_8) == list(REFERENCE_CLASSES_8)


def test_missing_root_raises(tmp_path):
    with pytest.raises(DataValidationError):
        build_manifest(tmp_path / "nope")


def test_rotated_copy_is_grouped_as_duplicate(tmp_path):
    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    other = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    (tmp_path / "A").mkdir()
    (tmp_path / "B").mkdir()
    Image.fromarray(base).save(tmp_path / "A" / "orig.png")
    Image.fromarray(np.rot90(base).copy()).save(tmp_path / "A" / "rot.png")
    Image.fromarray(other).save(tmp_path / "B" / "x.png")
    df, _ = build_manifest(tmp_path, ["A", "B"], source="test")
    df, pairs = find_duplicate_groups(df, tmp_path)
    g = df.set_index("relative_path").duplicate_group
    assert g["A/orig.png"] == g["A/rot.png"]
    assert g["B/x.png"] != g["A/orig.png"]
    assert len(pairs) >= 1


def test_target_counts_largest_remainder():
    assert target_counts(800, (0.7, 0.2, 0.1)) == [560, 160, 80]
    assert sum(target_counts(97, (0.7, 0.2, 0.1))) == 97


def test_grouped_split_keeps_leaves_together():
    df = make_manifest_frame(20, groups_of=2)
    out = grouped_stratified_split(df, (0.7, 0.2, 0.1), 0, ("leaf_id",))
    assert (out.groupby("leaf_id").split.nunique() == 1).all()
    tab = split_summary(out)
    assert tab.loc["TOTAL"].sum() == 40
    assert out.split.value_counts()["train"] == 28


def test_split_is_deterministic():
    df = make_manifest_frame(20)
    a = grouped_stratified_split(df, (0.7, 0.2, 0.1), 3, ("leaf_id",))
    b = grouped_stratified_split(df, (0.7, 0.2, 0.1), 3, ("leaf_id",))
    assert a.split.tolist() == b.split.tolist()


def test_verify_split_catches_leakage():
    df = make_manifest_frame(10)
    df["split"] = ["train", "val", "test", "train", "train"] * 4
    df.loc[1, "sha256"] = df.loc[0, "sha256"]
    with pytest.raises(DataValidationError):
        verify_split(df)
    df = make_manifest_frame(10)
    df["split"] = ["train", "val", "test", "train", "train"] * 4
    df.loc[1, "duplicate_group"] = df.loc[0, "duplicate_group"]
    with pytest.raises(DataValidationError):
        verify_split(df)


def test_augmented_rows_inherit_parent_split_and_must_be_train():
    import pandas as pd

    from tumorsagenet.data.split import _inherit_parent_split
    df = make_manifest_frame(5)
    df["split"] = ["train", "train", "train", "val", "test"] * 2
    aug = df.iloc[[0]].copy()
    aug["sample_id"], aug["sha256"], aug["is_augmented"], aug["parent_id"] = "a-aug", "f" * 64, True, "a-0"
    out = _inherit_parent_split(pd.concat([df, aug], ignore_index=True))
    assert out.set_index("sample_id").split["a-aug"] == "train"
    bad = aug.assign(parent_id="a-3", sample_id="a-aug2")
    with pytest.raises(DataValidationError):
        _inherit_parent_split(pd.concat([df, bad], ignore_index=True))
