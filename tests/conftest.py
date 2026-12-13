from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tumorsagenet.data.datasets import make_synthetic_dataset
from tumorsagenet.data.duplicates import find_duplicate_groups
from tumorsagenet.data.manifest import REFERENCE_CLASSES_8, build_manifest


@pytest.fixture(scope="session")
def fixture_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("fixture")
    return make_synthetic_dataset(root, REFERENCE_CLASSES_8, n_per_class=6, size=(48, 64), seed=1)


@pytest.fixture(scope="session")
def fixture_manifest(fixture_root):
    df, rejected = build_manifest(fixture_root, REFERENCE_CLASSES_8, source="synthetic_fixture")
    assert not rejected
    df, _ = find_duplicate_groups(df, fixture_root, threshold=2)
    return df


@pytest.fixture
def probs_fixture():
    """4 samples, 3 classes, hand-checkable."""
    y = np.array([0, 1, 2, 2])
    p = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7], [0.6, 0.3, 0.1]])
    return y, p


def make_manifest_frame(n_per_class: int = 10, classes=("a", "b"), groups_of: int = 1) -> pd.DataFrame:
    rows = []
    for ci, c in enumerate(classes):
        for i in range(n_per_class):
            rows.append({"sample_id": f"{c}-{i}", "relative_path": f"{c}/{i}.png", "label": c,
                         "class_id": ci, "sha256": f"{c}{i:04d}".ljust(64, "0"), "width": 10,
                         "height": 10, "source": "test", "orchard_id": None, "tree_id": None,
                         "leaf_id": f"{c}-leaf{i // groups_of}", "session_id": None,
                         "duplicate_group": f"{c}-{i}", "split": None, "is_augmented": False,
                         "parent_id": None})
    return pd.DataFrame(rows)
