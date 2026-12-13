import numpy as np
import pandas as pd
import pytest

from tumorsagenet.evaluation.calibration import multiclass_brier, reliability_table, top_label_ece
from tumorsagenet.evaluation.metrics import confusion, per_class_table, summarize
from tumorsagenet.evaluation.roc import ovr_curves
from tumorsagenet.evaluation.statistics import (
    align_predictions,
    bootstrap_ci,
    cochran_q,
    holm,
    mcnemar_exact,
    paired_bootstrap_difference,
    wilson_interval,
)


def test_confusion_and_per_class_by_hand(probs_fixture):
    y, p = probs_fixture
    cm = confusion(y, p.argmax(1), 3)
    assert cm.tolist() == [[1, 0, 0], [0, 1, 0], [1, 0, 1]]
    t = per_class_table(cm, ["a", "b", "c"]).set_index("class")
    assert t.loc["a", "precision"] == 0.5 and t.loc["c", "recall"] == 0.5
    assert t.loc["c", "precision"] == 1.0 and t.loc["b", "f1"] == 1.0
    with pytest.raises(ValueError):
        confusion([0, 3], [0, 0], 3)


def test_summarize_values(probs_fixture):
    y, p = probs_fixture
    s = summarize(y, p, ["a", "b", "c"])
    assert s["accuracy"] == 0.75 and s["correct"] == 3
    assert s["undefined_classes"] == []
    assert np.isclose(s["brier"], np.mean([0.06, 0.14, 0.14, 0.36 + 0.09 + 0.81]))
    with pytest.raises(ValueError):
        summarize(y, p * 2, ["a", "b", "c"])


def test_undefined_class_auc_is_none_not_zero():
    y = np.array([0, 0, 1, 1])
    p = np.array([[0.9, 0.05, 0.05], [0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.3, 0.6, 0.1]])
    c = ovr_curves(y, p, ["a", "b", "c"])
    assert c["per_class"][2]["auc"] is None
    assert c["macro_auc"] == 1.0 and c["n_defined_classes"] == 2
    s = summarize(y, p, ["a", "b", "c"])
    assert s["undefined_classes"] == ["c"]
    assert set(c["roc_points"]["class"]) >= {"a", "b", "micro", "macro_interp"}


def test_calibration_perfect_and_ece():
    y = np.array([0, 1])
    p = np.eye(2)[y]
    assert multiclass_brier(y, p) == 0.0 and top_label_ece(y, p) == 0.0
    p2 = np.array([[0.6, 0.4], [0.6, 0.4]])
    assert np.isclose(top_label_ece(y, p2), 0.1)
    assert reliability_table(y, p2)["count"].sum() == 2


def test_wilson_80_of_80():
    lo, hi = wilson_interval(80, 80)
    assert round(lo, 4) == 0.9542 and hi == 1.0
    assert wilson_interval(0, 80)[0] == 0.0
    assert all(np.isnan(wilson_interval(0, 0)))
    with pytest.raises(ValueError):
        wilson_interval(5, 4)


def test_mcnemar_exact():
    a = np.array([1] * 10 + [0] * 2 + [1] * 5, bool)
    b = np.array([0] * 10 + [1] * 2 + [1] * 5, bool)
    r = mcnemar_exact(a, b)
    assert (r["a_only_correct"], r["b_only_correct"]) == (10, 2)
    assert np.isclose(r["p_value"], 0.0385742, atol=1e-6)
    assert mcnemar_exact(a, a)["p_value"] == 1.0


def test_cochran_q_hand_value():
    x = np.array([[1, 1, 0], [1, 0, 0], [1, 1, 1], [0, 0, 0], [1, 0, 0], [1, 1, 0]])
    r = cochran_q(x)
    # columns 5,3,1; rows 2,1,3,0,1,2 -> Q = 2*(3*35-81)/(3*9-19) = 6.0
    assert np.isclose(r["q"], 6.0) and r["df"] == 2
    assert np.isnan(cochran_q(np.ones((4, 3)))["q"])


def test_holm_adjustment():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_bootstrap_reproducible_and_cluster():
    y = np.array([1, 0, 1, 1, 0, 1, 1, 1])
    f = lambda idx: float(y[idx].mean())  # noqa: E731
    a = bootstrap_ci(f, len(y), 300, seed=1)
    b = bootstrap_ci(f, len(y), 300, seed=1)
    assert a == b and a["lower"] <= a["estimate"] <= a["upper"]
    c = bootstrap_ci(f, len(y), 300, seed=1, groups=np.array([0, 0, 1, 1, 2, 2, 3, 3]))
    assert c["method"] == "cluster"


def test_paired_bootstrap_and_alignment():
    y = np.array([0, 1, 1, 0, 1])
    acc = lambda t, p: float((t == p).mean())  # noqa: E731
    r = paired_bootstrap_difference(acc, y, y.copy(), 1 - y, 200, seed=0)
    assert r["difference"] == 1.0 and r["lower"] == 1.0
    a = pd.DataFrame({"sample_id": ["x", "y"], "true_id": [0, 1]})
    with pytest.raises(ValueError):
        align_predictions(a, a.assign(sample_id=["x", "z"]))
    with pytest.raises(ValueError):
        align_predictions(a, a.assign(true_id=[1, 1]))
