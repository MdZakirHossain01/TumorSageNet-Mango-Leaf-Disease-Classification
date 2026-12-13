"""Synthetic end-to-end run plus CLI exit codes. SMOKE_SYNTHETIC only."""

import json
from pathlib import Path

import pandas as pd
import pytest

from tumorsagenet.cli import main
from tumorsagenet.evaluation.compare import ComparisonError, compare_runs
from tumorsagenet.reporting.provenance import REQUIRED_RUN_FILES, verify_run
from tumorsagenet.smoke import run_smoke

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    out = tmp_path_factory.mktemp("smoke")
    return run_smoke(out, epochs=1, n_per_class=8, models=("custom_cnn", "hybrid_smoke", "knn3"))


def test_smoke_runs_complete_and_verify(smoke):
    assert smoke["status"] == "SMOKE_SYNTHETIC" and smoke["verification_ok"]
    for model, rd in smoke["runs"].items():
        rd = Path(rd)
        for name in REQUIRED_RUN_FILES:
            assert (rd / name).exists(), (model, name)
        meta = json.loads((rd / "run_metadata.json").read_text())
        assert meta["run_status"] == "SMOKE_SYNTHETIC" and "/smoke/" in rd.as_posix()
        preds = pd.read_csv(rd / "predictions.csv")
        assert set(preds.split) == {"test"}
        assert (rd / "figures" / "confusion_matrix.png").exists()
        disc = pd.read_csv(rd / "paper_discrepancies.csv")
        assert not disc.comparable.any()


def test_test_split_never_used_for_selection(smoke):
    rd = Path(smoke["runs"]["custom_cnn"])
    meta = json.loads((rd / "run_metadata.json").read_text())
    hist = pd.read_csv(rd / "history.csv")
    assert "test_loss" not in hist.columns
    assert meta["training"]["best_epoch"] == int(hist.loc[hist.val_loss.idxmin(), "epoch"])


def test_verify_detects_tampering(smoke, tmp_path):
    import shutil
    src = Path(smoke["runs"]["knn3"])
    dst = tmp_path / "copy"
    shutil.copytree(src, dst)
    preds = pd.read_csv(dst / "predictions.csv")
    preds.loc[0, "pred_id"] = (preds.loc[0, "pred_id"] + 1) % 8
    preds.to_csv(dst / "predictions.csv", index=False)
    assert not verify_run(dst)["ok"]


def test_compare_refuses_mixed_status(smoke, tmp_path):
    import shutil
    a = Path(smoke["runs"]["knn3"])
    b = tmp_path / "fake"
    shutil.copytree(a, b)
    meta = json.loads((b / "run_metadata.json").read_text())
    meta["run_status"], meta["model"] = "MEASURED", "other"
    (b / "run_metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ComparisonError):
        compare_runs([a, b])
    with pytest.raises(ComparisonError):
        compare_runs([a])


def test_smoke_comparison_and_explain_outputs(smoke):
    out = Path(smoke["runs"]["custom_cnn"]).parents[2]
    pt = pd.read_csv(out / "comparison" / "paired_tests.csv")
    assert len(pt) == 3 and (pt.mcnemar_holm_p >= pt.mcnemar_exact_p).all()
    assert (Path(smoke["explain"]) / "gradcam.png").exists()
    assert Path(smoke["report"]["tex"]).exists()


def test_cli_exit_codes(tmp_path, capsys):
    assert main(["manifest", "--root", str(tmp_path / "missing")]) == 2
    assert "BLOCKED_NO_ORIGINAL_DATA" in capsys.readouterr().err
    cfg = REPO / "configs" / "models" / "custom_cnn.yaml"
    code = main(["train", "--config", str(cfg), "--set", f"data.manifest={tmp_path / 'none.csv'}"])
    assert code == 2
    assert main(["audit-paper", "--out", str(tmp_path / "audit")]) == 0
    assert (tmp_path / "audit" / "paper_discrepancies.csv").exists()
    assert main(["train", "--config", str(tmp_path / "nope.yaml")]) == 2


def test_cli_refuses_measured_status_on_synthetic(smoke, tmp_path):
    out = Path(smoke["runs"]["knn3"]).parents[2]
    cfg = REPO / "configs" / "models" / "knn3.yaml"
    code = main(["train", "--config", str(cfg), "--no-figures", "--set",
                 f"data.manifest={out / 'manifest.csv'}", f"data.root={out / 'fixture'}",
                 f"output_dir={tmp_path}"])
    assert code == 1


def test_cli_evaluate_and_infer(smoke, capsys):
    rd = smoke["runs"]["custom_cnn"]
    assert main(["evaluate", "--run", rd]) == 0
    img = next((Path(rd).parents[2] / "fixture" / "Healthy").glob("*.png"))
    capsys.readouterr()
    assert main(["infer", "--run", rd, str(img)]) == 0
    assert "SMOKE_SYNTHETIC" in capsys.readouterr().out
