from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from tumorsagenet.config import ConfigError, ExperimentConfig, config_hash, load_config
from tumorsagenet.explainability.gradcam import (
    grad_cam,
    overlay,
    randomization_check,
    select_samples,
)
from tumorsagenet.models.custom_cnn import CustomCNN
from tumorsagenet.pipeline import StatusError, check_status
from tumorsagenet.reporting.provenance import claims_vs_measured
from tumorsagenet.reporting.tables import latex_escape, to_latex, to_markdown
from tumorsagenet.reproducibility import new_run_id, sha256_bytes
from tumorsagenet.training.checkpoints import CheckpointError, load_checkpoint, save_checkpoint
from tumorsagenet.training.engine import EarlyStopping
from tumorsagenet.training.optimizers import build_optimizer

REPO = Path(__file__).resolve().parents[2]


def test_every_shipped_config_loads():
    for p in list((REPO / "configs" / "models").glob("*.yaml")) + [REPO / "configs/experiments/smoke.yaml",
                                                                   REPO / "configs/external_dataset.example.yaml"]:
        cfg = load_config(p)
        assert isinstance(cfg, ExperimentConfig)
    assert load_config(REPO / "configs/models/hybrid.yaml").data.image_size == 528


def test_config_overrides_and_errors(tmp_path):
    cfg = load_config(REPO / "configs/models/custom_cnn.yaml", {"train": {"epochs": 3}})
    assert cfg.train.epochs == 3
    assert config_hash(cfg) != config_hash(load_config(REPO / "configs/models/custom_cnn.yaml"))
    bad = tmp_path / "bad.yaml"
    bad.write_text("trian: {epochs: 3}\n")
    with pytest.raises(ConfigError):
        load_config(bad)
    with pytest.raises(ConfigError):
        load_config(REPO / "configs/base.yaml", {"data": {"color_space": "cmyk"}})
    with pytest.raises(ConfigError):
        load_config(tmp_path / "missing.yaml")


def test_checkpoint_roundtrip_and_tamper(tmp_path):
    m = CustomCNN(3, input_size=32)
    meta = save_checkpoint(tmp_path / "c.pt", m, {"model": "custom_cnn"})
    m2 = CustomCNN(3, input_size=32)
    load_checkpoint(tmp_path / "c.pt", m2)
    for a, b in zip(m.state_dict().values(), m2.state_dict().values(), strict=True):
        assert torch.equal(a, b)
    assert len(meta["sha256"]) == 64
    with open(tmp_path / "c.pt", "ab") as fh:
        fh.write(b"x")
    with pytest.raises(CheckpointError):
        load_checkpoint(tmp_path / "c.pt", m2)


def test_early_stopping():
    es = EarlyStopping(patience=2)
    assert not es.step(1.0, 1) and not es.step(1.1, 2) and es.step(1.2, 3)
    assert es.best_epoch == 1
    with pytest.raises(FloatingPointError):
        EarlyStopping().step(float("nan"), 1)


@pytest.mark.parametrize("name", ["sgd", "rmsprop", "adam", "nadam"])
def test_optimizers(name):
    assert build_optimizer(name, [torch.nn.Parameter(torch.zeros(2))], 1e-3) is not None


def test_latex_escaping():
    assert latex_escape("a_b & 50% #1") == r"a\_b \& 50\% \#1"
    assert latex_escape("×") == r"$\times$"
    df = pd.DataFrame({"model": ["x_y"], "acc": [0.5], "n": [None]})
    tex = to_latex(df, "Cap_1", "tab:x")
    assert r"\toprule" in tex and r"x\_y" in tex and "0.5000" in tex and "--" in tex
    assert "| x_y |" in to_markdown(df)


def test_status_guards(tmp_path):
    cfg = ExperimentConfig()
    check_status(cfg, tmp_path)  # MEASURED + authorized_original is allowed
    (tmp_path / "SYNTHETIC_FIXTURE_NOT_REAL_DATA.txt").write_text("x")
    with pytest.raises(StatusError):
        check_status(cfg, tmp_path)
    cfg2 = ExperimentConfig()
    cfg2.data.source_label = "external:MangoLeafBD"
    with pytest.raises(StatusError):
        check_status(cfg2, tmp_path.parent)
    cfg3 = ExperimentConfig()
    cfg3.model.name = "hybrid_smoke"
    with pytest.raises(StatusError):
        check_status(cfg3, tmp_path.parent)
    cfg4 = ExperimentConfig(run_status="EXTERNAL_DATASET")
    with pytest.raises(StatusError):
        check_status(cfg4, tmp_path.parent)


def test_claims_vs_measured_never_compares_smoke():
    m = {"test": {"accuracy": 0.5, "n": 16}}
    t = claims_vs_measured("custom_cnn", m, "SMOKE_SYNTHETIC")
    assert not t.comparable.any() and t.difference_pp.isna().all()
    t = claims_vs_measured("custom_cnn", m, "MEASURED")
    assert t.comparable.all() and (t.difference_pp < 0).all()
    assert claims_vs_measured("resnet50", m, "MEASURED").published_source.tolist() == ["none"]


def test_gradcam_range_degenerate_and_sanity():
    torch.manual_seed(0)
    m = CustomCNN(3, input_size=32)
    x = torch.randn(2, 3, 32, 32)
    r = grad_cam(m, x)
    assert r.cams.shape == (2, 32, 32) and r.cams.min() >= 0 and r.cams.max() <= 1
    z = CustomCNN(3, input_size=32)
    for p in z.parameters():
        torch.nn.init.zeros_(p)
    assert grad_cam(z, x).degenerate.all()
    chk = randomization_check(m, x)
    assert len(chk["spearman_per_sample"]) == 2
    ov = overlay(np.zeros((10, 12, 3), np.uint8), r.cams[0])
    assert ov.shape == (10, 12, 3) and ov.dtype == np.uint8


def test_gradcam_sample_selection():
    df = pd.DataFrame({"true_id": [0, 0, 1, 1], "pred_id": [0, 0, 1, 0],
                       "prob_a": [0.9, 0.6, 0.2, 0.7], "prob_b": [0.1, 0.4, 0.8, 0.3]})
    assert select_samples(df) == [0, 2, 3]


def test_run_ids_and_hashes():
    assert new_run_id("hybrid", 42).startswith("hybrid-s42-")
    assert sha256_bytes(b"") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def test_architecture_diagrams_from_traced_shapes(tmp_path):
    from tumorsagenet.models.hybrid import HybridNet
    from tumorsagenet.visualization.architecture import (
        hybrid_diagram,
        sequential_diagram,
        shapes_markdown,
        trace_hybrid,
        trace_sequential,
    )

    hyb = HybridNet(4, backbone="smoke_tiny", pretrained=False, grid=8, embed_dim=32, heads=4,
                    window=2, shift=1, lstm_hidden=16)
    shapes = trace_hybrid(hyb, 64)
    assert shapes["token_sequence"][1] == 16 and shapes["logits"] == (1, 4)
    files = hybrid_diagram(shapes, tmp_path)
    assert {p.suffix for p in files} == {".png", ".svg"} and all(p.stat().st_size > 0 for p in files)

    seq = trace_sequential(CustomCNN(3, input_size=32), 32)
    assert seq[0] == ("input", (1, 3, 32, 32)) and seq[-1] == ("logits", (1, 3))
    assert all(p.exists() for p in sequential_diagram(seq, tmp_path))
    md = shapes_markdown(shapes)
    assert "| token_sequence |" in md
