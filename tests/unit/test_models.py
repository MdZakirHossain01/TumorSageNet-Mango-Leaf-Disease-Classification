import numpy as np
import pytest
import torch

from tumorsagenet.models.custom_cnn import CustomCNN
from tumorsagenet.models.hybrid import MODES, HybridNet
from tumorsagenet.models.knn import KNNClassifier
from tumorsagenet.models.patch_merge import PatchMerging
from tumorsagenet.models.registry import PRIMARY_MODELS, SPECS, build_model, get_spec
from tumorsagenet.models.window_attention import (
    MASK_VALUE,
    SwinBlock,
    WindowAttention,
    shifted_window_mask,
    window_partition,
    window_reverse,
)


def test_window_partition_roundtrip():
    x = torch.randn(2, 8, 8, 5)
    w = window_partition(x, 4)
    assert w.shape == (8, 16, 5)
    assert torch.equal(window_reverse(w, 4, 8, 8), x)
    with pytest.raises(ValueError):
        window_partition(torch.randn(1, 6, 6, 2), 4)


def test_first_window_holds_top_left_tokens_row_major():
    x = torch.arange(16.0).view(1, 4, 4, 1)
    w = window_partition(x, 2)
    assert w[0, :, 0].tolist() == [0.0, 1.0, 4.0, 5.0]


def test_shift_mask_blocks_cross_region_pairs():
    m = shifted_window_mask(8, 8, 4, 2)
    assert m.shape == (4, 16, 16)
    assert torch.all(m[0] == 0)  # top-left window holds a single region
    assert (m[-1] == MASK_VALUE).any()  # bottom-right window mixes wrapped regions
    assert torch.all(torch.diagonal(m, dim1=1, dim2=2) == 0)


def test_masked_attention_weight_is_negligible():
    attn = WindowAttention(8, 4, 2)
    x = torch.randn(4, 16, 8)
    m = shifted_window_mask(8, 8, 4, 2)
    attn(x, m)
    a = attn.last_attention
    assert torch.allclose(a.sum(-1), torch.ones_like(a.sum(-1)), atol=1e-5)
    blocked = (m[-1] != 0)
    assert float(a[-1][:, blocked].max()) < 1e-20


def test_swin_block_shape_and_shift_validation():
    blk = SwinBlock(16, 4, 4, shift=2)
    assert blk(torch.randn(2, 8, 8, 16)).shape == (2, 8, 8, 16)
    with pytest.raises(ValueError):
        SwinBlock(16, 4, 4, shift=4)


def test_patch_merging_halves_grid_and_pads_odd():
    pm = PatchMerging(10, 6)
    assert pm(torch.randn(2, 8, 8, 10)).shape == (2, 4, 4, 6)
    assert pm(torch.randn(1, 7, 7, 10)).shape == (1, 4, 4, 6)


def test_custom_cnn_shapes():
    m = CustomCNN(8, input_size=64)
    assert m(torch.randn(2, 3, 64, 64)).shape == (2, 8)
    assert m.forward_features(torch.randn(1, 3, 64, 64)).shape == (1, m.embedding_dim)


@pytest.mark.parametrize("mode", MODES)
def test_hybrid_smoke_modes(mode):
    m = HybridNet(8, backbone="smoke_tiny", pretrained=False, grid=8, embed_dim=32, heads=4,
                  window=2, shift=1, lstm_hidden=16, mode=mode)
    out = m(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 8)
    if mode != "backbone_only":
        assert m.last_shapes["token_sequence"] == (2, 16, 32)
    assert ("lstm_output" in m.last_shapes) == (mode in ("full", "lstm_no_attention"))


def test_hybrid_invalid_arguments():
    with pytest.raises(ValueError):
        HybridNet(8, backbone="smoke_tiny", mode="nope")
    with pytest.raises(ValueError):
        HybridNet(8, backbone="smoke_tiny", grid=10, window=4)
    with pytest.raises(ValueError):
        HybridNet(8, backbone="unknown")


def test_hybrid_align_none_rejects_mismatched_grid():
    m = HybridNet(4, backbone="smoke_tiny", grid=4, embed_dim=16, heads=2, window=2, shift=1,
                  lstm_hidden=8, align="none")
    with pytest.raises(ValueError):
        m(torch.randn(1, 3, 64, 64))


@pytest.mark.slow
def test_hybrid_efficientnet_b7_at_528_aligns_17_to_16():
    torch.manual_seed(0)
    m = HybridNet(8, backbone="efficientnet_b7", pretrained=False)
    x = torch.randn(1, 3, 528, 528)
    out = m(x)
    out.sum().backward()
    s = m.last_shapes
    assert s["backbone_features"] == (1, 2560, 17, 17)
    assert s["aligned_grid"] == (1, 2560, 16, 16)
    assert s["patch_merged"] == (1, 8, 8, 256)
    assert s["token_sequence"] == (1, 64, 256)
    assert out.shape == (1, 8)


def test_knn_probabilities_cover_absent_classes():
    rng = np.random.default_rng(0)
    imgs = [rng.integers(0, 256, (20, 20, 3), dtype=np.uint8) for _ in range(6)]
    knn = KNNClassifier(3, num_classes=4).fit(imgs, np.array([0, 0, 0, 1, 1, 1]))
    p = knn.predict_proba(imgs[:2])
    assert p.shape == (2, 4) and np.allclose(p.sum(1), 1) and np.all(p[:, 2:] == 0)
    with pytest.raises(ValueError):
        KNNClassifier(10, 2).fit(imgs, np.array([0, 1] * 3))
    with pytest.raises(ValueError):
        KNNClassifier(3, 2, feature="sift")


def test_registry():
    assert set(PRIMARY_MODELS) == {"custom_cnn", "hybrid", "knn3", "knn10", "alexnet", "vgg16",
                                   "vgg19", "efficientnet_b7"}
    assert get_spec("hybrid").input_size == 528
    assert SPECS["hybrid_smoke"].smoke and not SPECS["hybrid_smoke"].primary
    with pytest.raises(KeyError):
        get_spec("resnet18")
    assert isinstance(build_model("knn10", 8), KNNClassifier)


@pytest.mark.parametrize("name", ["alexnet", "vgg16"])
def test_torchvision_heads_replaced_without_download(name):
    m = build_model(name, 8, pretrained=False)
    assert m(torch.randn(1, 3, 224, 224)).shape == (1, 8)
    assert m.gradcam_target is not None
