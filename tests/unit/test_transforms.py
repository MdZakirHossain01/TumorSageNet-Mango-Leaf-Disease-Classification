import numpy as np
import pytest

from tumorsagenet.config import AugmentConfig
from tumorsagenet.data.transforms import (
    ImagePipeline,
    augment_rgb,
    fit_channel_stats,
    resize,
    resolve_normalization,
    to_color_space,
)

RED = np.full((2, 2, 3), (255, 0, 0), np.uint8)


def test_hsl_channel_order_on_pure_red():
    h, s, light = to_color_space(RED, "hsl")[0, 0]
    assert (h, s) == (0, 255)
    assert light in (127, 128)


def test_ycbcr_channel_order_on_pure_red():
    y, cb, cr = to_color_space(RED, "ycbcr")[0, 0].astype(int)
    assert abs(y - 76) <= 1 and abs(cb - 85) <= 1 and cr == 255


def test_rgb_is_identity_and_bad_input_rejected():
    assert to_color_space(RED, "rgb") is RED
    with pytest.raises(ValueError):
        to_color_space(RED.astype(np.float32), "lab")
    with pytest.raises(ValueError):
        to_color_space(RED, "cmyk")


@pytest.mark.parametrize("space", ["lab", "xyz"])
def test_other_spaces_keep_shape(space):
    assert to_color_space(RED, space).shape == RED.shape


def test_imagenet_stats_refused_for_non_rgb():
    with pytest.raises(ValueError):
        ImagePipeline(color_space="hsl", normalization="imagenet")


def test_resolve_normalization():
    assert resolve_normalization("auto", "rgb", True) == "imagenet"
    assert resolve_normalization("auto", "rgb", False) == "channel_stats"
    assert resolve_normalization("auto", "lab", True) == "channel_stats"
    assert resolve_normalization("unit", "lab", True) == "unit"


def test_pipeline_output_shape_and_unit_range():
    img = np.random.default_rng(0).integers(0, 256, (30, 40, 3), dtype=np.uint8)
    x = ImagePipeline(image_size=16, normalization="unit")(img)
    assert tuple(x.shape) == (3, 16, 16)
    assert float(x.min()) >= 0 and float(x.max()) <= 1


def test_augmentation_is_seeded_and_off_without_rng():
    img = np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    cfg = AugmentConfig()
    a = augment_rgb(img, cfg, np.random.default_rng(5))
    b = augment_rgb(img, cfg, np.random.default_rng(5))
    assert np.array_equal(a, b)
    pipe = ImagePipeline(image_size=32, normalization="unit", augment=cfg)
    assert np.array_equal(pipe.to_unit(img), pipe.to_unit(img))


def test_channel_stats_constant_image():
    img = np.full((8, 8, 3), 51, np.uint8)
    mean, std = fit_channel_stats([img, img], ImagePipeline(image_size=8, normalization="unit"))
    assert np.allclose(mean, 0.2, atol=1e-6)
    assert all(s > 0 for s in std)
    with pytest.raises(ValueError):
        fit_channel_stats([], ImagePipeline(image_size=8, normalization="unit"))


def test_resize_square():
    assert resize(np.zeros((10, 20, 3), np.uint8), 7).shape == (7, 7, 3)
