"""Model registry: one place that says what each model ID is and where it comes from."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from torch import nn

from .backbones import build_classifier
from .custom_cnn import CustomCNN
from .hybrid import HybridNet
from .knn import KNNClassifier


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    kind: str  # torch | knn
    input_size: int
    primary: bool  # part of the paper's reported model set
    smoke: bool
    paper_reference: str
    description: str


SPECS: dict[str, ModelSpec] = {
    s.model_id: s
    for s in (
        ModelSpec("custom_cnn", "torch", 224, True, False, "p12 Step 1; Tables 5, 7",
                  "Proposed three-stage custom CNN"),
        ModelSpec("hybrid", "torch", 528, True, False, "p12-14, Fig. 8; Tables 5-9",
                  "EfficientNet-B7 + patch merging + W-MSA + SW-MSA + spatial LSTM"),
        ModelSpec("knn3", "knn", 128, True, False, "p15, Table 3, Fig. 11", "KNN, k=3"),
        ModelSpec("knn10", "knn", 128, True, False, "p15, Table 4, Fig. 11", "KNN, k=10"),
        ModelSpec("alexnet", "torch", 224, True, False, "Tables 5, 10", "ImageNet AlexNet"),
        ModelSpec("vgg16", "torch", 224, True, False, "Tables 5, 10", "ImageNet VGG16"),
        ModelSpec("vgg19", "torch", 224, True, False, "Tables 5, 10", "ImageNet VGG19"),
        ModelSpec("efficientnet_b7", "torch", 528, True, False, "Tables 5, 10",
                  "ImageNet EfficientNet-B7"),
        ModelSpec("resnet50", "torch", 224, False, False, "p18 prose only",
                  "SUPPLEMENTAL: mentioned in prose, absent from Tables 5 and 10"),
        ModelSpec("hybrid_smoke", "torch", 64, False, True, "none",
                  "SMOKE ONLY: hybrid head on a tiny CPU backbone; not a scientific model"),
    )
}
PRIMARY_MODELS = [k for k, s in SPECS.items() if s.primary]


def get_spec(model_id: str) -> ModelSpec:
    if model_id not in SPECS:
        raise KeyError(f"unknown model id '{model_id}'. Known: {sorted(SPECS)}")
    return SPECS[model_id]


def build_model(model_id: str, num_classes: int, pretrained: bool = True,
                params: dict[str, Any] | None = None, trainable: str = "all",
                color_space: str = "rgb") -> nn.Module | KNNClassifier:
    params = dict(params or {})
    spec = get_spec(model_id)
    if model_id == "custom_cnn":
        params.setdefault("input_size", spec.input_size)
        return CustomCNN(num_classes, **params)
    if model_id in ("knn3", "knn10"):
        return KNNClassifier(3 if model_id == "knn3" else 10, num_classes,
                             color_space=color_space, **params)
    if model_id == "hybrid":
        return HybridNet(num_classes, backbone="efficientnet_b7", pretrained=pretrained,
                         trainable_backbone=(trainable == "all"), **params)
    if model_id == "hybrid_smoke":
        defaults = dict(grid=8, embed_dim=32, heads=4, window=2, shift=1, lstm_hidden=16)
        defaults.update(params)
        return HybridNet(num_classes, backbone="smoke_tiny", pretrained=False, **defaults)
    return build_classifier(model_id, num_classes, pretrained=pretrained, trainable=trainable)
