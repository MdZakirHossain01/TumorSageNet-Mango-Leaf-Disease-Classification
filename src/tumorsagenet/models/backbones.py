"""ImageNet baselines from torchvision with pinned weight identifiers.

There is no silent random-weight fallback: ``pretrained=True`` either loads the
named torchvision weights or raises. ``pretrained=False`` must be requested
explicitly and is recorded in the run metadata.
"""

from __future__ import annotations

from typing import Any

import torchvision.models as tvm
from torch import nn

WEIGHT_IDS: dict[str, tuple[str, str]] = {
    "alexnet": ("AlexNet_Weights", "IMAGENET1K_V1"),
    "vgg16": ("VGG16_Weights", "IMAGENET1K_V1"),
    "vgg19": ("VGG19_Weights", "IMAGENET1K_V1"),
    "efficientnet_b7": ("EfficientNet_B7_Weights", "IMAGENET1K_V1"),
    "resnet50": ("ResNet50_Weights", "IMAGENET1K_V2"),
}


def get_weights(name: str, pretrained: bool) -> Any:
    if not pretrained:
        return None
    enum_name, member = WEIGHT_IDS[name]
    return getattr(getattr(tvm, enum_name), member)


def weights_metadata(name: str, pretrained: bool) -> dict[str, Any]:
    w = get_weights(name, pretrained)
    if w is None:
        return {"weights": None, "pretrained": False}
    tf = w.transforms()
    return {
        "weights": f"{WEIGHT_IDS[name][0]}.{WEIGHT_IDS[name][1]}",
        "url": w.url,
        "pretrained": True,
        "native_resize": list(getattr(tf, "resize_size", [])),
        "native_crop": list(getattr(tf, "crop_size", [])),
        "mean": list(getattr(tf, "mean", [])),
        "std": list(getattr(tf, "std", [])),
    }


def _no_inplace(model: nn.Module) -> nn.Module:
    # In-place activations break Grad-CAM gradient hooks on the activation tensor.
    for m in model.modules():
        if isinstance(m, (nn.ReLU, nn.SiLU)) and getattr(m, "inplace", False):
            m.inplace = False
    return model


def build_classifier(
    name: str, num_classes: int, pretrained: bool = True, trainable: str = "all"
) -> nn.Module:
    if name not in WEIGHT_IDS:
        raise KeyError(f"unknown baseline {name}")
    model = getattr(tvm, name)(weights=get_weights(name, pretrained))
    if name in ("alexnet", "vgg16", "vgg19"):
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
        head: nn.Module = model.classifier[6]
        model.gradcam_target = [m for m in model.features if isinstance(m, nn.ReLU)][-1]
    elif name == "efficientnet_b7":
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        head = model.classifier[1]
        model.gradcam_target = model.features[-1]
    else:  # resnet50, supplemental only
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        head = model.fc
        model.gradcam_target = model.layer4
    _no_inplace(model)
    set_trainable(model, head, trainable)
    return model


def set_trainable(model: nn.Module, head: nn.Module, trainable: str) -> None:
    if trainable == "all":
        for p in model.parameters():
            p.requires_grad = True
        return
    if trainable != "head":
        raise ValueError("trainable must be 'all' or 'head'")
    for p in model.parameters():
        p.requires_grad = False
    for p in head.parameters():
        p.requires_grad = True


def efficientnet_b7_features(pretrained: bool = True) -> tuple[nn.Module, int]:
    model = tvm.efficientnet_b7(weights=get_weights("efficientnet_b7", pretrained))
    _no_inplace(model)
    return model.features, 2560


class TinySmokeBackbone(nn.Module):
    """CPU-sized stand-in used ONLY by smoke tests (registry id ``hybrid_smoke``)."""

    def __init__(self, out_channels: int = 32) -> None:
        super().__init__()
        def block(i: int, o: int) -> list[nn.Module]:
            return [nn.Conv2d(i, o, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(o), nn.SiLU()]
        self.body = nn.Sequential(*block(3, 16), *block(16, 24), *block(24, out_channels))

    def forward(self, x):  # type: ignore[override]
        return self.body(x)

    def __getitem__(self, idx: int) -> nn.Module:
        return self.body[idx]


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
