"""Typed experiment configuration.

Every field carries a provenance tag in ``docs/EXPERIMENT_PROTOCOL.md``:
``paper_specified`` (stated in the article), ``reproduction_assumption``
(chosen here because the article is silent) or ``extension``.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised for invalid or inconsistent configuration."""


@dataclass
class AugmentConfig:
    enabled: bool = True  # paper_specified (p6-7)
    hflip_p: float = 0.5  # probability: reproduction_assumption
    vflip_p: float = 0.5
    rotation_deg: float = 25.0  # paper_specified: -25..+25
    zoom: float = 0.2  # paper_specified: up to 20%
    contrast: float = 0.2  # paper mentions contrast variation; range is an assumption
    border_mode: str = "constant"  # constant | reflect


@dataclass
class DataConfig:
    root: str = "data/raw"
    manifest: str = "data/manifest.csv"
    class_names: list[str] = field(default_factory=list)  # empty = take from manifest
    image_size: int = 224  # paper_specified (224; 528 for EfficientNet-B7)
    color_space: str = "rgb"  # rgb | hsl | lab | xyz | ycbcr
    normalization: str = "auto"  # auto | imagenet | channel_stats | unit
    interpolation: str = "area"  # area | linear | cubic
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    source_label: str = "authorized_original"  # or external:<name> | synthetic_fixture


@dataclass
class SplitConfig:
    train: float = 0.70  # paper_specified p6/p17 (the p11 algorithm says 75/25)
    val: float = 0.20
    test: float = 0.10
    seed: int = 42
    group_keys: list[str] = field(
        default_factory=lambda: ["tree_id", "leaf_id", "session_id", "duplicate_group"]
    )


@dataclass
class TrainConfig:
    epochs: int = 50  # paper_specified (Table 10)
    batch_size: int = 32  # paper_specified
    lr: float = 1e-3  # paper_specified
    optimizer: str = "adam"  # paper_specified
    weight_decay: float = 0.0  # reproduction_assumption
    patience: int = 10  # reproduction_assumption (early stopping on val loss is specified)
    min_delta: float = 0.0
    trainable: str = "all"  # all | head  (fine-tuning depth unknown)
    grad_accum: int = 1
    amp: bool = True  # only active on CUDA
    num_workers: int = 0
    device: str = "auto"
    max_train_batches: int | None = None  # smoke only


@dataclass
class ModelConfig:
    name: str = "custom_cnn"
    pretrained: bool = True
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentConfig:
    protocol: str = "main"
    seed: int = 42
    run_status: str = "MEASURED"  # MEASURED | SMOKE_SYNTHETIC | EXTERNAL_DATASET
    output_dir: str = "reports/runs"
    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    bootstrap_resamples: int = 2000


VALID_COLOR_SPACES = ("rgb", "hsl", "lab", "xyz", "ycbcr")
VALID_STATUSES = ("MEASURED", "SMOKE_SYNTHETIC", "EXTERNAL_DATASET")


def _from_dict(cls: type, data: dict[str, Any]) -> Any:
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ConfigError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    defaults = cls()
    for name, value in data.items():
        current = getattr(defaults, name)
        if is_dataclass(current) and isinstance(value, dict):
            kwargs[name] = _from_dict(type(current), value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def validate(cfg: ExperimentConfig) -> ExperimentConfig:
    s = cfg.split
    if min(s.train, s.val, s.test) <= 0 or abs(s.train + s.val + s.test - 1.0) > 1e-6:
        raise ConfigError("split fractions must be positive and sum to 1")
    if cfg.data.color_space not in VALID_COLOR_SPACES:
        raise ConfigError(f"color_space must be one of {VALID_COLOR_SPACES}")
    if cfg.run_status not in VALID_STATUSES:
        raise ConfigError(f"run_status must be one of {VALID_STATUSES}")
    if cfg.train.epochs < 1 or cfg.train.batch_size < 1 or cfg.train.lr <= 0:
        raise ConfigError("epochs, batch_size and lr must be positive")
    if cfg.train.trainable not in ("all", "head"):
        raise ConfigError("train.trainable must be 'all' or 'head'")
    if cfg.data.image_size < 16:
        raise ConfigError("image_size must be >= 16")
    return cfg


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> ExperimentConfig:
    """Load a YAML config. ``base:`` keys are resolved relative to the file."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Config root must be a mapping: {path}")
    base_ref = raw.pop("base", None)
    if base_ref:
        base_cfg = load_config(path.parent / base_ref)
        raw = _deep_merge(asdict(base_cfg), raw)
    if overrides:
        raw = _deep_merge(raw, overrides)
    return validate(_from_dict(ExperimentConfig, raw))


def to_dict(cfg: ExperimentConfig) -> dict[str, Any]:
    return asdict(cfg)


def config_hash(cfg: ExperimentConfig) -> str:
    payload = json.dumps(to_dict(cfg), sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def dump_config(cfg: ExperimentConfig, path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(to_dict(cfg), sort_keys=False), encoding="utf-8")
