"""Checkpoints: tensors only (``weights_only=True``), checksummed, with a JSON sidecar.

Loading never unpickles arbitrary Python objects, so a checkpoint from an
untrusted source cannot execute code. The SHA-256 of the file is checked
against the sidecar before the weights are applied.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ..reproducibility import sha256_file


class CheckpointError(RuntimeError):
    pass


def save_checkpoint(path: str | Path, model: nn.Module, metadata: dict[str, Any]) -> dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)
    meta = dict(metadata)
    meta["sha256"] = sha256_file(path)
    meta["file"] = path.name
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return meta


def read_checkpoint_metadata(path: str | Path) -> dict[str, Any]:
    side = Path(path).with_suffix(".json")
    if not side.is_file():
        raise CheckpointError(f"missing checkpoint sidecar {side.name}")
    return json.loads(side.read_text(encoding="utf-8"))


def load_checkpoint(path: str | Path, model: nn.Module, verify: bool = True,
                    map_location: str = "cpu") -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"checkpoint not found: {path}")
    meta = read_checkpoint_metadata(path) if verify else {}
    if verify and sha256_file(path) != meta.get("sha256"):
        raise CheckpointError("checkpoint SHA-256 does not match its sidecar")
    state = torch.load(path, map_location=map_location, weights_only=True)
    model.load_state_dict(state, strict=True)
    return meta
