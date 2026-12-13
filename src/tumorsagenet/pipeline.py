"""End-to-end experiment runner: manifest -> train -> predict -> evaluate -> artifacts.

Status guards are enforced here, not in documentation:

* a synthetic fixture can only produce ``SMOKE_SYNTHETIC`` runs;
* ``MEASURED`` requires ``data.source_label == authorized_original``;
* an external dataset can only produce ``EXTERNAL_DATASET`` runs;
* smoke-only models (``hybrid_smoke``) cannot produce anything but smoke runs.

The test split is used once, after model selection on the validation split.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .config import ExperimentConfig, config_hash, dump_config, to_dict
from .data.datasets import SYNTHETIC_MARKER, ManifestDataset, load_rgb
from .data.manifest import (
    class_names_from_manifest,
    manifest_hash,
    read_manifest,
    validate_manifest,
)
from .data.split import verify_split
from .data.transforms import ImagePipeline, fit_channel_stats, resolve_normalization
from .evaluation.metrics import per_class_table, summarize
from .evaluation.roc import ovr_curves
from .evaluation.statistics import bootstrap_ci, wilson_interval
from .models.backbones import count_parameters, weights_metadata
from .models.knn import KNNClassifier
from .models.registry import build_model, get_spec
from .reproducibility import environment_info, git_sha, new_run_id, set_seed, sha256_file, utc_now
from .training.checkpoints import save_checkpoint
from .training.engine import fit, predict, resolve_device

log = logging.getLogger(__name__)

STATUS_NAMESPACE = {"MEASURED": "measured", "SMOKE_SYNTHETIC": "smoke", "EXTERNAL_DATASET": "external"}
GROUP_PRIORITY = ("leaf_id", "tree_id", "duplicate_group")


class StatusError(RuntimeError):
    """A run would be labelled with a status its data cannot support."""


def check_status(cfg: ExperimentConfig, root: Path) -> None:
    status, source = cfg.run_status, cfg.data.source_label
    synthetic = (root / SYNTHETIC_MARKER).exists() or source == "synthetic_fixture"
    if synthetic and status != "SMOKE_SYNTHETIC":
        raise StatusError("synthetic fixture data can only produce SMOKE_SYNTHETIC runs")
    if status == "MEASURED" and source != "authorized_original":
        raise StatusError("MEASURED requires data.source_label == 'authorized_original'")
    if source.startswith("external") and status != "EXTERNAL_DATASET":
        raise StatusError("external data can only produce EXTERNAL_DATASET runs")
    if status == "EXTERNAL_DATASET" and not source.startswith("external"):
        raise StatusError("EXTERNAL_DATASET requires data.source_label 'external:<name>'")
    if get_spec(cfg.model.name).smoke and status != "SMOKE_SYNTHETIC":
        raise StatusError(f"{cfg.model.name} is a smoke-only model")


def cluster_groups(df: pd.DataFrame) -> tuple[np.ndarray | None, str]:
    """Most specific non-empty grouping column, for the cluster bootstrap."""
    for col in GROUP_PRIORITY:
        if col in df and df[col].notna().any() and (df[col].astype(str) != "").any():
            vals = df[col].fillna("").astype(str)
            vals = np.where(vals == "", df["sample_id"].astype(str), vals)
            if len(np.unique(vals)) < len(vals):
                return vals, col
    return None, "none (images treated as independent)"


def load_split_frame(cfg: ExperimentConfig) -> tuple[pd.DataFrame, list[str], Path]:
    root = Path(cfg.data.root)
    df = read_manifest(cfg.data.manifest)
    class_names = list(cfg.data.class_names) or class_names_from_manifest(df)
    validate_manifest(df, class_names)
    if "split" not in df or df["split"].isna().any() or (df["split"] == "").any():
        raise ValueError("manifest has rows without a split; run `tumorsagenet split` first")
    verify_split(df)  # raises DataValidationError on any leakage
    return df, class_names, root


def _pipelines(cfg: ExperimentConfig, train_df: pd.DataFrame, root: Path) -> tuple[ImagePipeline, ImagePipeline, dict]:
    norm = resolve_normalization(cfg.data.normalization, cfg.data.color_space, cfg.model.pretrained)
    base = dict(image_size=cfg.data.image_size, color_space=cfg.data.color_space,
                interpolation=cfg.data.interpolation)
    info: dict[str, Any] = {"normalization": norm}
    if norm == "channel_stats":
        probe = ImagePipeline(normalization="unit", **base)
        mean, std = fit_channel_stats((load_rgb(root, p) for p in train_df.relative_path), probe)
        base.update(mean=mean, std=std)
        info.update(channel_mean=mean, channel_std=std, fitted_on="train split, no augmentation")
    train_pipe = ImagePipeline(normalization=norm, augment=cfg.data.augment, **base)
    eval_pipe = ImagePipeline(normalization=norm, augment=None, **base)
    return train_pipe, eval_pipe, info


def _loader(df, root, pipe, cfg, train):
    ds = ManifestDataset(df, root, pipe, train=train, seed=cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    return DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=train, generator=gen,
                      num_workers=cfg.train.num_workers, pin_memory=torch.cuda.is_available())


def _train_torch(cfg, model, splits, root, run_dir, save_ckpt):
    train_pipe, eval_pipe, norm_info = _pipelines(cfg, splits["train"], root)
    device = resolve_device(cfg.train.device)
    tl = _loader(splits["train"], root, train_pipe, cfg, True)
    vl = _loader(splits["val"], root, eval_pipe, cfg, False)
    result = fit(model, tl, vl, cfg.train, device)
    pd.DataFrame(result.history).to_csv(run_dir / "history.csv", index=False)
    preds = {}
    for name in ("val", "test"):
        idx, y, probs = predict(model, _loader(splits[name], root, eval_pipe, cfg, False), device,
                                amp=cfg.train.amp)
        preds[name] = (splits[name].iloc[idx].reset_index(drop=True), y, probs)
    ckpt = None
    if save_ckpt:
        ckpt = save_checkpoint(run_dir / "checkpoint.pt", model,
                               {"model": cfg.model.name, "config_hash": config_hash(cfg),
                                "best_epoch": result.best_epoch, "run_status": cfg.run_status})
    training = {"best_epoch": result.best_epoch, "best_val_loss": result.best_val_loss,
                "stopped_early": result.stopped_early, "epochs_run": len(result.history),
                "effective_batch_size": result.effective_batch_size, "seconds": result.seconds,
                "device": str(device), "amp": bool(cfg.train.amp and device.type == "cuda"),
                **norm_info, "checkpoint": ckpt}
    return preds, training


def _train_knn(cfg, model: KNNClassifier, splits, root):
    def images(df):
        return (load_rgb(root, p) for p in df.relative_path)
    model.fit(images(splits["train"]), splits["train"].class_id.to_numpy())
    preds = {}
    for name in ("val", "test"):
        df = splits[name].reset_index(drop=True)
        preds[name] = (df, df.class_id.to_numpy(), model.predict_proba(images(df)))
    return preds, {"feature": model.feature, "k": model.k, "color_space": model.color_space,
                   "fit_on": "train split only"}


def prediction_frame(df: pd.DataFrame, y: np.ndarray, probs: np.ndarray,
                     class_names: list[str]) -> pd.DataFrame:
    pred = probs.argmax(1)
    out = pd.DataFrame({"sample_id": df.sample_id.values, "split": df.split.values,
                        "true_id": y.astype(int), "true_label": [class_names[i] for i in y],
                        "pred_id": pred.astype(int), "pred_label": [class_names[i] for i in pred]})
    for k, name in enumerate(class_names):
        out[f"prob_{name}"] = probs[:, k]
    return out


def confidence_table(y: np.ndarray, probs: np.ndarray, groups: np.ndarray | None,
                     n_resamples: int, seed: int) -> pd.DataFrame:
    pred = probs.argmax(1)
    correct = (pred == y)
    rows = []
    lo, hi = wilson_interval(int(correct.sum()), len(y))
    rows.append({"metric": "accuracy", "estimate": float(correct.mean()), "lower": lo, "upper": hi,
                 "method": "Wilson score (treats images as independent)", "n": len(y)})

    def macro_f1(idx):
        from sklearn.metrics import f1_score
        return f1_score(y[idx], pred[idx], labels=list(range(probs.shape[1])), average="macro",
                        zero_division=0)

    def acc(idx):
        return float(correct[idx].mean())

    def macro_auc(idx):
        from sklearn.metrics import roc_auc_score
        yy = y[idx]
        if len(np.unique(yy)) < probs.shape[1]:
            return float("nan")
        return roc_auc_score(yy, probs[idx], multi_class="ovr", average="macro",
                             labels=list(range(probs.shape[1])))

    method = "cluster bootstrap (percentile)" if groups is not None else "percentile bootstrap"
    for name, fn in (("accuracy", acc), ("macro_f1", macro_f1), ("macro_auc_ovr", macro_auc)):
        r = bootstrap_ci(fn, len(y), n_resamples=n_resamples, seed=seed, groups=groups,
                         strata=None if groups is not None else y)
        rows.append({"metric": name, "estimate": r["estimate"], "lower": r["lower"],
                     "upper": r["upper"], "method": f"{method}, {r['n_valid']} valid resamples",
                     "n": len(y)})
    return pd.DataFrame(rows)


def write_evaluation(run_dir: Path, preds: dict, class_names: list[str], cfg: ExperimentConfig,
                     groups_by_split: dict) -> dict:
    out: dict[str, Any] = {}
    for name, (df, y, probs) in preds.items():
        frame = prediction_frame(df, y, probs, class_names)
        suffix = "" if name == "test" else f"_{name}"
        frame.to_csv(run_dir / f"predictions{suffix}.csv", index=False)
        out[name] = summarize(y, probs, class_names)
    df, y, probs = preds["test"]
    cm = np.asarray(out["test"]["confusion_matrix"])
    per_class_table(cm, class_names).to_csv(run_dir / "per_class.csv", index=False)
    curves = ovr_curves(y, probs, class_names)
    curves["roc_points"].to_csv(run_dir / "roc_points.csv", index=False)
    curves["pr_points"].to_csv(run_dir / "pr_points.csv", index=False)
    groups, gcol = groups_by_split["test"]
    ci = confidence_table(y, probs, groups, cfg.bootstrap_resamples, cfg.seed)
    ci["grouping"] = gcol
    ci.to_csv(run_dir / "confidence_intervals.csv", index=False)
    metrics = {"run_status": cfg.run_status, "model": cfg.model.name, "class_names": class_names,
               "test": out["test"], "val": out["val"], "bootstrap_grouping": gcol}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def model_summary(model, cfg: ExperimentConfig) -> dict:
    spec = get_spec(cfg.model.name)
    summary: dict[str, Any] = {"model": cfg.model.name, "kind": spec.kind,
                               "paper_reference": spec.paper_reference,
                               "description": spec.description, "input_size": cfg.data.image_size,
                               "spec_input_size": spec.input_size}
    if isinstance(model, torch.nn.Module):
        summary["parameters"] = count_parameters(model)
        summary["last_shapes"] = {k: list(v) for k, v in getattr(model, "last_shapes", {}).items()}
        summary["hybrid_config"] = getattr(model, "config", None)
        if cfg.model.name in ("alexnet", "vgg16", "vgg19", "efficientnet_b7", "resnet50"):
            summary["weights"] = weights_metadata(cfg.model.name, cfg.model.pretrained)
        if cfg.model.name == "hybrid":
            summary["weights"] = weights_metadata("efficientnet_b7", cfg.model.pretrained)
    return summary


def run_experiment(cfg: ExperimentConfig, run_dir: str | Path | None = None,
                   save_ckpt: bool = True) -> Path:
    df, class_names, root = load_split_frame(cfg)
    check_status(cfg, root)
    set_seed(cfg.seed)
    spec = get_spec(cfg.model.name)
    if cfg.data.image_size != spec.input_size:
        log.warning("image_size %d differs from %s default %d", cfg.data.image_size, spec.model_id,
                    spec.input_size)
    run_id = new_run_id(cfg.model.name, cfg.seed)
    rd = Path(run_dir) if run_dir else Path(cfg.output_dir) / STATUS_NAMESPACE[cfg.run_status] / run_id
    rd.mkdir(parents=True, exist_ok=True)
    started = utc_now()
    splits = {s: df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    for s, part in splits.items():
        if part.empty:
            raise ValueError(f"split '{s}' is empty")
    model = build_model(cfg.model.name, len(class_names), pretrained=cfg.model.pretrained,
                        params=cfg.model.params, trainable=cfg.train.trainable,
                        color_space=cfg.data.color_space)
    if spec.kind == "knn":
        preds, training = _train_knn(cfg, model, splits, root)
    else:
        preds, training = _train_torch(cfg, model, splits, root, rd, save_ckpt)
    groups = {s: cluster_groups(preds[s][0]) for s in ("val", "test")}
    metrics = write_evaluation(rd, preds, class_names, cfg, groups)
    dump_config(cfg, rd / "config.yaml")
    mhash = manifest_hash(df)
    (rd / "split_manifest_hash").write_text(mhash + "\n", encoding="utf-8")
    (rd / "model_summary.json").write_text(json.dumps(model_summary(model, cfg), indent=2,
                                                      default=str), encoding="utf-8")
    from .reporting.provenance import claims_vs_measured
    claims_vs_measured(cfg.model.name, metrics, cfg.run_status).to_csv(
        rd / "paper_discrepancies.csv", index=False)
    meta = {"run_id": rd.name, "run_status": cfg.run_status, "model": cfg.model.name,
            "seed": cfg.seed, "protocol": cfg.protocol, "config_hash": config_hash(cfg),
            "split_manifest_hash": mhash, "manifest_path": str(cfg.data.manifest),
            "manifest_sha256": sha256_file(cfg.data.manifest), "data_source": cfg.data.source_label,
            "class_names": class_names, "split_sizes": {s: len(p) for s, p in splits.items()},
            "started_utc": started, "finished_utc": utc_now(), "git_sha": git_sha(),
            "training": training, "environment": environment_info(), "config": to_dict(cfg)}
    (rd / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log.info("run written to %s (test accuracy %.4f, status %s)", rd, metrics["test"]["accuracy"],
             cfg.run_status)
    return rd
