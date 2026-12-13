"""Command-line interface: ``tumorsagenet <command> ...`` or ``python -m tumorsagenet``.

Exit codes: 0 success, 1 a check failed (leakage, verification, status guard),
2 usage or missing input (including missing original data).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger("tumorsagenet")
BLOCKED = "BLOCKED_NO_ORIGINAL_DATA"


def _set(pairs: list[str]) -> dict[str, Any]:
    """``a.b=c`` pairs -> nested dict; values parsed as YAML scalars."""
    out: dict[str, Any] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--set expects key=value, got '{pair}'")
        key, value = pair.split("=", 1)
        node = out
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(value)
    return out


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


# ----------------------------------------------------------------------------- commands

def cmd_manifest(a) -> int:
    from .data.duplicates import duplicate_summary, find_duplicate_groups
    from .data.manifest import (
        ACQUISITION_CLASSES_6,
        REFERENCE_CLASSES_8,
        build_manifest,
        write_manifest,
    )
    root = Path(a.root)
    if not root.is_dir():
        print(f"{BLOCKED}: data root '{root}' does not exist. See docs/DATASET.md.", file=sys.stderr)
        return 2
    classes = {"8": REFERENCE_CLASSES_8, "6": ACQUISITION_CLASSES_6, "auto": None}[a.classes]
    df, rejected = build_manifest(root, classes, a.source, skip_invalid=a.skip_invalid)
    if not a.no_duplicates:
        df, pairs = find_duplicate_groups(df, root, threshold=a.hash_threshold)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        pairs.to_csv(Path(a.out).with_name("duplicate_pairs.csv"), index=False)
        log.info("duplicates: %s", duplicate_summary(df))
    write_manifest(df, a.out)
    _print({"manifest": a.out, "images": len(df), "rejected": rejected,
            "classes": sorted(df.label.unique())})
    return 0


def cmd_split(a) -> int:
    from .data.manifest import read_manifest, write_manifest
    from .data.split import grouped_stratified_split, split_summary, verify_split
    df = read_manifest(a.manifest)
    fr = tuple(float(x) for x in a.fractions.split(","))
    out = grouped_stratified_split(df, fr, a.seed, a.group_keys.split(","))
    report = verify_split(out, a.group_keys.split(","))
    write_manifest(out, a.out or a.manifest)
    summary = split_summary(out)
    summary.to_csv(Path(a.out or a.manifest).with_name("split_summary.csv"))
    print(summary.to_string())
    _print(report)
    return 0


def cmd_audit_data(a) -> int:
    from PIL import Image

    from .data.manifest import class_counts, read_manifest, safe_join
    from .data.split import verify_split
    df = read_manifest(a.manifest)
    root = Path(a.root)
    exif = gps = 0
    for rel in df.relative_path:
        with Image.open(safe_join(root, rel)) as im:
            ex = im.getexif()
            exif += bool(ex)
            gps += 34853 in ex
    report = {"images": len(df), "class_counts": class_counts(df).to_dict(orient="records"),
              "width": df.width.describe().to_dict(), "height": df.height.describe().to_dict(),
              "with_exif": exif, "with_gps_exif": gps,
              "duplicate_groups_with_more_than_one_image":
                  int((df.groupby("duplicate_group").size() > 1).sum()) if "duplicate_group" in df else None}
    if "split" in df and df.split.notna().all() and (df.split != "").all():
        report["split_check"] = verify_split(df)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    _print(report)
    if gps:
        print(f"WARNING: {gps} image(s) carry GPS EXIF. Strip before any redistribution.", file=sys.stderr)
    return 0


def _load_cfg(a):
    from .config import load_config
    return load_config(a.config, _set(a.set))


def cmd_train(a) -> int:
    from .pipeline import run_experiment
    cfg = _load_cfg(a)
    if not Path(cfg.data.manifest).exists():
        print(f"{BLOCKED}: manifest '{cfg.data.manifest}' not found. The original images are "
              "available only on request from the corresponding author (docs/DATASET.md).",
              file=sys.stderr)
        return 2
    rd = run_experiment(cfg, run_dir=a.run_dir, save_ckpt=not a.no_checkpoint)
    if not a.no_figures:
        from .reporting.report import run_figures
        run_figures(rd)
    print(rd)
    return 0


def cmd_evaluate(a) -> int:
    from .reporting.provenance import verify_run
    from .reporting.report import run_figures
    report = verify_run(a.run)
    if report["ok"]:
        run_figures(a.run)
    _print(report)
    return 0 if report["ok"] else 1


def cmd_compare(a) -> int:
    from .evaluation.compare import compare_runs, write_comparison
    res = compare_runs(a.runs, n_resamples=a.resamples)
    paths = write_comparison(res, a.out)
    print(res["pairwise"].to_string(index=False))
    _print({k: str(v) for k, v in paths.items()} | {"cochran_q": res["cochran_q"]})
    return 0


def _restore(run: Path):
    import torch

    from .config import load_config
    from .models.registry import build_model
    from .training.checkpoints import load_checkpoint
    cfg = load_config(run / "config.yaml")
    meta = json.loads((run / "run_metadata.json").read_text(encoding="utf-8"))
    names = meta["class_names"]
    model = build_model(cfg.model.name, len(names), pretrained=False, params=cfg.model.params,
                        trainable=cfg.train.trainable, color_space=cfg.data.color_space)
    if not isinstance(model, torch.nn.Module):
        raise SystemExit("this model has no checkpoint (KNN); Grad-CAM/infer not applicable")
    load_checkpoint(run / "checkpoint.pt", model)
    return cfg, meta, names, model


def _eval_pipeline(cfg, meta):
    from .data.transforms import ImagePipeline
    tr = meta["training"]
    kw = dict(image_size=cfg.data.image_size, color_space=cfg.data.color_space,
              interpolation=cfg.data.interpolation, normalization=tr["normalization"])
    if tr["normalization"] == "channel_stats":
        kw.update(mean=tuple(tr["channel_mean"]), std=tuple(tr["channel_std"]))
    return ImagePipeline(**kw)


def cmd_explain(a) -> int:
    import numpy as np
    import pandas as pd
    import torch

    from .data.datasets import load_rgb
    from .data.transforms import resize
    from .explainability.gradcam import grad_cam, overlay, randomization_check, select_samples
    from .visualization.plots import gradcam_grid
    run = Path(a.run)
    cfg, meta, names, model = _restore(run)
    pipe = _eval_pipeline(cfg, meta)
    preds = pd.read_csv(run / "predictions.csv")
    man = pd.read_csv(cfg.data.manifest).set_index("sample_id")
    rows = select_samples(preds)[: a.n]
    root = Path(cfg.data.root)
    imgs, ovs, caps, xs = [], [], [], []
    for i in rows:
        r = preds.loc[i]
        rgb = load_rgb(root, man.loc[r.sample_id, "relative_path"])
        x = pipe(rgb)[None]
        res = grad_cam(model, x, class_idx=int(r.pred_id))
        small = resize(rgb, cfg.data.image_size)
        imgs.append(small)
        ovs.append(overlay(small, res.cams[0]))
        caps.append(f"T:{r.true_label}\nP:{r.pred_label}{' (flat)' if res.degenerate[0] else ''}")
        xs.append(x)
    out = run / "explain"
    gradcam_grid(imgs, ovs, caps, out, "gradcam", meta["run_status"],
                 f"Grad-CAM ({meta['model']}); visual aid, not evidence of validity")
    check = randomization_check(model, torch.cat(xs)) if xs else {}
    (out / "gradcam_sanity.json").write_text(json.dumps(check, indent=2, default=float), encoding="utf-8")
    _print({"figure": str(out / "gradcam.png"), "randomization_mean_spearman": check.get("mean_spearman"),
            "samples": len(rows), "degenerate": int(np.sum([c.endswith("(flat)") for c in caps]))})
    return 0


def cmd_infer(a) -> int:
    import numpy as np
    import torch
    from PIL import Image
    run = Path(a.run)
    cfg, meta, names, model = _restore(run)
    pipe = _eval_pipeline(cfg, meta)
    model.eval()
    rows = []
    for path in a.images:
        with Image.open(path) as im:
            x = pipe(np.asarray(im.convert("RGB")))[None]
        with torch.no_grad():
            p = torch.softmax(model(x), 1)[0].numpy()
        rows.append({"image": path, "prediction": names[int(p.argmax())], "confidence": float(p.max()),
                     "run_status": meta["run_status"]})
    _print(rows)
    return 0


def cmd_report(a) -> int:
    from .reporting.report import build_report
    runs = sorted({p.parent for p in Path(a.runs).rglob("run_metadata.json")}) if a.runs else []
    res = build_report(a.out, runs, figure_dirs=a.figures or [], compile_pdf=not a.no_pdf)
    _print(res)
    return 0


def cmd_audit_paper(a) -> int:
    from .evaluation.audit import load_published, write_audit
    from .visualization.plots import published_figure
    paths = write_audit(a.out)
    published_figure(load_published(), Path(a.out) / "figures")
    _print({k: str(v) for k, v in paths.items()})
    return 0


def cmd_diagram(a) -> int:
    import torch

    from .models.custom_cnn import CustomCNN
    from .models.hybrid import HybridNet
    from .visualization.architecture import (
        hybrid_diagram,
        sequential_diagram,
        shapes_markdown,
        trace_hybrid,
        trace_sequential,
    )
    out = Path(a.out)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    hyb = HybridNet(8, backbone="efficientnet_b7", pretrained=a.pretrained)
    shapes = trace_hybrid(hyb, 528, dev)
    hybrid_diagram(shapes, out)
    ablated = {}
    for mode in ("backbone_only", "attention_no_lstm", "lstm_no_attention"):
        m = HybridNet(8, backbone="efficientnet_b7", pretrained=False, mode=mode)
        ablated[mode] = trace_hybrid(m, 528, dev)
    cnn = trace_sequential(CustomCNN(8, input_size=224), 224)
    sequential_diagram(cnn, out)
    text = ("# Recorded tensor shapes\n\nGenerated by `tumorsagenet diagram`; random weights unless "
            "`--pretrained`.\n\n## Hybrid (full, 528 px)\n\n" + shapes_markdown(shapes))
    for mode, s in ablated.items():
        text += f"\n## Hybrid ({mode})\n\n" + shapes_markdown(s)
    text += "\n## Custom CNN (224 px)\n\n" + shapes_markdown(cnn)
    (out / "SHAPES.md").write_text(text, encoding="utf-8")
    _print({"out": str(out), "hybrid_backbone_grid": shapes["backbone_features"],
            "aligned": shapes["aligned_grid"], "tokens": shapes["token_sequence"]})
    return 0


def cmd_smoke(a) -> int:
    from .smoke import run_smoke
    _print(run_smoke(a.out, epochs=a.epochs, seed=a.seed))
    return 0


# ----------------------------------------------------------------------------- parser

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tumorsagenet", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("manifest", help="scan a class-per-folder image tree into a manifest")
    s.add_argument("--root", required=True)
    s.add_argument("--out", default="data/manifest.csv")
    s.add_argument("--classes", choices=["8", "6", "auto"], default="auto")
    s.add_argument("--source", default="authorized_original")
    s.add_argument("--skip-invalid", action="store_true")
    s.add_argument("--no-duplicates", action="store_true")
    s.add_argument("--hash-threshold", type=int, default=6)
    s.set_defaults(func=cmd_manifest)

    s = sub.add_parser("split", help="group-aware stratified train/val/test split")
    s.add_argument("--manifest", required=True)
    s.add_argument("--out")
    s.add_argument("--fractions", default="0.7,0.2,0.1")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--group-keys", default="tree_id,leaf_id,session_id,duplicate_group")
    s.set_defaults(func=cmd_split)

    s = sub.add_parser("audit-data", help="class counts, sizes, EXIF/GPS, duplicate and split checks")
    s.add_argument("--manifest", required=True)
    s.add_argument("--root", required=True)
    s.add_argument("--out")
    s.set_defaults(func=cmd_audit_data)

    for name, fn, hlp in (("train", cmd_train, "train and evaluate one model from a config"),):
        s = sub.add_parser(name, help=hlp)
        s.add_argument("--config", required=True)
        s.add_argument("--set", nargs="*", default=[], help="override, e.g. train.epochs=5")
        s.add_argument("--run-dir")
        s.add_argument("--no-checkpoint", action="store_true")
        s.add_argument("--no-figures", action="store_true")
        s.set_defaults(func=fn)

    s = sub.add_parser("evaluate", help="verify a run directory and regenerate its figures")
    s.add_argument("--run", required=True)
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("compare", help="paired McNemar/bootstrap tests across runs (same cohort)")
    s.add_argument("runs", nargs="+")
    s.add_argument("--out", required=True)
    s.add_argument("--resamples", type=int, default=2000)
    s.set_defaults(func=cmd_compare)

    s = sub.add_parser("explain", help="Grad-CAM with a model-randomization sanity check")
    s.add_argument("--run", required=True)
    s.add_argument("--n", type=int, default=8)
    s.set_defaults(func=cmd_explain)

    s = sub.add_parser("infer", help="predict new images with a trained run")
    s.add_argument("--run", required=True)
    s.add_argument("images", nargs="+")
    s.set_defaults(func=cmd_infer)

    s = sub.add_parser("report", help="tables + LaTeX report from all runs")
    s.add_argument("--runs", default="reports/runs")
    s.add_argument("--out", default="reports/latex")
    s.add_argument("--figures", nargs="*")
    s.add_argument("--no-pdf", action="store_true")
    s.set_defaults(func=cmd_report)

    s = sub.add_parser("audit-paper", help="internal-consistency audit of the published numbers")
    s.add_argument("--out", default="reports/published_reference")
    s.set_defaults(func=cmd_audit_paper)

    s = sub.add_parser("diagram", help="architecture diagrams from a real forward pass")
    s.add_argument("--out", default="docs/figures")
    s.add_argument("--pretrained", action="store_true", help="download ImageNet B7 weights first")
    s.set_defaults(func=cmd_diagram)

    s = sub.add_parser("smoke", help="CPU end-to-end check on a synthetic fixture (never a result)")
    s.add_argument("--out", default="reports/smoke")
    s.add_argument("--epochs", type=int, default=2)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_smoke)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    from .config import ConfigError
    from .data.manifest import DataValidationError
    from .evaluation.compare import ComparisonError
    from .pipeline import StatusError
    try:
        return int(args.func(args) or 0)
    except (ConfigError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (DataValidationError, StatusError, ComparisonError) as exc:
        print(f"check failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
