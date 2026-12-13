"""CPU smoke run on a generated fixture.

Proves the software path end to end (fixture -> manifest -> duplicate grouping
-> split -> train -> predict -> metrics -> compare -> Grad-CAM -> figures ->
report). Every artifact is stamped ``SMOKE_SYNTHETIC``. The numbers it prints
describe coloured ellipses, not mango leaves, and must never be reported.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from .config import ExperimentConfig, load_config
from .data.datasets import make_synthetic_dataset
from .data.duplicates import find_duplicate_groups
from .data.manifest import REFERENCE_CLASSES_8, build_manifest, write_manifest
from .data.split import grouped_stratified_split, verify_split
from .pipeline import run_experiment

SMOKE_MODELS = ("custom_cnn", "hybrid_smoke", "knn3", "knn10")


def smoke_config(out: Path, model: str, epochs: int, seed: int) -> ExperimentConfig:
    params = {"input_size": 64} if model == "custom_cnn" else {}
    over = {
        "protocol": "smoke", "seed": seed, "run_status": "SMOKE_SYNTHETIC",
        "output_dir": str(out / "runs"),
        "data": {"root": str(out / "fixture"), "manifest": str(out / "manifest.csv"),
                 "image_size": 64, "source_label": "synthetic_fixture", "normalization": "channel_stats"},
        "train": {"epochs": epochs, "batch_size": 16, "device": "cpu", "amp": False, "patience": 5},
        "model": {"name": model, "pretrained": False, "params": params},
        "bootstrap_resamples": 200,
    }
    base = Path(__file__).resolve().parents[2] / "configs" / "experiments" / "smoke.yaml"
    if base.exists():
        return load_config(base, over)
    from .config import _from_dict, validate
    return validate(_from_dict(ExperimentConfig, over))


def run_smoke(out_dir: str | Path = "reports/smoke", epochs: int = 2, seed: int = 42,
              n_per_class: int = 20, models: tuple[str, ...] = SMOKE_MODELS) -> dict:
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    root = make_synthetic_dataset(out / "fixture", REFERENCE_CLASSES_8, n_per_class=n_per_class, seed=seed)
    df, rejected = build_manifest(root, REFERENCE_CLASSES_8, source="synthetic_fixture")
    df, pairs = find_duplicate_groups(df, root, threshold=2)
    df = grouped_stratified_split(df, (0.7, 0.2, 0.1), seed, ("duplicate_group",))
    split_report = verify_split(df)
    write_manifest(df, out / "manifest.csv")
    runs = {}
    for model in models:
        cfg = smoke_config(out, model, epochs, seed)
        runs[model] = str(run_experiment(cfg))
    from .evaluation.compare import compare_runs, write_comparison
    from .reporting.provenance import verify_run
    from .reporting.report import build_report, run_figures
    for rd in runs.values():
        run_figures(rd)
    if len(runs) >= 2:
        write_comparison(compare_runs(list(runs.values()), n_resamples=200), out / "comparison")
    explain = None
    if "custom_cnn" in runs:
        from .cli import main
        main(["explain", "--run", runs["custom_cnn"], "--n", "6"])
        explain = str(Path(runs["custom_cnn"]) / "explain")
    report = build_report(out / "report", list(runs.values()), compile_pdf=False)
    verification = {m: verify_run(rd) for m, rd in runs.items()}
    summary = {
        "status": "SMOKE_SYNTHETIC",
        "warning": "Synthetic fixture. These numbers describe generated ellipses, not mango leaves.",
        "images": len(df), "rejected": rejected, "near_duplicate_pairs": len(pairs),
        "split_counts": df.split.value_counts().to_dict(), "split_check": split_report,
        "runs": runs, "verification_ok": bool(verification) and all(v["ok"] for v in verification.values()),
        "verification": verification, "explain": explain, "report": report,
    }
    (out / "smoke_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary
