"""Provenance: published-vs-measured rows and artifact verification.

Published values are reference values. A measured value is never written into
a published column and vice versa; the two only meet in comparison tables
whose ``comparable`` column says whether the comparison means anything.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

REQUIRED_RUN_FILES = (
    "predictions.csv", "metrics.json", "per_class.csv", "roc_points.csv", "pr_points.csv",
    "confidence_intervals.csv", "paper_discrepancies.csv", "model_summary.json", "config.yaml",
    "run_metadata.json", "split_manifest_hash",
)
TORCH_ONLY_FILES = ("history.csv",)

# Narrative accuracy (percent) and Table 5 test accuracy (fraction) per model.
_PUBLISHED_ACCURACY = {
    "custom_cnn": [("Abstract / p17 narrative", 100.0), ("Table 5 test_acc", 99.0)],
    "hybrid": [("p18 / p24 narrative", 99.87), ("Table 5 test_acc", 100.0), ("Table 8 full model", 99.8)],
    "alexnet": [("p15 narrative", 92.0), ("Table 5 test_acc", 99.0)],
    "efficientnet_b7": [("p17 narrative", 94.7), ("Table 5 test_acc", 98.0)],
    "vgg19": [("p17 narrative", 93.5), ("Table 5 test_acc", 82.0)],
    "vgg16": [("p17 narrative", 93.0), ("Table 5 test_acc", 83.0)],
    "knn3": [("p15 narrative (samples-avg recall, 800 images)", 81.5)],
    "knn10": [("p15 narrative (samples-avg recall, 800 images)", 73.0)],
}


def published_accuracy(model_id: str) -> list[tuple[str, float]]:
    return list(_PUBLISHED_ACCURACY.get(model_id, []))


def claims_vs_measured(model_id: str, metrics: dict, run_status: str) -> pd.DataFrame:
    """One row per published accuracy claim for this model, next to the measured value."""
    measured = 100.0 * float(metrics["test"]["accuracy"])
    n = int(metrics["test"]["n"])
    comparable = run_status == "MEASURED"
    note = {
        "MEASURED": "Same data source; cohort size and split may still differ from the paper.",
        "EXTERNAL_DATASET": "NOT COMPARABLE: different dataset.",
        "SMOKE_SYNTHETIC": "NOT COMPARABLE: synthetic smoke fixture, not mango leaves.",
    }[run_status]
    rows = [{"model": model_id, "published_source": src, "published_accuracy_pct": val,
             "measured_accuracy_pct": round(measured, 4), "measured_n": n,
             "difference_pp": round(measured - val, 4) if comparable else None,
             "run_status": run_status, "comparable": comparable, "note": note}
            for src, val in published_accuracy(model_id)]
    if not rows:
        rows.append({"model": model_id, "published_source": "none", "published_accuracy_pct": None,
                     "measured_accuracy_pct": round(measured, 4), "measured_n": n,
                     "difference_pp": None, "run_status": run_status, "comparable": False,
                     "note": "No published value for this model."})
    return pd.DataFrame(rows)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_run(run_dir: str | Path) -> dict:
    """Check that a run directory is complete and self-consistent."""
    rd = Path(run_dir)
    problems: list[str] = []
    for name in REQUIRED_RUN_FILES:
        if not (rd / name).exists():
            problems.append(f"missing {name}")
    if problems:
        return {"run": str(rd), "ok": False, "problems": problems}
    meta = json.loads((rd / "run_metadata.json").read_text(encoding="utf-8"))
    metrics = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
    kind = json.loads((rd / "model_summary.json").read_text(encoding="utf-8")).get("kind")
    if kind == "torch":
        for name in TORCH_ONLY_FILES:
            if not (rd / name).exists():
                problems.append(f"missing {name}")
    if meta.get("run_status") != metrics.get("run_status"):
        problems.append("run_status differs between run_metadata.json and metrics.json")
    if (rd / "split_manifest_hash").read_text().strip() != meta.get("split_manifest_hash"):
        problems.append("split_manifest_hash file differs from run_metadata.json")
    preds = pd.read_csv(rd / "predictions.csv")
    if len(preds) != metrics["test"]["n"]:
        problems.append("predictions.csv row count differs from metrics.json n")
    else:
        acc = float((preds.true_id == preds.pred_id).mean())
        if abs(acc - metrics["test"]["accuracy"]) > 1e-9:
            problems.append("accuracy in metrics.json is not reproduced from predictions.csv")
    prob_cols = [c for c in preds.columns if c.startswith("prob_")]
    if len(prob_cols) != len(metrics["class_names"]):
        problems.append("probability columns do not match class list")
    elif not ((preds[prob_cols].sum(axis=1) - 1).abs() < 1e-4).all():
        problems.append("probability rows do not sum to 1")
    if preds.sample_id.duplicated().any():
        problems.append("duplicate sample_id in predictions.csv")
    ckpt = (meta.get("training") or {}).get("checkpoint")
    if ckpt and (rd / "checkpoint.pt").exists():
        if file_sha256(rd / "checkpoint.pt") != ckpt.get("sha256"):
            problems.append("checkpoint sha256 does not match metadata")
    return {"run": str(rd), "ok": not problems, "problems": problems,
            "run_status": meta.get("run_status"), "model": meta.get("model")}


def verify_runs(root: str | Path) -> list[dict]:
    return [verify_run(p.parent) for p in sorted(Path(root).rglob("run_metadata.json"))]
