"""Paired comparison of runs evaluated on the same test cohort.

Refuses to compare runs whose status, split manifest or test sample set
differ: a p-value between a smoke run and a measured run, or between two
different splits, would be meaningless.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .statistics import (
    align_predictions,
    cochran_q,
    holm,
    mcnemar_exact,
    paired_bootstrap_difference,
)


class ComparisonError(ValueError):
    pass


def _load(rd: Path) -> dict:
    meta = json.loads((rd / "run_metadata.json").read_text(encoding="utf-8"))
    preds = pd.read_csv(rd / "predictions.csv")
    label = f"{meta['model']}@seed{meta['seed']}"
    return {"dir": rd, "meta": meta, "preds": preds, "label": label}


def check_compatible(runs: Sequence[dict]) -> None:
    statuses = {r["meta"]["run_status"] for r in runs}
    if len(statuses) != 1:
        raise ComparisonError(f"runs mix statuses {sorted(statuses)}; compare within one status only")
    hashes = {r["meta"]["split_manifest_hash"] for r in runs}
    if len(hashes) != 1:
        raise ComparisonError("runs were evaluated on different split manifests")
    ids = [frozenset(r["preds"].sample_id) for r in runs]
    if len(set(ids)) != 1:
        raise ComparisonError("runs cover different test samples")
    labels = [r["label"] for r in runs]
    if len(labels) != len(set(labels)):
        raise ComparisonError(f"duplicate model/seed labels: {labels}")


def compare_runs(run_dirs: Sequence[str | Path], n_resamples: int = 2000, seed: int = 0) -> dict:
    runs = [_load(Path(d)) for d in run_dirs]
    if len(runs) < 2:
        raise ComparisonError("need at least two runs")
    check_compatible(runs)
    base = runs[0]["preds"].sort_values("sample_id").reset_index(drop=True)
    y = base.true_id.to_numpy()
    correct = {}
    preds = {}
    for r in runs:
        p = r["preds"].sort_values("sample_id").reset_index(drop=True)
        merged = align_predictions(base[["sample_id", "true_id"]].assign(pred_id=0),
                                   p[["sample_id", "true_id", "pred_id"]])
        preds[r["label"]] = merged.pred_id_b.to_numpy()
        correct[r["label"]] = preds[r["label"]] == y

    def acc(yt, yp):
        return float((yt == yp).mean())

    rows = []
    for a, b in itertools.combinations(correct, 2):
        mc = mcnemar_exact(correct[a], correct[b])
        bs = paired_bootstrap_difference(acc, y, preds[a], preds[b], n_resamples, seed)
        rows.append({"model_a": a, "model_b": b, "n": mc["n"],
                     "accuracy_a": float(correct[a].mean()), "accuracy_b": float(correct[b].mean()),
                     "a_only_correct": mc["a_only_correct"], "b_only_correct": mc["b_only_correct"],
                     "mcnemar_exact_p": mc["p_value"], "acc_diff": bs["difference"],
                     "acc_diff_ci_low": bs["lower"], "acc_diff_ci_high": bs["upper"],
                     "bootstrap_p": bs["p_value"]})
    table = pd.DataFrame(rows)
    table["mcnemar_holm_p"] = holm(table.mcnemar_exact_p.tolist())
    table["family_size"] = len(table)
    q = cochran_q(np.column_stack([correct[k] for k in correct])) if len(correct) > 2 else None
    return {"status": runs[0]["meta"]["run_status"], "models": list(correct),
            "n": int(len(y)), "pairwise": table, "cochran_q": q,
            "note": "Single split, images treated as independent. With seed repeats or groups, "
                    "interpret as supplementary evidence only."}


def write_comparison(result: dict, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"pairwise": out / "paired_tests.csv", "summary": out / "comparison.json"}
    result["pairwise"].to_csv(paths["pairwise"], index=False)
    summary = {k: v for k, v in result.items() if k != "pairwise"}
    paths["summary"].write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    return paths
