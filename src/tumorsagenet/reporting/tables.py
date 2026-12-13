"""Result tables as CSV, Markdown and booktabs LaTeX.

Every table carries a provenance column or caption tag so published reference
values can never be mistaken for measured ones.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

_LATEX_SPECIAL = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    "×": r"$\times$", "✓": r"\checkmark{}",
}


def latex_escape(value: object) -> str:
    text = "" if value is None else str(value)
    return "".join(_LATEX_SPECIAL.get(ch, ch) for ch in text)


def _fmt(v: object, digits: int) -> str:
    if v is None:
        return "--"
    if isinstance(v, float):
        if math.isnan(v):
            return "--"
        return f"{v:.{digits}f}"
    return str(v)


def to_latex(df: pd.DataFrame, caption: str, label: str, digits: int = 4,
             align: str | None = None, note: str | None = None) -> str:
    cols = list(df.columns)
    align = align or ("l" + "r" * (len(cols) - 1))
    lines = [r"\begin{table}[htbp]", r"\centering", rf"\caption{{{latex_escape(caption)}}}",
             rf"\label{{{label}}}", r"\small", rf"\begin{{tabular}}{{{align}}}", r"\toprule",
             " & ".join(latex_escape(c) for c in cols) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(latex_escape(_fmt(row[c], digits)) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines.append(rf"\par\smallskip\footnotesize {latex_escape(note)}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def to_markdown(df: pd.DataFrame, digits: int = 4) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        out.append("| " + " | ".join(_fmt(row[c], digits).replace("|", "\\|") for c in cols) + " |")
    return "\n".join(out) + "\n"


def write_table(df: pd.DataFrame, out_dir: str | Path, stem: str, caption: str, label: str,
                digits: int = 4, note: str | None = None) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"csv": out / f"{stem}.csv", "md": out / f"{stem}.md", "tex": out / f"{stem}.tex"}
    df.to_csv(paths["csv"], index=False)
    md = f"**{caption}**\n\n" + to_markdown(df, digits) + (f"\n{note}\n" if note else "")
    paths["md"].write_text(md, encoding="utf-8")
    paths["tex"].write_text(to_latex(df, caption, label, digits, note=note), encoding="utf-8")
    return paths


# ----------------------------------------------------------------------------- builders

def published_reference_tables(published: dict) -> dict[str, pd.DataFrame]:
    """Tables 3, 4, 5, 6, 8, 9 and 10 verbatim, tagged as published reference values."""
    out = {}
    for key, name in (("table3_knn_k3", "table3"), ("table4_knn_k10", "table4")):
        t = published[key]
        rows = [{"class": c, "precision": v[0], "recall": v[1], "f1": v[2], "support": v[3]}
                for c, v in {**t["rows"], **t["averages"]}.items()]
        out[name] = pd.DataFrame(rows)
    t5 = published["table5_summary"]
    out["table5"] = pd.DataFrame([{"model": m, **dict(zip(t5["columns"], v, strict=True))}
                                  for m, v in t5["rows"].items()])
    t6 = published["table6_hybrid"]
    v6 = t6["all_per_class_precision_recall_f1"]
    out["table6"] = pd.DataFrame([{"class": c, "precision": v6, "recall": v6, "f1": v6, "support": s}
                                  for c, s in t6["supports"].items()])
    out["table8"] = pd.DataFrame([{k: ("\u2713" if v else "\u00d7") if isinstance(v, bool) else v
                                   for k, v in r.items()}
                                  for r in published["table8_ablation"]["rows"]])
    out["table9"] = pd.DataFrame(published["table9_hybrid_ablation"]["rows"])
    # learning rates are printed as written (0.001), never rounded to table precision
    out["table10"] = pd.DataFrame([{"model": m, **v, "lr": f"{v['lr']:g}"}
                                   for m, v in published["table10_training"]["rows"].items()])
    for df in out.values():
        df.insert(0, "provenance", "PUBLISHED_REFERENCE")
    return out


def load_run(run_dir: str | Path) -> dict:
    rd = Path(run_dir)
    meta = json.loads((rd / "run_metadata.json").read_text(encoding="utf-8"))
    metrics = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
    ci = pd.read_csv(rd / "confidence_intervals.csv")
    return {"dir": rd, "meta": meta, "metrics": metrics, "ci": ci}


def measured_summary(run_dirs: Sequence[str | Path]) -> pd.DataFrame:
    rows = []
    for rd in run_dirs:
        r = load_run(rd)
        t = r["metrics"]["test"]
        boot = r["ci"][r["ci"].method.str.contains("bootstrap")].set_index("metric")
        lo, hi = boot.loc["accuracy", ["lower", "upper"]] if "accuracy" in boot.index else (None, None)
        rows.append({"provenance": r["meta"]["run_status"], "model": r["meta"]["model"],
                     "seed": r["meta"]["seed"], "n_test": t["n"], "correct": t["correct"],
                     "accuracy": t["accuracy"], "acc_ci_low": lo, "acc_ci_high": hi,
                     "macro_f1": t["macro_f1"], "mcc": t["mcc"], "macro_auc": t["macro_auc_ovr"],
                     "ece": t["ece_top_label_15bins"], "run_id": r["meta"]["run_id"]})
    return pd.DataFrame(rows)
