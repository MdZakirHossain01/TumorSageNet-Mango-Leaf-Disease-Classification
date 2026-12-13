"""Per-run figures and the repository-level report (Markdown + LaTeX).

The LaTeX report keeps published reference values and measured values in
separate sections with separate captions. It compiles with ``latexmk`` or
``pdflatex`` when one is installed; otherwise the ``.tex`` is written and the
missing compiler is recorded instead of claimed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ..evaluation.audit import load_published, run_audit
from ..visualization import plots
from .tables import latex_escape, measured_summary, published_reference_tables, write_table


def run_figures(run_dir: str | Path) -> list[Path]:
    rd = Path(run_dir)
    meta = json.loads((rd / "run_metadata.json").read_text(encoding="utf-8"))
    metrics = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
    status, model = meta["run_status"], meta["model"]
    figs = rd / "figures"
    out: list[Path] = []
    title = f"{model}, seed {meta['seed']}"
    if (rd / "history.csv").exists():
        out += plots.training_curves(pd.read_csv(rd / "history.csv"), figs, "training_curves", status,
                                     f"Training curves: {title}")
    names = metrics["class_names"]
    out += plots.confusion_figure(np.asarray(metrics["test"]["confusion_matrix"]), names, figs,
                                  "confusion_matrix", status, f"Test confusion matrix: {title}")
    roc = pd.read_csv(rd / "roc_points.csv")
    if not roc.empty:
        from ..evaluation.roc import ovr_curves
        preds = pd.read_csv(rd / "predictions.csv")
        probs = preds[[f"prob_{c}" for c in names]].to_numpy()
        curves = ovr_curves(preds.true_id.to_numpy(), probs, names)
        aucs = {p["class"]: p["auc"] for p in curves["per_class"]}
        aucs.update(micro=curves["micro_auc"], macro_interp=curves["macro_auc"])
        out += plots.roc_figure(roc, figs, "roc_ovr", status, f"One-vs-rest ROC: {title}", aucs)
        out += plots.reliability_figure(preds.true_id.to_numpy(), probs, figs, "reliability", status,
                                        f"Reliability: {title}")
    return out


def _latex_compiler() -> list[str] | None:
    if shutil.which("latexmk"):
        return ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error"]
    if shutil.which("pdflatex"):
        return ["pdflatex", "-interaction=nonstopmode", "-halt-on-error"]
    return None


def compile_latex(tex: Path) -> dict:
    cmd = _latex_compiler()
    if cmd is None:
        return {"compiled": False, "reason": "no latexmk/pdflatex on PATH"}
    try:
        for _ in range(1 if cmd[0] == "latexmk" else 2):
            subprocess.run(cmd + [tex.name], cwd=tex.parent, check=True, capture_output=True, timeout=300)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        return {"compiled": False, "reason": f"{cmd[0]} failed: {exc}"}
    return {"compiled": True, "pdf": str(tex.with_suffix(".pdf"))}


_PREAMBLE = r"""\documentclass[10pt]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{booktabs,graphicx,amssymb,hyperref}
\usepackage[T1]{fontenc}
\title{TumorSageNet reproduction repository: technical report}
\author{Repository maintainer: Md Zakir Hossain\\
\small Article: Ghosh, Rahat, Hossain, Emon, Kant, Maniruzzaman, \emph{Sci.\ Rep.} 16, 11033 (2026),
doi:10.1038/s41598-026-40944-2}
\date{}
\begin{document}
\maketitle
"""


def build_report(out_dir: str | Path, run_dirs: Sequence[str | Path] = (),
                 ref_dir: str | Path | None = None, figure_dirs: Sequence[str | Path] = (),
                 compile_pdf: bool = True) -> dict:
    out = Path(out_dir)
    tables_dir = out / "tables"
    published = load_published(ref_dir)
    sections = [_PREAMBLE]
    sections.append(r"\section*{Status}" "\n"
                    r"The original image set was not available to this repository. Published values "
                    r"below are transcribed from the article and are \textbf{not reproduced}. Measured "
                    r"tables appear only when a run with status MEASURED exists; external-dataset and "
                    r"synthetic smoke runs are reported separately and are never compared with the "
                    r"article." "\n")

    sections.append(r"\section{Published reference values}" "\n")
    for name, df in published_reference_tables(published).items():
        p = write_table(df, tables_dir, f"published_{name}", f"Published {name} (reference, verbatim)",
                        f"tab:pub-{name}", digits=2)
        sections.append(rf"\input{{tables/{p['tex'].name}}}" "\n")

    reg, details = run_audit(published)
    p = write_table(reg[["id", "location", "finding", "severity"]], tables_dir, "paper_discrepancies",
                    "Internal-consistency register (needs author confirmation)", "tab:disc", digits=4)
    sections.append(r"\section{Internal consistency of the article}" "\n"
                    rf"Tables 3 and 4 were rebuilt from Fig.~11: "
                    rf"{details['knn_k3']['cells_matching']}/{details['knn_k3']['cells_compared']} and "
                    rf"{details['knn_k10']['cells_matching']}/{details['knn_k10']['cells_compared']} printed "
                    r"cells reproduced." "\n"
                    r"\begin{small}" "\n" rf"\input{{tables/{p['tex'].name}}}" "\n" r"\end{small}" "\n")
    reg.to_csv(out / "paper_discrepancies.csv", index=False)

    figs_tex = []
    for fd in figure_dirs:
        for png in sorted(Path(fd).glob("*.png")):
            rel = Path("figures") / png.name
            (out / "figures").mkdir(parents=True, exist_ok=True)
            if png.resolve() != (out / rel).resolve():
                shutil.copy2(png, out / rel)
            figs_tex.append(r"\begin{figure}[htbp]\centering"
                            rf"\includegraphics[width=0.95\linewidth]{{{rel.as_posix()}}}"
                            rf"\caption{{{latex_escape(png.stem.replace('_', ' '))}}}\end{{figure}}")
    if figs_tex:
        sections.append(r"\section{Figures generated by this repository}" "\n" + "\n".join(figs_tex) + "\n")

    summary = measured_summary(run_dirs) if run_dirs else pd.DataFrame()
    for status, title in (("MEASURED", "Measured reproduction results"),
                          ("EXTERNAL_DATASET", "External-dataset results (not comparable)"),
                          ("SMOKE_SYNTHETIC", "Synthetic smoke runs (software check, not results)")):
        part = summary[summary.provenance == status] if not summary.empty else summary
        if part.empty:
            sections.append(rf"\section{{{title}}}" "\n" r"No runs with this status." "\n")
            continue
        stem = f"summary_{status.lower()}"
        p = write_table(part.drop(columns=["run_id"]), tables_dir, stem, title, f"tab:{stem}")
        sections.append(rf"\section{{{title}}}" "\n" rf"\input{{tables/{p['tex'].name}}}" "\n")
    sections.append(r"\end{document}" "\n")
    tex = out / "report.tex"
    out.mkdir(parents=True, exist_ok=True)
    tex.write_text("\n".join(sections), encoding="utf-8")
    result = {"tex": str(tex), "tables": str(tables_dir), "runs": len(summary)}
    result.update(compile_latex(tex) if compile_pdf else {"compiled": False, "reason": "not requested"})
    (out / "report_build.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
