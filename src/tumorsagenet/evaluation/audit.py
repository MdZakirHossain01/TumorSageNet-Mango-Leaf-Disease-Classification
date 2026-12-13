"""Internal-consistency audit of the published article.

Everything here works on the paper's own printed numbers (``references/``).
No model is run. The audit answers three questions:

1. Do the per-class tables follow from the figures that are said to produce them?
2. Is each reported accuracy attainable as k/n for the cohort sizes the paper implies?
3. Do the narrative, the tables and the figures report the same value?

Findings are written as observations that need the authors' confirmation; none
is an accusation, and none changes the published record.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

ROUND_TOL = 1e-9


def default_references_dir() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "references"
        if (cand / "published_tables.json").exists():
            return cand
    cand = Path.cwd() / "references"
    if (cand / "published_tables.json").exists():
        return cand
    raise FileNotFoundError("references/published_tables.json not found")


def load_published(ref_dir: str | Path | None = None) -> dict:
    ref = Path(ref_dir) if ref_dir else default_references_dir()
    with open(ref / "published_tables.json", encoding="utf-8") as fh:
        return json.load(fh)


def load_claims(ref_dir: str | Path | None = None) -> pd.DataFrame:
    ref = Path(ref_dir) if ref_dir else default_references_dir()
    return pd.read_csv(ref / "published_claims.csv")


# --------------------------------------------------------------------------- tables 3/4

def table_from_binary_counts(counts: dict, class_order: Sequence[str]) -> pd.DataFrame:
    """Rebuild a Table 3/4-style report from per-class [[TN, FP], [FN, TP]] matrices.

    The "Samples Avg" row is computed the way scikit-learn does for multilabel
    input when every sample carries one true label and at most one predicted
    label: samples precision = samples recall = sum(TP) / N.
    """
    rows = []
    for name in class_order:
        (tn, fp), (fn, tp) = counts[name]
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        rows.append({"class": name, "precision": p, "recall": r, "f1": f, "support": tp + fn,
                     "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": tn + fp + fn + tp})
    df = pd.DataFrame(rows)
    tp, fp, fn = df.tp.sum(), df.fp.sum(), df.fn.sum()
    n_samples = int(df.n.iloc[0])
    support = int(df.support.sum())
    mp, mr = tp / (tp + fp), tp / (tp + fn)
    w = df.support / df.support.sum()
    samples = tp / n_samples
    avg = pd.DataFrame([
        {"class": "Micro Avg", "precision": mp, "recall": mr, "f1": 2 * mp * mr / (mp + mr),
         "support": support},
        {"class": "Macro Avg", "precision": df.precision.mean(), "recall": df.recall.mean(),
         "f1": df.f1.mean(), "support": support},
        {"class": "Weighted Avg", "precision": float((df.precision * w).sum()),
         "recall": float((df.recall * w).sum()), "f1": float((df.f1 * w).sum()),
         "support": support},
        {"class": "Samples Avg", "precision": samples, "recall": samples, "f1": samples,
         "support": support},
    ])
    return pd.concat([df, avg], ignore_index=True)


def compare_to_published(rebuilt: pd.DataFrame, published: dict, decimals: int = 2) -> pd.DataFrame:
    """Cell-by-cell comparison with the printed table (rounded to ``decimals``)."""
    pub_rows = {**published["rows"], **published["averages"]}
    out = []
    for _, r in rebuilt.iterrows():
        if r["class"] not in pub_rows:
            continue
        pp, pr, pf, ps = pub_rows[r["class"]]
        for metric, printed, value in (("precision", pp, r.precision), ("recall", pr, r.recall),
                                       ("f1", pf, r.f1), ("support", ps, r.support)):
            if metric == "support":
                match = int(printed) == int(value)
            else:
                match = rounds_to(value, printed, decimals)
            out.append({"row": r["class"], "metric": metric, "printed": printed,
                        "recomputed": round(float(value), 4), "match": bool(match)})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- attainability

def rounds_to(value: float, printed: float, decimals: int) -> bool:
    """True if ``value`` rounds (half-up or half-even) to ``printed`` at ``decimals``."""
    half = 0.5 * 10 ** (-decimals)
    return abs(value - printed) <= half + ROUND_TOL


def truncates_to(value: float, printed: float, decimals: int) -> bool:
    scale = 10**decimals
    return math.floor(value * scale + ROUND_TOL) == round(printed * scale)


def attainable_counts(percent: float, decimals: int, n: int) -> dict:
    """All k in 0..n whose k/n prints as ``percent`` (in %) at ``decimals``."""
    target = percent / 100.0
    d = decimals + 2  # percent -> fraction adds two decimal places
    rounded = [k for k in range(n + 1) if rounds_to(k / n, target, d)]
    truncated = [k for k in range(n + 1) if truncates_to(k / n, target, d)]
    return {"n": n, "rounded": rounded, "truncated": truncated,
            "attainable_by_rounding": bool(rounded), "attainable_by_truncation": bool(truncated)}


def accuracy_from_matrix(matrix: Sequence[Sequence[int]]) -> dict:
    m = np.asarray(matrix, dtype=int)
    return {"correct": int(np.trace(m)), "total": int(m.sum()),
            "accuracy": float(np.trace(m) / m.sum()), "row_sums": m.sum(axis=1).tolist()}


# --------------------------------------------------------------------------- register

def _row(did, location, claim, check, finding, severity, status="OPEN_NEEDS_AUTHOR_CONFIRMATION"):
    return {"id": did, "location": location, "published_claim": claim, "check": check,
            "finding": finding, "severity": severity, "status": status}


def run_audit(published: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Return (discrepancy register, machine-readable details)."""
    pub = published or load_published()
    classes = pub["class_order"]
    details: dict = {}
    reg: list[dict] = []

    # Tables 3 and 4 from Fig. 11 --------------------------------------------------
    for key, table_key, k in (("k3", "table3_knn_k3", 3), ("k10", "table4_knn_k10", 10)):
        counts = pub["fig11_binary_confusion"][key]
        rebuilt = table_from_binary_counts(counts, classes)
        cmp_df = compare_to_published(rebuilt, pub[table_key])
        n_cells, n_match = len(cmp_df), int(cmp_df.match.sum())
        tp = int(rebuilt.loc[rebuilt["class"].isin(classes), "tp"].sum())
        pred = int((rebuilt.tp + rebuilt.fp).iloc[: len(classes)].sum())
        n = int(rebuilt.n.iloc[0])
        details[f"knn_{key}"] = {"cells_compared": n_cells, "cells_matching": n_match,
                                 "sum_tp": tp, "sum_predicted_positive": pred, "n_images": n,
                                 "comparison": cmp_df.to_dict(orient="records")}
        reg.append(_row(
            f"D-KNN{k}-1", f"Table {3 if k == 3 else 4} vs Fig. 11",
            f"KNN k={k} per-class table, support 800",
            "Rebuild every cell from the Fig. 11 binary matrices",
            f"{n_match}/{n_cells} printed cells reproduced. Each binary matrix covers {n} images, "
            f"i.e. all 800 images, not a held-out test split (expected ~80 at 10%).",
            "high"))
        reg.append(_row(
            f"D-KNN{k}-2", "p15 narrative / Table samples avg",
            f"KNN k={k} 'accuracy' {81.5 if k == 3 else 73}%",
            "Compare with single-label accuracy",
            f"The figure equals sum(TP)/N = {tp}/{n} = {tp / n:.4f}, the multilabel 'samples avg' "
            f"recall. Only {pred} of {n} images received any positive prediction, so the KNN was "
            "scored as eight one-vs-rest problems, not as an eight-class classifier.",
            "high"))

    # Fig. 12 multiclass matrices ------------------------------------------------
    f12 = pub["fig12_multiclass_confusion"]
    t5 = pub["table5_summary"]["rows"]
    narrative = {"custom_cnn": 100.0, "vgg19": 93.5, "vgg16": 93.0}
    for panel, model in (("custom_cnn_w", "custom_cnn"), ("vgg19_u", "vgg19"), ("vgg16_v", "vgg16")):
        acc = accuracy_from_matrix(f12[panel]["matrix"])
        details[f"fig12_{panel}"] = acc
        reg.append(_row(
            f"D-F12-{model}", f"Fig. 12 panel {panel[-1]} vs Table 5 / narrative",
            f"{model}: narrative {narrative[model]}%, Table 5 test acc {t5[model][5]}",
            "Trace / total of the transcribed matrix "
            f"(confidence {f12[panel]['confidence']})",
            f"{acc['correct']}/{acc['total']} = {acc['accuracy']:.4f}. Cohort is {acc['total']} images "
            f"(row sums {acc['row_sums']}). Narrative value {narrative[model]}% "
            f"{'does not match' if not rounds_to(acc['accuracy'] * 100, narrative[model], 1) else 'matches'}.",
            "high" if model == "custom_cnn" else "medium"))
    u, v = np.asarray(f12["vgg19_u"]["matrix"]), np.asarray(f12["vgg16_v"]["matrix"])
    same_rows = int(sum((u[i] == v[i]).all() for i in range(len(u))))
    details["vgg16_vgg19_identical_rows"] = same_rows
    reg.append(_row("D-F12-VGG-SIM", "Fig. 12 panels (u), (v)", "Two separately trained networks",
                    "Row-by-row comparison of the transcribed matrices",
                    f"{same_rows} of 8 rows are identical between VGG19 and VGG16. Possible for two "
                    "similar networks, but worth confirming that the panels come from different runs.",
                    "low"))

    # Cohort sizes -------------------------------------------------------------------
    t6 = pub["table6_hybrid"]
    total6 = sum(t6["supports"].values())
    details["table6_total_support"] = total6
    reg.append(_row("D-COHORT", "Tables 3, 4, 6; p6 split", "800 images; 70/20/10 split",
                    "Expected test size vs supports printed",
                    f"10% test = 80 images, 20% validation = 160. Table 6 supports sum to {total6}; "
                    "Tables 3-4 to 800. Neither 320 nor 800 is a 10% split of 800, so the evaluated "
                    "cohort for each table needs to be stated.", "high"))

    # Attainability of reported percentages --------------------------------------------
    att_rows = []
    for label, pct, dec in (("hybrid 99.87% (p18, p24)", 99.87, 2), ("Table 8 full model 99.8%", 99.8, 1),
                            ("Table 8 +Attention 98.6%", 98.6, 1), ("Table 8 +Color Space 97.2%", 97.2, 1),
                            ("Table 8 +Augmentation 95.6%", 95.6, 1), ("Table 8 baseline 93.1%", 93.1, 1),
                            ("EfficientNet-B7 94.7% (p17)", 94.7, 1), ("VGG19 93.5% (p17)", 93.5, 1),
                            ("KNN k=3 81.5% (p15)", 81.5, 1)):
        for n in (80, 160, 320, 800):
            a = attainable_counts(pct, dec, n)
            att_rows.append({"claim": label, "percent": pct, "decimals": dec, "n": n,
                             "attainable_by_rounding": a["attainable_by_rounding"],
                             "attainable_by_truncation": a["attainable_by_truncation"],
                             "k_rounded": ";".join(map(str, a["rounded"])),
                             "k_truncated": ";".join(map(str, a["truncated"]))})
    att = pd.DataFrame(att_rows)
    details["attainability"] = att.to_dict(orient="records")
    for claim, grp in att.groupby("claim", sort=False):
        ok = grp[grp.attainable_by_rounding].n.tolist()
        tr = grp[grp.attainable_by_truncation].n.tolist()
        if set(ok) >= {80, 160, 320}:
            continue
        reg.append(_row(f"D-ATT-{claim.split()[0]}-{grp.percent.iloc[0]}", claim, claim,
                        "Is k/n printable as this value for n in {80, 160, 320, 800}?",
                        f"Printable by rounding for n in {ok or 'none'}; by truncation for n in "
                        f"{tr or 'none'}. The cohort behind this figure must be stated.",
                        "high" if not set(ok) & {80, 160, 320} else "medium"))

    # Static observations from reading the article ------------------------------------
    static = [
        ("D-CLASSES", "p6 vs Tables 3-6, Fig. 12", "Six disease classes acquired",
         "Count classes", "Acquisition lists 6 classes; all results use 8 (adds Healthy, Cutting "
         "Weevil). p20 also says 'all six disease classes'.", "high"),
        ("D-SPLIT", "p6/p17 vs p11 Eq. (1)-(2)", "70/20/10 split",
         "Compare split definitions", "Algorithm section defines a 75/25 train/validation split "
         "with no test set.", "medium"),
        ("D-T5-CNN", "Abstract, p17 vs Table 5", "Custom CNN 100% accuracy",
         "Compare", "Table 5 prints test accuracy 0.99; Fig. 12(w) gives 318/320.", "high"),
        ("D-T5-NARR", "p15-17 vs Table 5", "AlexNet 92%, EfficientNet-B7 94.7%, VGG19 93.5%, VGG16 93%",
         "Compare", "Table 5 test accuracy: AlexNet 0.99, EfficientNet-B7 0.98, VGG19 0.82, "
         "VGG16 0.83. Narrative and table disagree for all four.", "high"),
        ("D-T5-LOSS", "Table 5", "AlexNet loss 1.30 with accuracy 0.99",
         "Plausibility", "Categorical cross-entropy 1.30 means a mean true-class probability near "
         "exp(-1.30) = 0.27, which is hard to reconcile with 99% accuracy unless the loss is a "
         "different quantity (e.g. label smoothing or a summed loss). Same for EfficientNet-B7.",
         "medium"),
        ("D-T9", "Table 9", "Hybrid ablation", "Read values", "Accuracies printed as '97.x', '98.x', "
         "'99.x'; the '+Color Space' row has an × in the accuracy column.", "high"),
        ("D-T8-BACKBONE", "Table 8", "Ablation progression", "Read configuration",
         "Rows start from 'Baseline CNN' and end at '+LSTM (Full Model)', i.e. the chain switches "
         "from the custom CNN to the EfficientNet-B7 hybrid. Each step changes more than one thing.",
         "medium"),
        ("D-FIG13-ROC", "p20", "ROC AUC 1.00 / 0.998 'shown in Fig. 13'", "Check figure",
         "Fig. 13 shows training curves; no ROC figure is printed.", "medium"),
        ("D-FIG13-EPOCHS", "Fig. 13 vs Table 10", "50 epochs with early stopping",
         "Read curves", "Panels show 10-12 epochs and validation loss is lowest at the last plotted "
         "epoch in every panel, so training stopped while validation loss was still falling.",
         "medium"),
        ("D-GRID", "p13, Fig. 8", "EfficientNet-B7 grid 16x16x2560 at 528 px",
         "Run torchvision EfficientNet-B7 at 528 px", "Feature map is 17x17x2560 (ceil(528/32)); "
         "this repository aligns it to 16x16 by adaptive average pooling and records the choice.",
         "low"),
        ("D-RESIZE", "p6 vs p12", "Images resized to 224x224", "Compare",
         "The hybrid is specified with a 528x528 input.", "low"),
        ("D-NAME", "p18, p24", "TumorSageNet", "Compare usage",
         "p18 lists 'TumorSageNet and Hybrid' as two models; the conclusion uses TumorSageNet for "
         "the hybrid. The name of the 100% model is ambiguous.", "medium"),
        ("D-FIG6-SIZE", "Fig. 6 vs p6", "Canon EOS 250D, 6000x4000 JPEG", "Read axes",
         "Plotted images span about 320x240 px. Needs the authors' explanation of the "
         "preprocessing that produced them.", "medium"),
        ("D-PROVENANCE", "Data acquisition", "800 images, Rajshahi", "Compare with public datasets",
         "The eight class names match the public MangoLeafBD dataset (Ahmed et al., Data in Brief "
         "47:108941, 2023; 240x320 px; orchards in Dhaka, Savar, Rajbari, Nilphamari). Overlap is "
         "NOT established; the authors should state whether any images derive from it.", "medium"),
        ("D-T7", "Table 7 vs p18", "LeafNet 98.7%", "Compare", "Table 7 prints 'High' for LeafNet.",
         "low"),
        ("D-RESNET", "p18", "ResNet50 among baselines", "Search tables",
         "ResNet50 appears only in prose; no table or training setting reports it.", "low"),
    ]
    reg.extend(_row(*s) for s in static)
    return pd.DataFrame(reg), details


def write_audit(out_dir: str | Path, published: dict | None = None) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pub = published or load_published()
    reg, details = run_audit(pub)
    paths = {"register": out / "paper_discrepancies.csv", "details": out / "audit_details.json"}
    reg.to_csv(paths["register"], index=False)
    paths["details"].write_text(json.dumps(details, indent=2, default=float), encoding="utf-8")
    for key, num in (("k3", 3), ("k10", 4)):
        p = out / f"table{num}_reconstructed_from_fig11.csv"
        table_from_binary_counts(pub["fig11_binary_confusion"][key], pub["class_order"]).round(4) \
            .to_csv(p, index=False)
        paths[f"table_{key}"] = p
    return paths
