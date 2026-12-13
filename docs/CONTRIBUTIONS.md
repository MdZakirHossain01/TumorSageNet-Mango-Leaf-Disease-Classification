# Contributions

This file separates three things that are easy to blur: what the published
article says about authorship, what this repository contains, and who did the
work recorded here. Only the first is historical record.

## 1. Publication statement (historical record)

Ghosh H., Rahat I. S., Hossain M. Z., Emon M. M. R., Kant S., Maniruzzaman M.
*TumorSageNet CNN hybrid architecture enables accurate detection of mango leaf
pathologies.* Scientific Reports 16, 11033 (2026).
<https://doi.org/10.1038/s41598-026-40944-2>

Author order as printed: Hritwik Ghosh, Irfan Sadiq Rahat, **Md Zakir Hossain**
(third author; Grand Canyon University, Phoenix, USA, per the article),
Md. Mintajur Rahman Emon, Shashi Kant (corresponding author), Md. Maniruzzaman.

The article's *Author contributions* statement credits all six authors jointly
with conceptualization, methodology, validation and writing of the original
draft; under *Writing - review and editing* it states that all authors read and
agreed to the published version. It does not allocate individual tasks, and it
does not identify who wrote the original software.

Nothing in this repository changes or extends that statement.

## 2. What this repository contains (new work, 2026-12)

The code here is a new, independent implementation written from the article's
text. It is **not** the authors' original code, which was not available. It
provides:

| Component | Location |
|---|---|
| Custom CNN and EfficientNet-B7 hybrid (patch merging, W-MSA, SW-MSA, spatial-token LSTM) | `src/tumorsagenet/models/` |
| Baselines: KNN (k=3, k=10), AlexNet, VGG16, VGG19, EfficientNet-B7 | `src/tumorsagenet/models/` |
| Manifest, near-duplicate grouping, group-aware stratified split | `src/tumorsagenet/data/` |
| Colour-space preprocessing and augmentation | `src/tumorsagenet/data/transforms.py` |
| Training with validation-only model selection, safe checkpoints | `src/tumorsagenet/training/` |
| Metrics, ROC/PR, calibration, Wilson and bootstrap intervals, McNemar, Cochran Q, Holm | `src/tumorsagenet/evaluation/` |
| Ablation chains | `src/tumorsagenet/evaluation/ablation.py`, `scripts/run_ablations.py` |
| Grad-CAM with a model-randomization sanity check | `src/tumorsagenet/explainability/` |
| Architecture diagrams generated from a forward pass | `src/tumorsagenet/visualization/architecture.py` |
| Internal-consistency audit of the published numbers | `src/tumorsagenet/evaluation/audit.py` |
| CSV / Markdown / LaTeX tables and report | `src/tumorsagenet/reporting/` |

These are capabilities of the code. They are not evidence of who performed
the original study's analyses.

## 3. Who did the work recorded here

| Date (UTC) | Work | Performed by | Evidence |
|---|---|---|---|
| 2026-12-12/13 | Repository implementation, tests, smoke runs, published-number audit, documentation | Prepared with AI-assisted code generation at the request of a co-author (I. S. Rahat), for maintenance by M. Z. Hossain | Git history of this repository; `reports/IMPLEMENTATION_STATUS.md` |

Individual contributions by the maintainer (implementation, validation,
review, experiments on the authorised data) should be added to this table
**as they happen**, with the date and the commit or run ID that evidences
them. Do not back-date entries.

## 4. Rules this repository follows

- No first-author or sole-author designation for any person.
- No claim that any one author designed all models or wrote all original code.
- No invented commit history, timestamps, results, endorsements, badges or
  download counts.
- Published values are labelled *published reference*; measured values are
  labelled with their run status (`MEASURED`, `EXTERNAL_DATASET`,
  `SMOKE_SYNTHETIC`).
