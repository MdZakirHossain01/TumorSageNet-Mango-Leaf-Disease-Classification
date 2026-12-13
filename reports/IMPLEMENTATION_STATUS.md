# Implementation status

Snapshot date: 2026-12-13. This file records what was actually executed, on which
machine, and what was not. Nothing below is a reproduction of the article's results.

## Execution environment

| Item | Value |
|---|---|
| OS | Windows 11 Pro (build 26300) |
| Python | 3.11.9 |
| PyTorch / torchvision | 2.5.1+cu121 / 0.20.1+cu121 |
| GPU | NVIDIA GeForce RTX 3050 6 GB Laptop GPU (used only for the architecture trace) |
| LaTeX compiler | not installed (no `latexmk` or `pdflatex` on PATH) |
| Pinned packages | `requirements-lock.txt` |

The machine was shared with an unrelated CPU-heavy job during testing, which is why
the timings below are long. Timings are not a property of this code.

## Status by component

| Component | Status | Evidence |
|---|---|---|
| Original image data | `BLOCKED_NO_ORIGINAL_DATA` | The article states the data are available from the corresponding author on request. No public copy was substituted. `scripts/run_all.py` exits with code 2 and prints `BLOCKED_NO_ORIGINAL_DATA: data/manifest.csv not found`. |
| Manifest, duplicate detection, grouped split, leakage checks | implemented, tested | `tests/unit/test_data.py` |
| Colour spaces (RGB, HSL, Lab, XYZ, YCbCr) and augmentation | implemented, tested | `tests/unit/test_transforms.py` |
| Custom CNN | implemented, tested | `tests/unit/test_models.py`, `docs/figures/custom_cnn_architecture.svg` |
| Hybrid (EfficientNet-B7, patch merging, W-MSA, SW-MSA, spatial LSTM) | implemented, tested | `tests/unit/test_models.py`; full-size forward pass traced at 528 px |
| Baselines (AlexNet, VGG16, VGG19, EfficientNet-B7, KNN k=3/k=10) | implemented, tested | `tests/unit/test_models.py` |
| Training engine, checkpoints with SHA-256 sidecar, early stopping | implemented, tested | `tests/unit/test_infrastructure.py` |
| Metrics, ROC/PR, calibration, Wilson and bootstrap intervals | implemented, tested | `tests/unit/test_evaluation.py` |
| Paired tests (exact McNemar, Cochran Q, Holm, paired bootstrap) | implemented, tested | `tests/unit/test_evaluation.py`, smoke comparison |
| Grad-CAM with weight-randomisation sanity check | implemented, tested | `tests/unit/test_infrastructure.py` |
| Architecture diagrams | generated | `docs/figures/`, shapes in `docs/figures/SHAPES.md` |
| Paper consistency audit | executed | `reports/published_reference/` |
| LaTeX report | `report.tex` generated, `PARTIAL` (not compiled) | `reports/latex/`; compile with `latexmk -pdf report.tex` |
| Measured reproduction runs (original data) | `NOT_RUN` | blocked on data |
| External-dataset runs | `NOT_RUN` | no external dataset was configured; none is substituted by default |
| Ablation grid | `NOT_RUN` on data; plan verified | `python scripts/run_ablations.py --dry-run` lists all entries |
| CI workflow | written, `NOT_RUN` | `.github/workflows/ci.yml`; it runs only after the repository is pushed |
| GitHub publication | `BLOCKED` | see below |
| Licence | none added | pending a rights decision by the maintainer and coauthors |

## Tests and coverage

Command (CPU, no network, slow tests excluded):

```
python -m pytest -m "not slow" --cov=tumorsagenet --cov-branch --cov-report=term
```

| Run | Result | Branch coverage |
|---|---|---|
| First full run | 76 passed, 1 failed, 1 deselected (27 min 24 s) | 82 % |
| Final full run | 79 passed, 0 failed, 1 deselected (6 min 30 s) | **86 %** (2,771 statements, 698 branches) |

The single failure in the first run was a real defect, not a test problem: the Wilson
upper bound at k = n came out as 0.9999999999999999 through floating-point
cancellation. The interval is now exactly 1 at k = n and exactly 0 at k = 0, and the
test asserts both.

The slow test (`-m slow`, full EfficientNet-B7 at 528 px) was not run as a separate
pytest invocation. The same forward pass was executed by `tumorsagenet diagram` on the
GPU with random weights; it recorded 17×17×2560 backbone features, a 16×16 aligned
grid, an 8×8×256 merged grid and a 64×256 token sequence, which are the values the
slow test asserts.

### Final run

79 passed, 0 failed, 1 deselected (the slow test). Total branch coverage 86 %, measured
by `pytest-cov` on this machine; the lowest-covered modules are `cli.py` (68 %) and
`models/backbones.py` (59 %, pretrained-weight download paths are not exercised offline).
One further test (Table 10 learning-rate formatting) was added after that run and passed
in a separate run of `tests/unit/test_audit.py` (8 passed). `ruff check .` reports no
issues.

## Synthetic smoke run (software check, not results)

`tumorsagenet smoke` generates coloured ellipses in eight folders, then runs the whole
pipeline on them. These numbers say only that the code runs end to end. They describe
synthetic shapes, not mango leaves, and must never be compared with the article.

| Item | Value |
|---|---|
| Images | 160 synthetic (20 per class) |
| Near-duplicate pairs (dHash ≤ 2) | 0 |
| Split (train / val / test) | 112 / 32 / 16, grouped on `duplicate_group`, zero SHA-256 overlap |
| Epochs | 2 |
| Runs | custom CNN, reduced hybrid (`hybrid_smoke`), KNN k=3, KNN k=10 |
| Artifact verification | 4 of 4 runs passed `verify_run` (accuracy recomputed from predictions, probabilities sum to 1, no duplicate ids, checkpoint hash matches) |
| Paired comparison | written (`paired_tests.csv`, `comparison.json`) |
| Grad-CAM | written for the custom CNN |
| Report | `report.tex` written, not compiled |
| Wall time | 7.5 min on the shared machine |

Smoke test accuracies on 16 synthetic test images were 0.125 (custom CNN), 0.188
(reduced hybrid), 0.750 (KNN k=3) and 0.875 (KNN k=10). With two epochs and 112
training images, the neural models are untrained, as expected. These figures are not
results.

## Paper consistency audit

`tumorsagenet audit-paper` reads only numbers transcribed from the article
(`references/published_tables.json`, `references/published_claims.csv`) and checks
them against each other.

- Tables 3 and 4 were rebuilt cell by cell from the Fig. 11 binary confusion
  matrices: 48 of 48 printed cells reproduced for each table.
- The KNN accuracies equal the sum of true positives over 800 (652/800 = 0.815,
  584/800 = 0.730).
- The register lists 34 findings (15 high, 14 medium, 5 low). All are marked
  `OPEN_NEEDS_AUTHOR_CONFIRMATION`. They are questions for the authors, not
  conclusions. See `reports/published_reference/paper_discrepancies.csv` and
  `docs/PAPER_TRACEABILITY.md`.

## Defects found and fixed during verification

| Defect | Fix |
|---|---|
| Wilson upper bound 0.9999999999999999 at k = n | exact bounds at k = 0 and k = n |
| Predicted probabilities could miss summing to 1 by float error (scikit-learn warning) | renormalised in `training.engine.predict` |
| ROC and reliability plots read column names the evaluator never wrote | plots read `class/x/y` and `confidence` |
| Pairwise alignment keyed on `y_true` while prediction files carry `true_id` | aligned on `true_id` |
| Pipeline expected `verify_split` to return a report; it raises | pipeline lets the error propagate |
| Smoke comparison attempted with fewer than two runs | guarded |
| Learning rate 0.001 printed as 0.00 in the LaTeX version of Table 10 | printed as written |
| Diagram labels overflowed their boxes | labels wrapped; layout re-rendered from the recorded shapes |
| A label-resolution test assumed subset classes were rejected; the design permits them | test corrected to the documented behaviour |

## GitHub publication

`BLOCKED`. The authenticated `gh` account on the build machine is not
`MdZakirHossain01`, and the target repository
`MdZakirHossain01/TumorSageNet-Mango-Leaf-Disease-Classification` does not exist
(HTTP 404). A repository cannot be created under another user's account, so none was
created and nothing was pushed. The code is committed to a local Git repository only.

To publish, the maintainer authenticates on his own machine and creates the repository
private by default:

```
gh auth login
gh auth status
gh repo create MdZakirHossain01/TumorSageNet-Mango-Leaf-Disease-Classification --private --source . --push
```

## Remaining actions

1. Request the original images from the corresponding author, place them as described
   in `data/README.md`, then run `python scripts/run_all.py` and
   `python scripts/run_ablations.py`.
2. Decide the licence with the coauthors before making the repository public.
3. Install a TeX distribution and compile `reports/latex/report.tex`.
4. After the first push, confirm that the CI workflow passes on GitHub runners.
