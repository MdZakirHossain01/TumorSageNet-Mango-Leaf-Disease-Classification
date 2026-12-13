# Experiment protocol

## Run statuses

| Status | Data | Where it goes | Compared with the article? |
|---|---|---|---|
| `MEASURED` | authorised original images (`source_label: authorized_original`) | `reports/runs/measured/` | yes, with the cohort caveat |
| `EXTERNAL_DATASET` | a public dataset (`source_label: external:<name>`) | `reports/runs/external/` | never |
| `SMOKE_SYNTHETIC` | generated fixture | `reports/smoke/` | never |
| `BLOCKED_NO_ORIGINAL_DATA` | none | no run | n/a |
| `NOT_RUN` / `PARTIAL` | used in `reports/IMPLEMENTATION_STATUS.md` | | |

The guards live in `pipeline.check_status`; a configuration that would label
synthetic or external data as `MEASURED` stops with exit code 1.

## Main comparison

1. `tumorsagenet manifest` -> `audit-data` -> `split` (seed 42, 70/20/10, grouped, stratified).
2. For each primary model: `tumorsagenet train --config configs/models/<id>.yaml`.
   * Model selection uses **validation loss only**; best-validation weights are restored.
   * Early stopping: patience 10, max 50 epochs (Table 10).
   * The test split is predicted once, after selection.
3. `tumorsagenet compare <runs...> --out reports/comparisons/seed42`.
4. `tumorsagenet report`.

`python scripts/run_all.py` does all four. Supplemental seeds 43 and 44 re-run
training (`--seeds 42 43 44`); they are summarised as seed variation, never
pooled as independent samples.

## Per-run outputs

`history.csv`, `predictions.csv` (test) and `predictions_val.csv`
(`sample_id`, split, true/predicted id and label, one probability column per
class), `metrics.json`, `per_class.csv`, `roc_points.csv`, `pr_points.csv`,
`confidence_intervals.csv`, `paper_discrepancies.csv` (published claim next to
measured value, with a `comparable` flag), `model_summary.json` (parameters,
recorded shapes, weight identifiers), `config.yaml`, `run_metadata.json`
(seed, config hash, manifest SHA-256, split hash, Git SHA, environment, GPU,
timings), `split_manifest_hash`, `checkpoint.pt` + `checkpoint.json`
(SHA-256 sidecar) and `figures/`.

`scripts/verify_artifacts.py` re-derives accuracy from `predictions.csv` and
fails if it differs from `metrics.json` by any amount.

## Metrics

Definitions follow scikit-learn: accuracy, balanced accuracy (over classes
present), macro and weighted precision / recall / F1, MCC, log loss,
multiclass Brier score, top-label ECE (15 equal-width bins), one-vs-rest ROC
AUC (macro and micro) and average precision. A class absent from the test
split has an **undefined** AUC, reported as `null` and excluded from the macro
mean, never set to 0 or 1.

## Uncertainty and tests (supplementary; none appear in the article)

* Accuracy: Wilson score interval on the actual test size. At 80/80 the
  interval is 95.42 % - 100 %, so even a perfect score on the article's
  implied 80-image test split cannot distinguish 96 % from 100 %.
* Accuracy, macro-F1, macro-AUC: percentile bootstrap (2,000 resamples);
  **cluster bootstrap** over leaf/tree/duplicate groups when they exist.
* Pairwise model comparison on the same test images: exact McNemar test and a
  paired bootstrap of the accuracy difference; McNemar p-values Holm-adjusted
  across the family of pairs.
* Cochran's Q across all models when more than two are compared.
* `compare` refuses runs that differ in status, split manifest or test sample set.

## Ablations

`scripts/run_ablations.py` (plans in `src/tumorsagenet/evaluation/ablation.py`):

* **CNN chain**: RGB without augmentation -> RGB with augmentation -> HSL / LAB / XYZ / YCbCr with augmentation.
* **Hybrid chain**: B7 only -> + W-MSA/SW-MSA -> + LSTM.
* **Extensions**: LSTM without attention, W-MSA only, SW-MSA only, mean readout, optimiser grid (SGD, RMSprop, Adam, Nadam).

The article's Table 8 runs one chain across two backbones (custom CNN rows,
then hybrid rows), so a step there changes more than one factor. The chains
above change one factor per step.

## Explainability

`tumorsagenet explain --run <dir>` computes Grad-CAM on the most confident
correct test image per class plus up to eight errors, and runs the
model-parameter randomization test (Adebayo et al., NeurIPS 2018): maps from
the trained model are rank-correlated with maps from a re-initialised copy. A
high correlation means the map does not depend on what the model learned.
Maps with no dynamic range are flagged, not stretched. Grad-CAM is a visual aid
and is not evidence of agronomic validity.

## Hardware notes

The article used an RTX 3080. Batch 32 at 528 px for EfficientNet-B7 does not
fit on smaller GPUs; set `train.batch_size` and `train.grad_accum` so that
their product is 32. The effective batch size is logged in
`run_metadata.json`. AMP is used on CUDA only.
