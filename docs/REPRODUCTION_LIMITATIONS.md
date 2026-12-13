# Reproduction limitations

## 1. What is not available

| Item | Status |
|---|---|
| Original images | `BLOCKED_NO_ORIGINAL_DATA` (on request from the corresponding author) |
| Original split | not published |
| Original code | not published |
| Trained weights | not published |
| Exact hyperparameters beyond Table 10 | not published |

Consequently **no result in this repository reproduces the article**. Exact
reproduction is not established without the original images, split and
configuration.

## 2. What the article's own numbers show

`tumorsagenet audit-paper` recomputes every number that can be recomputed from
what the article prints. The full register is
`reports/published_reference/paper_discrepancies.csv`. The main points, each of
which needs the authors' confirmation:

1. **The KNN tables are one-vs-rest scores on all 800 images.** Tables 3 and 4
   are reproduced cell-for-cell (96/96 printed cells) from the per-class binary
   confusion matrices in Fig. 11. Each matrix covers 800 images, not a held-out
   10 % test set. The "accuracy" of 81.5 % (k=3) and 73 % (k=10) equals
   sum(TP)/800 = 652/800 and 584/800, the multilabel *samples average*: only
   758 (k=3) and 676 (k=10) of the 800 images received any positive prediction.
2. **The custom CNN's confusion matrix shows 318/320 correct (99.4 %)**, not
   the 100 % in the abstract; Table 5 prints 0.99. The matrix rows sum to the
   Table 6 supports (43, 37, 42, 46, 36, 43, 30, 43 = 320).
3. **Cohort sizes do not match the stated split.** 800 images at 70/20/10 give
   80 test images. Tables 3-4 use 800, Table 6 and Fig. 12 use 320.
4. **Some reported accuracies are not attainable for the implied cohorts.**
   99.87 % is not k/n for n = 80, 160 or 320 (only 799/800 = 99.875 %).
   Table 8's 99.8 % and 98.6 % are likewise only printable at n = 800.
5. **Narrative and table values disagree for every baseline** (AlexNet 92 % vs
   0.99; EfficientNet-B7 94.7 % vs 0.98; VGG19 93.5 % vs 0.82; VGG16 93 % vs
   0.83). The transcribed VGG matrices give 265/320 and 266/320, matching the
   table, not the text.
6. **Table 9 prints placeholders** ("97.x", "98.x", "99.x") and an × in an
   accuracy cell.
7. **Fig. 13 curves end at 10-12 epochs with validation loss still at its
   minimum on the last epoch**, against 50 epochs with early stopping in Table 10.
   AlexNet and EfficientNet-B7 report cross-entropy near 1.3 alongside 98-99 %
   accuracy, which implies a mean true-class probability near 0.27.
8. **Class count**: acquisition describes 6 disease classes; all results use 8
   (Healthy and Cutting Weevil added).
9. **Dataset provenance**: see `docs/DATASET.md` (class names identical to
   MangoLeafBD; Fig. 6 image extents ~320 x 240 px vs a stated 6000 x 4000 camera).

## 3. Implementation choices that may differ from the original

* EfficientNet-B7 at 528 px yields a 17 x 17 grid in torchvision; it is
  pooled to the article's 16 x 16. The original may have used Keras/TF
  (the article lists both TensorFlow and PyTorch), whose B7 can differ.
* Patch-merging width, attention heads, LSTM size, readout, CNN widths, head
  sizes, augmentation probabilities, fine-tuning depth, early-stopping
  patience, SGD momentum and the KNN feature representation are assumptions,
  listed in `configs/` and `docs/PAPER_TRACEABILITY.md`.
* KNN is evaluated here as an 8-class single-label classifier on the test
  split, not in the article's one-vs-rest mode on all images.
* The split is grouped by near-duplicate cluster (and by leaf/tree/session when
  known). An ungrouped random split of augmented or repeated photographs can
  put near-copies in both training and test sets and inflate accuracy.

## 4. Statistical limits that remain even with the data

* An 80-image test set gives a Wilson 95 % interval of 95.42-100 % for a
  perfect score; differences of 1-3 points between models are not resolvable.
* Images of the same leaf or tree are not independent; intervals that ignore
  this are too narrow. The cluster bootstrap is used when group IDs exist.
* Seed repeats measure training variance, not sampling variance.

## 5. Hardware

Results were not produced on the article's hardware (RTX 3080). The machine
used to build this repository has an RTX 3050 Laptop GPU (6 GB), which cannot
fit batch 32 at 528 px for EfficientNet-B7 without gradient accumulation.
