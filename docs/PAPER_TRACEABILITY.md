# Paper traceability

Maps each element of the article (Sci. Rep. 16, 11033, 2026) to the code that
implements it and records how sure that mapping is.

Tags: `paper_specified` · `reproduction_assumption` · `extension` ·
`original_artifact_verified` (none: the authors' code, weights and split were
not available).

| Article element | Page | Implementation | Tag | Note |
|---|---|---|---|---|
| 800 images, 8 classes in results | 1, 15-21 | `data/manifest.py` `REFERENCE_CLASSES_8` | paper_specified | acquisition text lists 6 (`ACQUISITION_CLASSES_6`) |
| 70/20/10 split | 6, 17 | `data/split.py` `grouped_stratified_split` | paper_specified | grouping and stratification are reproduction_assumption |
| 75/25 split (Eq. 1-2) | 11 | `split --fractions` | paper_specified | conflicts with p6; not default |
| Resize to 224 | 6 | `data/transforms.py` `resize` | paper_specified | area interpolation is an assumption |
| Flips, rotation +-25 deg, zoom 20 %, contrast | 6-7 | `augment_rgb` | paper_specified | probabilities, contrast range: assumption |
| RGB, HSL, LAB, XYZ, YCbCr | 7-10 | `to_color_space` | paper_specified | OpenCV 8-bit conversions |
| Custom CNN: 3 conv + pool, dense, dropout, BN | 12, 17 | `models/custom_cnn.py` | paper_specified | widths 32/64/128, GAP, dense 256: assumption |
| Hybrid input 528 | 12 | `configs/models/hybrid.yaml` | paper_specified | |
| EfficientNet-B7 features 16x16x2560 | 13, Fig. 8 | `models/hybrid.py` | paper_specified | torchvision gives 17x17; adaptive pooling to 16: assumption |
| Patch merging | 13 | `models/patch_merge.py` | paper_specified | output width 256: assumption |
| W-MSA, 4x4 windows | 13 | `models/window_attention.py` `SwinBlock(shift=0)` | paper_specified | heads 8, relative bias, MLP 4x: assumption |
| SW-MSA, shifted windows | 13 | `SwinBlock(shift=2)` + `shifted_window_mask` | paper_specified | |
| LSTM after attention | 13-14 | `HybridNet.lstm` | paper_specified | spatial row-major token order, hidden 128, last-step readout: assumption |
| Dropout 0.5, BN, early stopping on val loss | 17 | `training/engine.py` | paper_specified | patience 10: assumption |
| Adam, lr 1e-3, batch 32, 50 epochs | 14, Table 10 | `configs/base.yaml` | paper_specified | |
| SGD / RMSprop / Adam / Nadam comparison | 14 | `training/optimizers.py`, `ablation.extensions` | paper_specified | SGD momentum 0.9: assumption; article prints no results |
| KNN k=3, k=10 | 15, Tables 3-4 | `models/knn.py` | paper_specified | colour-histogram features: assumption |
| AlexNet, VGG16, VGG19, EfficientNet-B7 (ImageNet) | Table 10 | `models/backbones.py` | paper_specified | head replacement and fine-tuning depth: assumption |
| ResNet50 | 18 (prose) | `resnet50` (supplemental, not primary) | extension | absent from all tables |
| Precision / recall / F1 / accuracy | 15-18 | `evaluation/metrics.py` | paper_specified | |
| ROC AUC 1.00 / 0.998 | 20 | `evaluation/roc.py` | paper_specified | article cites Fig. 13, which shows training curves |
| Confusion matrices | Figs. 11-12 | `metrics.confusion`, `visualization/plots.py` | paper_specified | |
| Grad-CAM | 19-21 | `explainability/gradcam.py` | paper_specified | randomization sanity check: extension |
| Ablation (Tables 8-9) | 23-24 | `evaluation/ablation.py` | paper_specified | single-factor chains: extension |
| Confidence intervals, McNemar, Cochran Q, Holm | none | `evaluation/statistics.py`, `evaluation/compare.py` | extension | |
| Calibration (Brier, ECE) | none | `evaluation/calibration.py` | extension | |
| Near-duplicate grouping | none | `data/duplicates.py` | extension | |
| Published-number audit | none | `evaluation/audit.py` | extension | |

## Published values

All numbers transcribed from the article are in `references/`:

* `published_claims.csv` - one row per claim, fields
  `source_page,source_item,model,metric,value,unit,cohort,notes`, `null` where missing.
* `published_tables.json` - Tables 3-10 verbatim, the Fig. 11 binary confusion
  counts, the legible Fig. 12 matrices, and Fig. 13 / Fig. 6 readings, each with
  a legibility confidence.

Measured outputs never read from these files except to place a published value
next to a measured one in a column labelled as such.
