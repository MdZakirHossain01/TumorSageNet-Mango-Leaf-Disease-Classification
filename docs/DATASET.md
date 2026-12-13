# Dataset

## Status: `BLOCKED_NO_ORIGINAL_DATA`

The article's data availability statement reads: *"The data can be obtained
from the corresponding author on request."* No public download link exists,
and none is invented here. The original images were **not** available when
this repository was built, so no `MEASURED` result exists.

To request the data, contact the corresponding author (Shashi Kant) through
the address given on the article page
(<https://doi.org/10.1038/s41598-026-40944-2>). Ask for:

1. the images exactly as used for training and evaluation, with their class folders;
2. the train / validation / test assignment of every image (or the seed and code that produced it);
3. any grouping information: which images come from the same leaf, tree, orchard or capture session;
4. whether augmented copies were generated before or after the split;
5. the redistribution terms (this repository will not publish the images without them).

## What the article says about the data

| Item | Article | Page |
|---|---|---|
| Images | 800 "high-resolution" mango leaf images | 1, 6 |
| Location | Rajshahi region, Bangladesh | 1, 6 |
| Camera | Canon EOS 250D, 18-55 mm lens, 6000 x 4000 JPEG | 6 |
| Classes at acquisition | 6 diseases (Anthracnose, Bacterial Canker, Gall Midge, Die Back, Powdery Mildew, Sooty Mould) | 6 |
| Classes in all result tables | 8 (adds Healthy and Cutting Weevil) | 15-21 |
| Split | 70 / 20 / 10 train / validation / test (p6, p17); 75 / 25 in the algorithm on p11 | 6, 11, 17 |
| Model input | 224 x 224; 528 x 528 for EfficientNet-B7 and the hybrid | 6, 12, 24 |

These statements disagree in several places (class count, split, cohort size
behind each table); see `docs/REPRODUCTION_LIMITATIONS.md` and
`reports/published_reference/paper_discrepancies.csv`.

## Open provenance question

The eight class names used in every result table are identical to those of
the public **MangoLeafBD** dataset (Ahmed S. I. et al., *Data in Brief* 47,
108941, 2023, <https://doi.org/10.1016/j.dib.2023.108941>; data
<https://doi.org/10.17632/hxsnvwty3r.1>, CC BY-NC 3.0), which has 4,000
240 x 320 images collected in Dhaka, Savar, Rajbari and Nilphamari with a
Samsung Galaxy S7 Edge. The images plotted in the article's Fig. 6 also span
roughly 320 x 240 pixels rather than 6000 x 4000.

This does **not** establish that any image is shared. It is a question for the
authors, recorded so that a reader is not left to discover it alone.
MangoLeafBD is never substituted for the original data in this repository.

## Expected layout once authorised data arrives

```
data/raw/                      # not tracked by Git
  Anthracnose/  *.jpg
  Bacterial Canker/
  Cutting Weevil/
  Die Back/
  Gall Midge/
  Healthy/
  Powdery Mildew/
  Sooty Mould/
```

Folder names are matched case- and separator-insensitively
(`Sooty_Mould` == `sooty mould`).

```bash
tumorsagenet manifest --root data/raw --out data/manifest.csv --classes 8
tumorsagenet audit-data --manifest data/manifest.csv --root data/raw --out reports/data_audit.json
tumorsagenet split --manifest data/manifest.csv --fractions 0.7,0.2,0.1 --seed 42
```

`manifest` hashes every file (SHA-256), rejects unreadable or oversized
images, refuses paths that escape the data root, and groups near-duplicates
(rotation- and flip-invariant difference hash, Hamming distance <= 6) into
`duplicate_group`. `split` keeps every group (leaf, tree, session, duplicate)
inside one partition and stratifies by class; `verify_split` fails the run if
an identical file or a group crosses partitions. If the authors supply their
own split, put it in the `split` column and skip the `split` command.

`audit-data` reports how many images carry EXIF and GPS metadata. Strip both
before any redistribution.

## Manifest schema

See `data/manifest.example.csv`. Columns:

| Column | Meaning |
|---|---|
| `sample_id` | `<class-slug>-<first 12 hex of SHA-256>` |
| `relative_path` | path under the data root |
| `label`, `class_id` | class name and index (alphabetical order of the 8 reference classes) |
| `sha256`, `width`, `height` | file hash and pixel size |
| `source` | `authorized_original`, `external:<name>` or `synthetic_fixture` |
| `orchard_id`, `tree_id`, `leaf_id`, `session_id` | grouping keys, empty when unknown |
| `duplicate_group` | near-duplicate cluster id |
| `split` | `train`, `val` or `test` |
| `is_augmented`, `parent_id` | stored augmented copies inherit their parent's split and must be training images |

## External datasets

`configs/external_dataset.example.yaml` shows how to run on a public dataset.
Such runs are stamped `EXTERNAL_DATASET`, written to `reports/runs/external/`,
and never placed next to the article's numbers. MangoLeafBD contains zoom and
rotation copies of the same leaf, so duplicate grouping before splitting is
mandatory; without it, test accuracy is inflated by near-identical images.
