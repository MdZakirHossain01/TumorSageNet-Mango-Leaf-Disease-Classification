# data/

Nothing in this folder except this file and `manifest.example.csv` is tracked
by Git. Images, manifests built from real data and external datasets stay local.

* `raw/` - authorised original images, one folder per class (see `docs/DATASET.md`).
* `manifest.csv` - written by `tumorsagenet manifest`, then filled by `tumorsagenet split`.
* `external/` - optional public datasets for `EXTERNAL_DATASET` runs.

The original images are available only on request from the article's
corresponding author. Do not commit them, and strip EXIF/GPS metadata before
sharing any image (`tumorsagenet audit-data` counts both).
