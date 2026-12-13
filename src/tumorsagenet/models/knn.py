"""K-nearest-neighbour baselines (k = 3 and k = 10, paper p15, Tables 3-4).

The paper does not say what KNN was fitted on. Two documented feature options:

* ``color_hist`` (default): per-channel 32-bin histograms plus channel mean and
  standard deviation in the configured colour space, on a 128 px resize.
* ``pixels``: flattened 32x32 RGB pixels.

Both are standardised with a scaler fitted on the training split only. A
third, separately named ablation fits KNN on CNN embeddings
(``fit_features``/``predict_proba_features``).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..data.transforms import CHANNEL_SCALE, resize, to_color_space


def color_histogram_features(rgb: np.ndarray, color_space: str = "rgb", bins: int = 32,
                             size: int = 128) -> np.ndarray:
    img = to_color_space(resize(rgb, size), color_space).astype(np.float32)
    feats = []
    for ch, scale in enumerate(CHANNEL_SCALE[color_space]):
        hist, _ = np.histogram(img[..., ch], bins=bins, range=(0, scale))
        feats.append(hist / max(hist.sum(), 1))
    flat = img.reshape(-1, 3) / np.array(CHANNEL_SCALE[color_space], dtype=np.float32)
    feats += [flat.mean(axis=0), flat.std(axis=0)]
    return np.concatenate(feats).astype(np.float32)


def pixel_features(rgb: np.ndarray, size: int = 32) -> np.ndarray:
    return (resize(rgb, size).astype(np.float32) / 255.0).reshape(-1)


class KNNClassifier:
    def __init__(self, k: int, num_classes: int, feature: str = "color_hist",
                 color_space: str = "rgb", bins: int = 32) -> None:
        if feature not in ("color_hist", "pixels"):
            raise ValueError("feature must be 'color_hist' or 'pixels'")
        self.k, self.num_classes, self.feature = k, num_classes, feature
        self.color_space, self.bins = color_space, bins
        self.pipe = Pipeline([("scale", StandardScaler()),
                              ("knn", KNeighborsClassifier(n_neighbors=k))])

    def featurise(self, images: Iterable[np.ndarray]) -> np.ndarray:
        if self.feature == "color_hist":
            return np.stack([color_histogram_features(im, self.color_space, self.bins) for im in images])
        return np.stack([pixel_features(im) for im in images])

    def fit_features(self, x: np.ndarray, y: np.ndarray) -> KNNClassifier:
        if len(x) < self.k:
            raise ValueError(f"k={self.k} exceeds the {len(x)} training samples")
        self.pipe.fit(x, y)
        return self

    def predict_proba_features(self, x: np.ndarray) -> np.ndarray:
        """Probabilities for all K classes, including classes absent from training."""
        proba = self.pipe.predict_proba(x)
        full = np.zeros((len(x), self.num_classes), dtype=np.float64)
        full[:, self.pipe.named_steps["knn"].classes_.astype(int)] = proba
        return full

    def fit(self, images: Iterable[np.ndarray], y: np.ndarray) -> KNNClassifier:
        return self.fit_features(self.featurise(images), np.asarray(y))

    def predict_proba(self, images: Iterable[np.ndarray]) -> np.ndarray:
        return self.predict_proba_features(self.featurise(images))
