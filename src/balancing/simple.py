"""Reference balancing methods for the ablation: random oversampling and class weights."""
from __future__ import annotations

from typing import Optional

import numpy as np


class RandomOversampler:
    """Raise every minority class to ``target_ratio`` x majority size by copying real flows.

    Same interface as ``VAEBalancer`` (the copies are flagged in ``is_synthetic``).
    """

    def __init__(self, num_classes: int, target_ratio: float = 1.0, logger=None) -> None:
        self.num_classes = num_classes
        self.target_ratio = target_ratio
        self.logger = logger
        self.loss_history: list = []
        self.counts_before: Optional[np.ndarray] = None
        self.counts_after: Optional[np.ndarray] = None
        self.is_synthetic: Optional[np.ndarray] = None
        self.source_index: Optional[np.ndarray] = None

    def fit_resample(self, X: np.ndarray, y: np.ndarray, y_aux: np.ndarray):
        counts = np.bincount(y, minlength=self.num_classes)
        target = int(round(self.target_ratio * counts.max()))
        picks = [np.arange(len(y))]
        for cls in range(self.num_classes):
            need = target - int(counts[cls])
            if need > 0 and counts[cls] > 0:
                picks.append(np.random.choice(np.where(y == cls)[0], size=need, replace=True))
        idx = np.concatenate(picks)
        synthetic = np.arange(len(idx)) >= len(y)
        order = np.random.permutation(len(idx))
        idx = idx[order]
        self.source_index, self.is_synthetic = idx, synthetic[order]
        self.counts_before, self.counts_after = counts, np.bincount(y[idx], minlength=self.num_classes)
        (self.logger.info if self.logger else print)(
            f"[Oversampling] class counts {counts.tolist()} -> {self.counts_after.tolist()}")
        return X[idx], y[idx], y_aux[idx]


def balanced_class_weights(counts: np.ndarray) -> np.ndarray:
    """n / (K * n_c), as scikit-learn's class_weight="balanced"; absent classes get 0."""
    counts = np.asarray(counts, dtype=np.float64)
    present = counts > 0
    w = np.zeros_like(counts)
    w[present] = counts.sum() / (present.sum() * counts[present])
    return w
