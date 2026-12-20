"""Target-aware piecewise-linear encoding (PLE) of continuous features.

Gorishniy, Rubachev & Babenko, "On Embeddings for Numerical Features in
Tabular Deep Learning", NeurIPS 2022.

Every continuous column x is split into bins [b_0, b_1), ..., [b_{T-1}, b_T]
whose edges are learned by a shallow decision tree fitted on (x, y) of the
TRAINING split. A value is encoded as a T-dimensional vector

    e_t(x) = clip((x - b_{t-1}) / (b_t - b_{t-1}), 0, 1)

i.e. "how far x has progressed through bin t". This gives a neural network
the same threshold-style view of a numeric counter (bytes, packets, duration)
that tree ensembles exploit, while staying continuous and differentiable.
It is one of the two branches of the hybrid feature-extraction stage
(the other one is the CNN-AE latent code).
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np


class PiecewiseLinearEncoder:
    def __init__(self, n_bins: int = 64, min_samples_leaf: int = 50, seed: int = 0) -> None:
        self.n_bins = n_bins
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self.columns: List[int] = []
        self.edges: List[np.ndarray] = []

    def fit(self, X: np.ndarray, y: Optional[np.ndarray], columns: Sequence[int]) -> "PiecewiseLinearEncoder":
        from sklearn.tree import DecisionTreeClassifier

        self.columns, self.edges = [], []
        for j in columns:
            x = X[:, j].astype(np.float64)
            if np.unique(x[: min(len(x), 200000)]).size <= 2:
                continue
            if y is not None:
                tree = DecisionTreeClassifier(max_leaf_nodes=self.n_bins,
                                              min_samples_leaf=self.min_samples_leaf,
                                              random_state=self.seed).fit(x[:, None], y)
                thr = tree.tree_.threshold[tree.tree_.feature >= 0]
            else:
                thr = np.quantile(x, np.linspace(0, 1, self.n_bins + 1)[1:-1])
            e = np.unique(np.concatenate([[x.min()], np.sort(thr), [x.max()]]))
            if e.size >= 2:
                self.columns.append(int(j))
                self.edges.append(e.astype(np.float32))
        return self

    @property
    def out_dim(self) -> int:
        return int(sum(len(e) - 1 for e in self.edges))

    def transform(self, X: np.ndarray) -> np.ndarray:
        parts = []
        for j, e in zip(self.columns, self.edges):
            lo, hi = e[:-1], e[1:]
            v = (X[:, j:j + 1] - lo[None, :]) / np.maximum(hi - lo, 1e-9)[None, :]
            parts.append(np.clip(v, 0.0, 1.0).astype(np.float32))
        if not parts:
            return np.zeros((len(X), 0), dtype=np.float32)
        return np.concatenate(parts, axis=1)
