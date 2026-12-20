"""Client-side local memory for memory-augmented inference (kNN-Per).

Marfoq, Neglia, Vidal, Kameni & Kameni, "Personalized Federated Learning
through Local Memorization", ICML 2022.

After federated training, every client encodes its OWN training flows with the
global model (penultimate, layer-normalised representation) and keeps them in a
local datastore. At inference time a flow observed by client ``c`` is
classified by interpolating the global model with a k-nearest-neighbour
estimate computed on client ``c``'s datastore only:

    p(y | x) = (1 - lam) * p_global(y | x) + lam * p_kNN^c(y | x)

    p_kNN^c(y | x) proportional to  sum_{j in kNN_c(x)} exp(-||h(x) - h_j||^2 / tau) [y_j = y]

No raw data, embedding or label ever leaves a client: the datastore is purely
local, so the FL privacy model and the QKD-secured channel are unchanged. The
memory restores the fine-grained, instance-level decision structure (near
duplicate flows differing only in timing) that a single smooth global network
tends to average out. ``lam``, ``k`` and ``tau`` are chosen on the validation
split.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.utils.metrics import validation_score


def embed(model, X: np.ndarray, device: str = "cpu", batch_size: int = 4096) -> np.ndarray:
    """Penultimate representation of the (clean, t = 0) input."""
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.tensor(X[i: i + batch_size], dtype=torch.float32, device=device)
            t = torch.zeros(len(xb), dtype=torch.long, device=device)
            out.append(model._features(xb, t).cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


def global_proba(model, X: np.ndarray, device: str = "cpu", batch_size: int = 4096) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.tensor(X[i: i + batch_size], dtype=torch.float32, device=device)
            out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out, axis=0)


class LocalMemory:
    """kNN datastore of one client (embeddings + labels of its own data)."""

    def __init__(self, H: np.ndarray, y: np.ndarray, num_classes: int, k_max: int = 32) -> None:
        import torch

        self.H = torch.tensor(H, dtype=torch.float32)
        self.sq = (self.H ** 2).sum(1)
        self.y = torch.tensor(y, dtype=torch.long)
        self.num_classes = num_classes
        self.k_max = min(k_max, len(y))

    def neighbours(self, Q: np.ndarray, chunk: int = 2048) -> Tuple[np.ndarray, np.ndarray]:
        """Squared distances and labels of the k_max nearest stored flows."""
        import torch

        ds, ls = [], []
        for i in range(0, len(Q), chunk):
            q = torch.tensor(Q[i: i + chunk], dtype=torch.float32)
            d = (q ** 2).sum(1, keepdim=True) - 2.0 * q @ self.H.T + self.sq[None, :]
            val, idx = torch.topk(d, self.k_max, dim=1, largest=False)
            ds.append(val.clamp_min(0).numpy())
            ls.append(self.y[idx].numpy())
        return np.concatenate(ds), np.concatenate(ls)


def knn_proba(dist: np.ndarray, labels: np.ndarray, k: int, tau: float, num_classes: int) -> np.ndarray:
    d, l = dist[:, :k], labels[:, :k]
    w = np.exp(-(d - d.min(axis=1, keepdims=True)) / max(tau, 1e-8))
    p = np.zeros((len(d), num_classes), dtype=np.float64)
    for c in range(num_classes):
        p[:, c] = (w * (l == c)).sum(1)
    return p / np.maximum(p.sum(1, keepdims=True), 1e-12)


class MemoryAugmentedClassifier:
    """Global model + per-client kNN memories (inference-time personalisation)."""

    def __init__(self, model, client_X: Sequence[np.ndarray], client_y: Sequence[np.ndarray],
                 num_classes: int, device: str = "cpu", k_max: int = 32) -> None:
        self.model = model
        self.device = device
        self.num_classes = num_classes
        self.memories = [LocalMemory(embed(model, X, device), y, num_classes, k_max)
                         for X, y in zip(client_X, client_y)]
        self.lam, self.k, self.tau = 0.0, 8, 1.0

    def _assign(self, n: int, seed: int) -> np.ndarray:
        """Which client observes each evaluation flow (uniform, IID)."""
        return np.random.default_rng(seed).integers(0, len(self.memories), size=n)

    def _parts(self, X: np.ndarray, seed: int):
        H = embed(self.model, X, self.device)
        pg = global_proba(self.model, X, self.device)
        owner = self._assign(len(X), seed)
        k_max = max(m.k_max for m in self.memories)
        D = np.zeros((len(X), k_max), dtype=np.float32)
        L = np.zeros((len(X), k_max), dtype=np.int64)
        for c, mem in enumerate(self.memories):
            idx = np.where(owner == c)[0]
            if len(idx):
                d, l = mem.neighbours(H[idx])
                D[idx, : d.shape[1]], L[idx, : l.shape[1]] = d, l
        return pg, D, L

    def fit_hyperparams(self, X_val: np.ndarray, y_val: np.ndarray, metric: str = "f1", seed: int = 0,
                        lams=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7),
                        ks=(1, 4, 8, 16, 32), taus=(0.1, 0.3, 1.0, 3.0)) -> Dict:
        """Grid search of (lam, k, tau) with the validation criterion used for every other choice."""
        pg, D, L = self._parts(X_val, seed)
        score0 = validation_score(y_val, pg, metric)
        best = (score0, 0.0, self.k, self.tau)
        for k in ks:
            if k > D.shape[1]:
                continue
            for tau in taus:
                pk = knn_proba(D, L, k, tau, self.num_classes)
                for lam in lams:
                    if lam == 0.0:
                        continue
                    score = validation_score(y_val, (1 - lam) * pg + lam * pk, metric)
                    if score > best[0]:
                        best = (score, lam, k, tau)
        (self.lam, self.k, self.tau) = best[1:]
        return {"lam": self.lam, "k": self.k, "tau": self.tau,
                f"val_{metric}_without": score0[0], f"val_{metric}": best[0][0]}

    def predict_proba(self, X: np.ndarray, seed: int = 1) -> np.ndarray:
        pg, D, L = self._parts(X, seed)
        if self.lam <= 0:
            return pg
        pk = knn_proba(D, L, self.k, self.tau, self.num_classes)
        return (1 - self.lam) * pg + self.lam * pk

    def predict(self, X: np.ndarray, seed: int = 1) -> np.ndarray:
        return self.predict_proba(X, seed).argmax(1)
