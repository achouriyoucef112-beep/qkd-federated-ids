"""Baseline classifiers for comparison with the proposed framework.

Provides classical machine-learning baselines (scikit-learn) and a simple
feed-forward neural network (PyTorch), all exposing a uniform
``fit`` / ``predict`` / ``predict_proba`` interface so they can be evaluated
with the same metrics as the proposed model.
"""
from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.utils.metrics import validation_score

PROPOSED = "Proposed (federated)"    # the proposed model's row in every table


def get_classical_models(seed: int = 42, heavy: bool = False) -> Dict[str, object]:
    """Return a dict of scikit-learn baseline classifiers.

    Set ``heavy=True`` to also include KNN and a linear SVM, which are slower
    on large datasets (and the linear SVM does not provide AUC).
    """
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.tree import DecisionTreeClassifier

    models: Dict[str, object] = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed),
        "HistGB": HistGradientBoostingClassifier(random_state=seed),
        "Gaussian NB": GaussianNB(),
    }
    if heavy:
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.svm import LinearSVC

        models["KNN"] = KNeighborsClassifier(n_jobs=-1)
        models["Linear SVM"] = LinearSVC(random_state=seed)  # no predict_proba -> AUC = NaN
    return models


def tuning_grid(name: str, seed: int) -> List[Tuple[str, object]]:
    """Candidates of the tuned tree baselines, compared on the validation split."""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

    if name == "Random Forest":
        return [(f"max_features={f}, min_samples_leaf={m}",
                 RandomForestClassifier(n_estimators=300, max_features=f, min_samples_leaf=m, n_jobs=-1,
                                        random_state=seed)) for f in ("sqrt", 0.2) for m in (1, 2)]
    if name == "HistGB":
        return [(f"learning_rate={lr}, max_leaf_nodes={n}",
                 HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=n, max_iter=300,
                                                early_stopping=False, random_state=seed))
                for lr in (0.05, 0.1) for n in (31, 63)]
    raise ValueError(name)


class FederatedForest:
    """Each client grows trees on its own flows; the server pools the trees (soft vote)."""

    def __init__(self, num_classes: int, n_estimators: int = 100, seed: int = 42) -> None:
        self.num_classes, self.n_estimators, self.seed = num_classes, n_estimators, seed
        self.forests: list = []

    def fit_clients(self, clients) -> "FederatedForest":
        from sklearn.ensemble import RandomForestClassifier

        per_client = max(1, self.n_estimators // len(clients))
        self.forests = [RandomForestClassifier(n_estimators=per_client, n_jobs=-1, random_state=self.seed + i)
                        .fit(X, y) for i, (X, y) in enumerate(clients)]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros((len(X), self.num_classes))
        for f in self.forests:
            out[:, f.classes_] += f.predict_proba(X) / len(self.forests)     # a client may lack a class
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(1)


def federated_mlp_fn(input_dim: int, num_classes: int, hidden: int = 128):
    """The MLP baseline's network, to be trained by ``FederatedTrainer``."""
    import torch.nn as nn

    def model_fn():
        net = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                            nn.Linear(hidden, num_classes))
        net.head_blend, net.aux_normal_index = 0.0, -1
        return net
    return model_fn


class MLPBaseline:
    """A simple PyTorch multilayer perceptron baseline (centralized training).

    Mirrors the scikit-learn API (``fit`` / ``predict`` / ``predict_proba``)
    so it can be evaluated through the same path as the classical baselines.
    Given a validation split, it keeps the weights of the best validation epoch
    and stops after ``patience`` epochs without improvement, as the proposed model
    selects its best round on the same split.
    """

    def __init__(
        self,
        num_classes: int,
        hidden: int = 128,
        epochs: int = 30,
        batch_size: int = 128,
        lr: float = 1e-3,
        device: str = "cpu",
        seed: int = 42,
        patience: int = 5,
    ) -> None:
        self.num_classes = num_classes
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = device
        self.seed = seed
        self.patience = patience
        self.best_epoch: int = 0
        self.model = None

    def _build(self, input_dim: int):
        import torch.nn as nn

        return nn.Sequential(
            nn.Linear(input_dim, self.hidden), nn.ReLU(),
            nn.Linear(self.hidden, self.hidden), nn.ReLU(),
            nn.Linear(self.hidden, self.num_classes),
        )

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None) -> "MLPBaseline":
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.seed)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        self.model = self._build(X.shape[1]).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()
        loader = DataLoader(
            TensorDataset(torch.tensor(X), torch.tensor(y)),
            batch_size=self.batch_size, shuffle=True,
        )
        has_val = X_val is not None and y_val is not None and len(y_val) > 0
        best_score, best_state = (-1.0, -np.inf), None
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad()
                loss = criterion(self.model(xb), yb)
                loss.backward()
                opt.step()
            if has_val:
                score = validation_score(y_val, self.predict_proba(X_val))
                if score > best_score:
                    best_score, self.best_epoch = score, epoch
                    best_state = copy.deepcopy(self.model.state_dict())
                elif epoch - self.best_epoch >= self.patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch

        assert self.model is not None, "Call fit() before predict()."
        X = np.asarray(X, dtype=np.float32)
        self.model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 1024):
                xb = torch.tensor(X[i: i + 1024], device=self.device)
                out.append(torch.softmax(self.model(xb), dim=1).cpu().numpy())
        return np.concatenate(out, axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)
