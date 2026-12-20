"""Hybrid feature extraction: CNN-autoencoder latent code + PLE.

Fits the 1D-CNN autoencoder with a reconstruction objective (optionally
regularised by an auxiliary classification loss -> supervised AE), then
exposes the encoder bottleneck as latent features ``z``.

A second branch encodes every continuous column with target-aware
piecewise-linear encoding (``src/features/ple.py``), giving the neural
classifier threshold-like views of heavy-tailed traffic counters.

With ``fusion=True`` the output is ``[x, PLE(x), z]``: the learned
representations *add* structure on top of the original features instead of
replacing them, so no information is lost by the compression. With
``fusion=False`` only ``z`` is returned (the original v1 behaviour).
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from src.features.ple import PiecewiseLinearEncoder
from src.models.cnn_autoencoder import CNN1DAutoencoder


class CNNFeatureExtractor:
    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 64,
        channels: Sequence[int] = (32, 64),
        epochs: int = 30,
        batch_size: int = 128,
        lr: float = 1e-3,
        supervised_weight: float = 0.0,
        fusion: bool = True,
        ple_bins: int = 64,
        num_classes: int = 2,
        device: str = "cpu",
        logger=None,
    ) -> None:
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.channels = tuple(channels)
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.supervised_weight = supervised_weight
        self.fusion = fusion
        self.ple_bins = ple_bins
        self.ple: Optional[PiecewiseLinearEncoder] = None
        self.num_classes = num_classes
        self.device = device
        self.logger = logger
        self.model: CNN1DAutoencoder | None = None
        self.loss_history: list[float] = []      # per-epoch reconstruction MSE
        self.total_loss_history: list[float] = []
        self._zmin: Optional[np.ndarray] = None
        self._zmax: Optional[np.ndarray] = None

    def _log(self, msg: str) -> None:
        (self.logger.info if self.logger else print)(msg)

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None,
            continuous_cols: Optional[Sequence[int]] = None) -> "CNNFeatureExtractor":
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, TensorDataset

        X = np.asarray(X, dtype=np.float32)
        supervised = self.supervised_weight > 0 and y is not None
        self.model = CNN1DAutoencoder(
            self.input_dim, self.latent_dim, self.channels,
            num_classes=self.num_classes if supervised else 0,
        ).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(self.epochs, 1),
                                                           eta_min=self.lr * 0.05)
        criterion = nn.MSELoss()
        tensors = [torch.tensor(X, dtype=torch.float32)]
        if supervised:
            tensors.append(torch.tensor(np.asarray(y), dtype=torch.long))
        loader = DataLoader(TensorDataset(*tensors), batch_size=self.batch_size, shuffle=True)

        self.model.train()
        self.loss_history, self.total_loss_history = [], []
        for epoch in range(1, self.epochs + 1):
            running, running_tot = 0.0, 0.0
            for batch in loader:
                xb = batch[0].to(self.device)
                opt.zero_grad()
                recon, z = self.model(xb)
                rec = criterion(recon, xb)
                loss = rec
                if supervised:
                    yb = batch[1].to(self.device)
                    loss = rec + self.supervised_weight * F.cross_entropy(self.model.cls_head(z), yb)
                loss.backward()
                opt.step()
                running += float(rec.item())
                running_tot += float(loss.item())
            sched.step()
            self.loss_history.append(running / len(loader))
            self.total_loss_history.append(running_tot / len(loader))
            if epoch == 1 or epoch % 10 == 0 or epoch == self.epochs:
                self._log(
                    f"  [CNN-AE] epoch {epoch}/{self.epochs} recon_mse={self.loss_history[-1]:.6f}"
                    + (f" total={self.total_loss_history[-1]:.5f}" if supervised else "")
                )
        z = self._encode(X)
        self._zmin, self._zmax = z.min(axis=0), z.max(axis=0)
        if self.fusion and self.ple_bins and self.ple_bins > 1:
            cols = list(continuous_cols) if continuous_cols is not None else list(range(X.shape[1]))
            self.ple = PiecewiseLinearEncoder(self.ple_bins).fit(X, y, cols)
            self._log(f"  [PLE] {len(self.ple.columns)} continuous columns -> {self.ple.out_dim} dims")
        return self

    def _encode(self, X: np.ndarray) -> np.ndarray:
        import torch

        assert self.model is not None, "Call fit() before transform()."
        self.model.eval()
        feats = []
        bs = max(self.batch_size, 2048)
        with torch.no_grad():
            for i in range(0, len(X), bs):
                xb = torch.tensor(X[i: i + bs], dtype=torch.float32, device=self.device)
                feats.append(self.model.encode(xb).cpu().numpy())
        return np.concatenate(feats, axis=0).astype(np.float32)

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        z = self._encode(X)
        rng = np.maximum(self._zmax - self._zmin, 1e-6)
        z = np.clip((z - self._zmin) / rng, 0.0, 1.0).astype(np.float32)
        if not self.fusion:
            return z
        parts = [X] + ([self.ple.transform(X)] if self.ple is not None else []) + [z]
        return np.concatenate(parts, axis=1).astype(np.float32)

    # --- saving: plain tensors and numbers only, so torch.load(weights_only=True) can read it back
    def to_state(self) -> dict:
        import torch

        return {
            "args": {"input_dim": self.input_dim, "latent_dim": self.latent_dim, "channels": list(self.channels),
                     "batch_size": self.batch_size, "fusion": self.fusion, "ple_bins": self.ple_bins,
                     "num_classes": self.num_classes},
            "supervised": self.model.cls_head is not None,
            "weights": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "zmin": torch.tensor(self._zmin), "zmax": torch.tensor(self._zmax),
            "ple": None if self.ple is None else {"columns": list(self.ple.columns),
                                                  "edges": [torch.tensor(e) for e in self.ple.edges]}}

    @classmethod
    def from_state(cls, state: dict, device: str = "cpu") -> "CNNFeatureExtractor":
        ext = cls(**state["args"], device=device)
        ext.model = CNN1DAutoencoder(ext.input_dim, ext.latent_dim, ext.channels,
                                     num_classes=ext.num_classes if state["supervised"] else 0).to(device)
        ext.model.load_state_dict(state["weights"])
        ext._zmin, ext._zmax = state["zmin"].numpy(), state["zmax"].numpy()
        if state["ple"] is not None:
            ext.ple = PiecewiseLinearEncoder(ext.ple_bins)
            ext.ple.columns = [int(c) for c in state["ple"]["columns"]]
            ext.ple.edges = [e.numpy() for e in state["ple"]["edges"]]
        return ext

    def fit_transform(self, X: np.ndarray, y: Optional[np.ndarray] = None,
                      continuous_cols: Optional[Sequence[int]] = None) -> np.ndarray:
        return self.fit(X, y, continuous_cols).transform(X)
