"""VAE-based data balancing.

Trains a single Conditional VAE on the (training) data, then synthesizes new
examples for every minority class until it reaches ``target_ratio`` x the size
of the majority class. Applied to the TRAIN split only.

Two sampling strategies are available:

* ``prior``   -- z ~ N(0, temperature^2 I), decoded with the class condition
                 (classic CVAE generation).
* ``posterior`` (default) -- *latent-neighbourhood* oversampling: a real
                 minority sample is encoded to q(z|x, y) = N(mu, sigma^2), a
                 new latent is drawn as z = mu + temperature * sigma * eps and
                 decoded. Synthetic samples therefore stay on the data manifold
                 of the minority class (a VAE analogue of SMOTE that interpolates
                 in a learned latent space instead of the raw feature space),
                 which yields markedly more realistic samples than prior
                 sampling on sparse one-hot network-flow features.

Decoded one-hot blocks (categorical columns such as proto / service /
conn_state) are snapped to a single valid category so that every synthetic
flow is a syntactically valid record.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from src.models.vae import CVAE, cvae_loss


def _onehot(y, num_classes: int, device):
    import torch

    return torch.eye(num_classes, device=device)[y]


class VAEBalancer:
    def __init__(
        self,
        num_classes: int,
        latent_dim: int = 32,
        hidden_dims: Sequence[int] = (256, 128),
        epochs: int = 30,
        batch_size: int = 128,
        lr: float = 1e-3,
        beta: float = 1.0,
        sampling: str = "posterior",
        temperature: float = 0.5,
        target_ratio: float = 1.0,
        onehot_groups=None,
        device: str = "cpu",
        logger=None,
    ) -> None:
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.hidden_dims = tuple(hidden_dims)
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.beta = beta
        self.sampling = sampling
        self.temperature = temperature
        self.target_ratio = target_ratio
        self.onehot_groups = onehot_groups
        self.device = device
        self.logger = logger
        self.model: CVAE | None = None
        self.loss_history: list[float] = []      # per-epoch training loss
        self.counts_before: np.ndarray | None = None
        self.counts_after: np.ndarray | None = None
        self.is_synthetic: np.ndarray | None = None   # mask over the returned rows
        self.source_index: np.ndarray | None = None   # real row each returned row is (or was decoded from)
        self._picked: list[np.ndarray] = []

    def _log(self, msg: str) -> None:
        (self.logger.info if self.logger else print)(msg)

    def _train(self, X: np.ndarray, y: np.ndarray) -> None:
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        input_dim = X.shape[1]
        self.model = CVAE(input_dim, self.num_classes, self.latent_dim, self.hidden_dims).to(
            self.device
        )
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(self.epochs, 1),
                                                           eta_min=self.lr * 0.05)
        ds = TensorDataset(
            torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)
        )
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        self.model.train()
        self.loss_history = []
        for epoch in range(1, self.epochs + 1):
            running = 0.0
            # KL warm-up over the first 20% of epochs avoids posterior collapse
            warm = min(1.0, epoch / max(1.0, 0.2 * self.epochs))
            for xb, yb in loader:
                xb = xb.to(self.device)
                yh = _onehot(yb.to(self.device), self.num_classes, self.device)
                opt.zero_grad()
                recon, mu, logvar = self.model(xb, yh)
                loss = cvae_loss(recon, xb, mu, logvar, beta=self.beta * warm)
                loss.backward()
                opt.step()
                running += float(loss.item())
            sched.step()
            epoch_loss = running / len(loader)
            self.loss_history.append(epoch_loss)
            if epoch == 1 or epoch % 10 == 0 or epoch == self.epochs:
                self._log(f"  [VAE] epoch {epoch}/{self.epochs} loss={epoch_loss:.4f}")

    def _generate(self, cls: int, n: int, X_cls: np.ndarray | None = None) -> np.ndarray:
        import torch

        assert self.model is not None
        self.model.eval()
        out = []
        self._picked = []
        remaining = n
        bs = max(self.batch_size, 1024)
        with torch.no_grad():
            while remaining > 0:
                b = min(bs, remaining)
                yh = _onehot(
                    torch.full((b,), cls, dtype=torch.long, device=self.device),
                    self.num_classes,
                    self.device,
                )
                if self.sampling == "posterior" and X_cls is not None and len(X_cls):
                    pick = np.random.randint(0, len(X_cls), size=b)
                    self._picked.append(pick)
                    xb = torch.tensor(X_cls[pick], dtype=torch.float32, device=self.device)
                    mu, logvar = self.model.encode(xb, yh)
                    z = mu + self.temperature * torch.exp(0.5 * logvar) * torch.randn_like(mu)
                else:
                    z = self.temperature * torch.randn(b, self.latent_dim, device=self.device)
                samples = self.model.decode(z, yh).cpu().numpy()
                out.append(samples)
                remaining -= b
        return np.concatenate(out, axis=0)[:n]

    def _snap(self, S: np.ndarray) -> np.ndarray:
        """Turn every decoded one-hot block into a valid category (argmax -> 1, rest 0)."""
        if not self.onehot_groups:
            return S
        for g in self.onehot_groups:
            block = S[:, g]
            hot = block.argmax(axis=1)
            new = np.zeros_like(block)
            new[np.arange(len(S)), hot] = 1.0
            S[:, g] = new
        return S

    def fit_resample(self, X: np.ndarray, y: np.ndarray, y_aux: Optional[np.ndarray] = None):
        """Return (X_bal, y_bal) or, when ``y_aux`` is given, (X_bal, y_bal, y_aux_bal).

        Synthetic rows inherit the auxiliary label of their class when that
        class maps to a single auxiliary value (e.g. normal -> "normal");
        otherwise they get -100 (ignored by the auxiliary loss).
        """
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)

        counts = np.bincount(y, minlength=self.num_classes)
        n_target = int(round(self.target_ratio * counts.max()))
        self.counts_before = counts.copy()
        self._log(f"[VAE balancing] class counts before: {counts.tolist()} -> target {n_target} "
                  f"(sampling={self.sampling}, T={self.temperature})")
        self._train(X, y)

        X_parts, y_parts = [X], [y]
        a_parts = [np.asarray(y_aux, dtype=np.int64)] if y_aux is not None else None
        src_parts = [np.arange(len(X))]
        for cls in range(self.num_classes):
            need = n_target - int(counts[cls])
            if need <= 0 or counts[cls] == 0:
                continue
            synth = self._snap(self._generate(cls, need, X[y == cls]).astype(np.float32))
            X_parts.append(synth)
            members = np.where(y == cls)[0]
            src_parts.append(members[np.concatenate(self._picked)] if self._picked
                             else np.random.choice(members, size=need))     # prior sampling: no parent flow
            y_parts.append(np.full(need, cls, dtype=np.int64))
            if a_parts is not None:
                vals = np.unique(np.asarray(y_aux)[y == cls])
                a_parts.append(np.full(need, int(vals[0]) if len(vals) == 1 else -100, dtype=np.int64))
            self._log(f"  generated {need} synthetic samples for class {cls}")

        X_bal = np.concatenate(X_parts, axis=0)
        y_bal = np.concatenate(y_parts, axis=0)
        synthetic = np.zeros(len(X_bal), dtype=bool)
        synthetic[len(X):] = True

        order = np.random.permutation(len(X_bal))
        X_bal, y_bal = X_bal[order], y_bal[order]
        self.is_synthetic = synthetic[order]
        self.source_index = np.concatenate(src_parts)[order]
        self.counts_after = np.bincount(y_bal, minlength=self.num_classes)
        self._log(f"[VAE balancing] class counts after:  {self.counts_after.tolist()}")
        if a_parts is not None:
            return X_bal, y_bal, np.concatenate(a_parts, axis=0)[order]
        return X_bal, y_bal
