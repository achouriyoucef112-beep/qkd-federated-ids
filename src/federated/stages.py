"""Federated fitting of the encoders, the CVAE, the CNN-AE and the PLE bins.

With ``federated.stages: federated`` no raw flow, label or embedding is pooled:
every stage below receives the flows of each client separately and only the
quantities listed in ``StageLedger`` cross the client boundary.

    encoders   category counts, row counts, min / max per column (sums, minima and
               maxima are exact, so with min_category_count = 1 the result is
               identical to the encoder fitted on the pooled table)
    CVAE       FedAvg on the weights, one local epoch per round; every client then
               oversamples ITS OWN minority flows with the shared CVAE
    CNN-AE     FedAvg on the weights and batch-norm buffers + min / max of the codes
    PLE        class-conditional histograms per continuous column; the server grows
               the same decision tree on the summed histograms

Counts, extrema and histograms are only sums, minima or maxima over the clients, so a
secure-aggregation protocol could hide the individual contributions. This is NOT
implemented here: the server sees the contribution of each client.
"""
from __future__ import annotations

import io
import json
import math
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.balancing.vae_balancer import VAEBalancer, _onehot
from src.data.dataset import make_loader
from src.data.preprocessing import TabularEncoder, _is_categorical
from src.features.cnn_extractor import CNNFeatureExtractor
from src.features.ple import PiecewiseLinearEncoder
from src.federated.server import fedavg
from src.models.cnn_autoencoder import CNN1DAutoencoder
from src.models.vae import CVAE, cvae_loss


class StageLedger:
    """What every client sends to the server during the federated stages."""

    def __init__(self) -> None:
        self.rows: List[Dict] = []

    def add(self, stage: str, content: str, uses_labels: bool, bytes_per_client: float, rounds: int = 1) -> None:
        self.rows.append({"stage": stage, "sent_by_each_client": content, "derived_from_labels": uses_labels,
                          "rounds": rounds, "bytes_per_client_per_round": int(bytes_per_client),
                          "raw_flows_sent": 0})


def _state_bytes(state: Dict) -> int:
    import torch

    buf = io.BytesIO()
    torch.save(state, buf)
    return buf.getbuffer().nbytes


# ---- encoders ---------------------------------------------------------------------
def fit_encoder(frames: Sequence[pd.DataFrame], ledger: StageLedger, max_categories: int, log_transform: bool,
                frequency_encoding: bool, min_category_count: int = 1) -> TabularEncoder:
    enc = TabularEncoder(max_categories, log_transform, frequency_encoding)
    first = frames[0]
    enc.cat_cols = [c for c in first.columns if any(_is_categorical(f[c]) for f in frames)]
    enc.num_cols = [c for c in first.columns if c not in enc.cat_cols]
    n_rows = sum(len(f) for f in frames)

    sent = 0
    for c in enc.cat_cols:
        merged: Dict[str, int] = {}
        for f in frames:
            local = f[c].astype(str).fillna("__nan__").value_counts()
            local = local[local >= min_category_count].to_dict()     # rare values stay on the client
            sent += len(json.dumps(local))
            for v, k in local.items():
                merged[v] = merged.get(v, 0) + int(k)
        enc._set_vocabulary(c, merged, n_rows)
    ledger.add("encoders", "counts of the category values seen at least "
               f"{min_category_count} times; number of flows", False, sent / len(frames))

    if log_transform:
        for c in enc.num_cols:
            lows, highs = [], []
            for f in frames:
                a = pd.to_numeric(f[c], errors="coerce").fillna(0.0).abs().to_numpy(dtype=np.float64)
                pos = a[a > 0]
                if pos.size:
                    lows.append(pos.min())
                    highs.append(pos.max())
            if lows and (max(highs) / min(lows) > 1e3 or max(highs) > 100.0):
                enc.log_cols.append(c)
                enc.log_offset[c] = float(min(lows)) / 2.0
        ledger.add("encoders", "smallest and largest non-zero magnitude of every numeric column", False,
                   16 * len(enc.num_cols))

    raws = [enc._raw_frame(f) for f in frames]
    enc.columns_ = list(raws[0].columns)
    lo = np.min([r.to_numpy(dtype=np.float32).min(axis=0) for r in raws], axis=0)
    hi = np.max([r.to_numpy(dtype=np.float32).max(axis=0) for r in raws], axis=0)
    enc.scaler.fit(np.stack([lo, hi]))       # Min-Max only depends on the two extrema
    ledger.add("encoders", "minimum and maximum of every encoded column", False, 8 * len(enc.columns_))
    return enc


# ---- FedAvg loop shared by the CVAE and the CNN-AE ----------------------------------
def _fedavg_fit(model, loaders, rounds: int, lr: float, loss_fn: Callable, device: str) -> List[float]:
    """One local Adam epoch per client and round, cosine learning rate over the rounds."""
    import copy

    import torch

    sizes = [len(ld.tensors[0]) for ld in loaders]
    history = []
    for r in range(1, rounds + 1):
        lr_r = lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (r - 1) / max(rounds, 1))))
        states, losses = [], []
        for loader in loaders:
            local = copy.deepcopy(model).to(device).train()
            opt = torch.optim.Adam(local.parameters(), lr=lr_r)
            run = 0.0
            for batch in loader:
                opt.zero_grad()
                loss, shown = loss_fn(local, [b.to(device) for b in batch], r)
                loss.backward()
                opt.step()
                run += float(shown)
            losses.append(run / len(loader))
            states.append({k: v.detach().cpu().clone() for k, v in local.state_dict().items()})
        model.load_state_dict(fedavg(states, sizes))
        history.append(float(np.average(losses, weights=sizes)))
    return history


# ---- CVAE ------------------------------------------------------------------------------
def fit_balancer(X: Sequence[np.ndarray], y: Sequence[np.ndarray], num_classes: int, vae_cfg, onehot_groups,
                 device: str, ledger: StageLedger, logger=None):
    """Returns the shared balancer, the summed class counts and the number of rows each client generates."""
    counts = np.stack([np.bincount(v, minlength=num_classes) for v in y])
    total = counts.sum(axis=0)
    ledger.add("balancing", "number of flows per class", True, 8 * num_classes)
    bal = VAEBalancer(num_classes=num_classes, latent_dim=vae_cfg.latent_dim,
                      hidden_dims=tuple(vae_cfg.hidden_dims), epochs=vae_cfg.epochs,
                      batch_size=vae_cfg.batch_size, lr=vae_cfg.lr, beta=vae_cfg.beta,
                      sampling=vae_cfg.sampling, temperature=vae_cfg.temperature,
                      target_ratio=vae_cfg.target_ratio, onehot_groups=onehot_groups, device=device, logger=logger)
    bal.model = CVAE(X[0].shape[1], num_classes, bal.latent_dim, bal.hidden_dims).to(device)

    def loss_fn(model, batch, r):
        warm = min(1.0, r / max(1.0, 0.2 * bal.epochs))
        recon, mu, logvar = model(batch[0], _onehot(batch[1], num_classes, device))
        loss = cvae_loss(recon, batch[0], mu, logvar, beta=bal.beta * warm)
        return loss, loss.item()

    loaders = [make_loader(a, b, bal.batch_size) for a, b in zip(X, y)]
    bal.loss_history = _fedavg_fit(bal.model, loaders, bal.epochs, bal.lr, loss_fn, device)
    ledger.add("balancing", "CVAE weights", True, _state_bytes(bal.model.state_dict()), bal.epochs)
    bal._log(f"[Fed. CVAE] {bal.epochs} rounds, loss {bal.loss_history[0]:.3f} -> {bal.loss_history[-1]:.3f}")

    # the missing flows of a class are shared in proportion of the real flows each client holds
    target = int(round(bal.target_ratio * total.max()))
    need = np.zeros_like(counts)
    for c in range(num_classes):
        missing = target - int(total[c])
        if missing > 0 and total[c] > 0:
            share = missing * counts[:, c] / total[c]
            need[:, c] = np.floor(share).astype(int)
            rest = missing - int(need[:, c].sum())
            need[np.argsort(-(share - np.floor(share)))[:rest], c] += 1
    return bal, total, need


def oversample_locally(bal: VAEBalancer, X: np.ndarray, y: np.ndarray, y_aux: np.ndarray, need: np.ndarray,
                       aux_of_class: np.ndarray):
    """Runs on the client: decode ``need[c]`` neighbours of its own class-c flows."""
    Xs, ys, a, synth = [X], [y], [y_aux], [np.zeros(len(y), dtype=bool)]
    for c, n in enumerate(need):
        if n > 0:
            Xs.append(bal._snap(bal._generate(c, int(n), X[y == c]).astype(np.float32)))
            ys.append(np.full(n, c, dtype=np.int64))
            a.append(np.full(n, aux_of_class[c], dtype=np.int64))
            synth.append(np.ones(n, dtype=bool))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(a), np.concatenate(synth)


# ---- CNN-AE and PLE --------------------------------------------------------------------
def fit_extractor(X: Sequence[np.ndarray], y: Sequence[np.ndarray], continuous: Sequence[int], num_classes: int,
                  cnn_cfg, device: str, ledger: StageLedger, logger=None, histogram_bins: int = 4096
                  ) -> CNNFeatureExtractor:
    import torch.nn.functional as F

    ext = CNNFeatureExtractor(input_dim=X[0].shape[1], latent_dim=cnn_cfg.latent_dim,
                              channels=tuple(cnn_cfg.channels), epochs=cnn_cfg.epochs,
                              batch_size=cnn_cfg.batch_size, lr=cnn_cfg.lr,
                              supervised_weight=cnn_cfg.supervised_weight, fusion=cnn_cfg.fusion,
                              ple_bins=cnn_cfg.ple_bins, num_classes=num_classes, device=device, logger=logger)
    supervised = ext.supervised_weight > 0
    ext.model = CNN1DAutoencoder(ext.input_dim, ext.latent_dim, ext.channels,
                                 num_classes=num_classes if supervised else 0).to(device)

    def loss_fn(model, batch, r):
        recon, z = model(batch[0])
        rec = F.mse_loss(recon, batch[0])
        loss = rec + ext.supervised_weight * F.cross_entropy(model.cls_head(z), batch[1]) if supervised else rec
        return loss, rec.item()

    loaders = [make_loader(a, b, ext.batch_size) for a, b in zip(X, y)]
    ext.loss_history = _fedavg_fit(ext.model, loaders, ext.epochs, ext.lr, loss_fn, device)
    ledger.add("feature extraction", "CNN-AE weights and batch-norm buffers", supervised,
               _state_bytes(ext.model.state_dict()), ext.epochs)
    ext._log(f"[Fed. CNN-AE] {ext.epochs} rounds, recon mse {ext.loss_history[0]:.5f} -> {ext.loss_history[-1]:.5f}")

    codes = [ext._encode(a) for a in X]
    ext._zmin = np.min([z.min(axis=0) for z in codes], axis=0)
    ext._zmax = np.max([z.max(axis=0) for z in codes], axis=0)
    ledger.add("feature extraction", "minimum and maximum of every latent code", False, 8 * ext.latent_dim)

    if ext.fusion and ext.ple_bins and ext.ple_bins > 1:
        hist = sum(class_histograms(a, b, continuous, num_classes, histogram_bins) for a, b in zip(X, y))
        lo = np.min([a[:, continuous].min(axis=0) for a in X], axis=0)
        hi = np.max([a[:, continuous].max(axis=0) for a in X], axis=0)
        ledger.add("feature extraction", f"class histograms ({histogram_bins} bins), minimum and maximum of "
                   "every continuous column", True, 4 * hist.size + 8 * len(continuous))
        ext.ple = ple_from_histograms(hist, lo, hi, continuous, ext.ple_bins)
        ext._log(f"[Fed. PLE] {len(ext.ple.columns)} continuous columns -> {ext.ple.out_dim} dims")
    return ext


def class_histograms(X: np.ndarray, y: np.ndarray, columns: Sequence[int], num_classes: int, bins: int) -> np.ndarray:
    """Counts[column, class, bin] over [0, 1]; runs on the client."""
    out = np.zeros((len(columns), num_classes, bins), dtype=np.int64)
    for i, j in enumerate(columns):
        b = np.minimum((np.clip(X[:, j], 0.0, 1.0) * bins).astype(np.int64), bins - 1)
        out[i] = np.bincount(y * bins + b, minlength=num_classes * bins).reshape(num_classes, bins)
    return out


def ple_from_histograms(hist: np.ndarray, lo: np.ndarray, hi: np.ndarray, columns: Sequence[int], n_bins: int,
                        min_samples_leaf: int = 50, seed: int = 0) -> PiecewiseLinearEncoder:
    """Server side: the decision tree of ``PiecewiseLinearEncoder.fit`` on the bin centres."""
    from sklearn.tree import DecisionTreeClassifier

    ple = PiecewiseLinearEncoder(n_bins, min_samples_leaf, seed)
    n_col, n_cls, bins = hist.shape
    centres = (np.arange(bins) + 0.5) / bins
    for i, j in enumerate(columns):
        if (hist[i].sum(axis=0) > 0).sum() <= 2:
            continue
        cls, b = np.nonzero(hist[i])
        w = hist[i][cls, b].astype(np.float64)
        tree = DecisionTreeClassifier(max_leaf_nodes=n_bins, random_state=seed,
                                      min_weight_fraction_leaf=min(0.5, min_samples_leaf / w.sum())
                                      ).fit(centres[b][:, None], cls, sample_weight=w)
        thr = tree.tree_.threshold[tree.tree_.feature >= 0]
        thr = thr[(thr > lo[i]) & (thr < hi[i])]
        e = np.unique(np.concatenate([[lo[i]], np.sort(thr), [hi[i]]]).astype(np.float32))
        if e.size >= 2:
            ple.columns.append(int(j))
            ple.edges.append(e)
    return ple
