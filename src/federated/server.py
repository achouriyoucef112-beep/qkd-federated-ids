"""Server-side aggregation strategies for federated learning.

Provides several aggregation rules so that different "types" of federated
learning can be compared:

  * ``fedavg``        -- weighted average (McMahan et al., 2017)
  * ``median``        -- coordinate-wise median (robust)
  * ``trimmed_mean``  -- coordinate-wise trimmed mean (robust)
  * ``krum``          -- Krum selection rule (robust, Byzantine-tolerant)

FedProx is *not* an aggregation rule: it reuses ``fedavg`` aggregation together
with a proximal term added during local training (see ``client.local_train``).
The median/trimmed-mean/Krum rules also harden the system against malicious or
outlier client updates, which the removed blockchain layer previously addressed
through verification.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence


def _flatten(state: Dict):
    """Flatten all tensors of a state dict into a single 1-D tensor."""
    import torch

    return torch.cat([v.float().reshape(-1) for v in state.values()])


def fedavg(state_dicts: List[Dict], weights: Optional[Sequence[float]] = None) -> Dict:
    """Weighted average of a list of model state dicts (parameters and buffers)."""
    import torch

    n = len(state_dicts)
    if n == 0:
        raise ValueError("fedavg received no client states.")
    if weights is None:
        weights = [1.0 / n] * n
    total = float(sum(weights))
    weights = [w / total for w in weights]

    avg: Dict = {}
    for key in state_dicts[0].keys():
        ref = state_dicts[0][key]
        if not torch.is_floating_point(ref):
            # Integer/bool buffers (e.g. BatchNorm's num_batches_tracked)
            # cannot be meaningfully averaged; keep the first client's value.
            avg[key] = ref.clone()
            continue
        acc = None
        for w, sd in zip(weights, state_dicts):
            term = sd[key].float() * w
            acc = term if acc is None else acc + term
        avg[key] = acc.to(ref.dtype)
    return avg


def coordinate_median(state_dicts: List[Dict], weights: Optional[Sequence[float]] = None) -> Dict:
    """Coordinate-wise median across clients (robust to outliers)."""
    import torch

    if not state_dicts:
        raise ValueError("median received no client states.")
    out: Dict = {}
    for key in state_dicts[0].keys():
        ref = state_dicts[0][key]
        if not torch.is_floating_point(ref):
            out[key] = ref.clone()
            continue
        stacked = torch.stack([sd[key].float() for sd in state_dicts], dim=0)
        # torch.median returns the LOWER middle value for an even count (a client
        # rejected by the QKD layer leaves 4 updates): average both, as np.median.
        ordered = torch.sort(stacked, dim=0).values
        n = ordered.size(0)
        out[key] = ((ordered[(n - 1) // 2] + ordered[n // 2]) / 2.0).to(ref.dtype)
    return out


def trimmed_mean(
    state_dicts: List[Dict],
    weights: Optional[Sequence[float]] = None,
    trim_ratio: float = 0.1,
) -> Dict:
    """Coordinate-wise trimmed mean: drop the highest/lowest values, average the rest."""
    import torch

    n = len(state_dicts)
    if n == 0:
        raise ValueError("trimmed_mean received no client states.")
    k = int(trim_ratio * n)
    out: Dict = {}
    for key in state_dicts[0].keys():
        ref = state_dicts[0][key]
        if not torch.is_floating_point(ref):
            out[key] = ref.clone()
            continue
        stacked = torch.stack([sd[key].float() for sd in state_dicts], dim=0)
        sorted_vals, _ = torch.sort(stacked, dim=0)
        if 2 * k < n:
            sorted_vals = sorted_vals[k: n - k]
        out[key] = sorted_vals.mean(dim=0).to(ref.dtype)
    return out


def krum(
    state_dicts: List[Dict],
    weights: Optional[Sequence[float]] = None,
    f: int = 0,
) -> Dict:
    """Krum rule: return the update closest to its neighbours (Blanchard et al., 2017).

    ``f`` is the assumed number of Byzantine clients. With few clients this
    degrades gracefully (at least one neighbour is always considered).
    """
    import numpy as np
    import torch

    n = len(state_dicts)
    if n == 0:
        raise ValueError("krum received no client states.")
    if n <= 2:
        return {k: v.clone() for k, v in state_dicts[0].items()}

    vecs = [_flatten(sd) for sd in state_dicts]
    dist = torch.zeros(n, n)
    for i in range(n):
        for j in range(i + 1, n):
            d = torch.sum((vecs[i] - vecs[j]) ** 2)
            dist[i, j] = d
            dist[j, i] = d

    m = max(1, n - f - 2)  # number of nearest neighbours to sum
    scores = []
    for i in range(n):
        nearest = torch.sort(dist[i]).values[1: m + 1]  # exclude self (distance 0)
        scores.append(float(nearest.sum()))
    best = int(np.argmin(scores))
    return {k: v.clone() for k, v in state_dicts[best].items()}


def aggregate(
    method: str,
    state_dicts: List[Dict],
    weights: Optional[Sequence[float]] = None,
    **kwargs,
) -> Dict:
    """Dispatch to the requested aggregation rule.

    ``method`` in {fedavg, fedprox, median, trimmed_mean, krum}. ``fedprox``
    uses ``fedavg`` aggregation (its proximal term lives in local training).
    """
    m = method.lower()
    if m in ("fedavg", "fedprox"):
        return fedavg(state_dicts, weights)
    if m in ("median", "fedmedian", "coordinate_median"):
        return coordinate_median(state_dicts, weights)
    if m in ("trimmed_mean", "trimmedmean", "trimmed"):
        return trimmed_mean(state_dicts, weights, kwargs.get("trim_ratio", 0.1))
    if m == "krum":
        return krum(state_dicts, weights, kwargs.get("f", 0))
    raise ValueError(f"Unknown aggregation method: {method}")
