"""How the training flows are distributed over the clients.

    iid        every attack category is split evenly (the setting of the first version)
    dirichlet  label skew: for each category, the client shares follow Dir(alpha)
               (Hsu, Qi & Brown, 2019). Small alpha = strong heterogeneity.
    host       every source host belongs to one client, as when each site monitors
               its own devices. On ToN-IoT most hosts are purely normal or purely
               attacking, so this is the hardest and most realistic skew.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np


def partition_iid(strat: np.ndarray, num_clients: int, rng: np.random.Generator) -> List[np.ndarray]:
    buckets: List[List[np.ndarray]] = [[] for _ in range(num_clients)]
    for rot, cls in enumerate(np.unique(strat)):
        idx = rng.permutation(np.where(strat == cls)[0])
        for k, chunk in enumerate(np.array_split(idx, num_clients)):
            buckets[(k + rot) % num_clients].append(chunk)     # rotate the leftovers
    return [rng.permutation(np.concatenate(b)) for b in buckets]


def partition_dirichlet(strat: np.ndarray, num_clients: int, alpha: float, rng: np.random.Generator,
                        min_size: int = 64, max_tries: int = 200) -> List[np.ndarray]:
    min_size = min(min_size, len(strat) // (4 * num_clients))
    for _ in range(max_tries):
        buckets: List[List[np.ndarray]] = [[] for _ in range(num_clients)]
        for cls in np.unique(strat):
            idx = rng.permutation(np.where(strat == cls)[0])
            share = rng.dirichlet(np.full(num_clients, alpha))
            cuts = (np.cumsum(share)[:-1] * len(idx)).round().astype(int)
            for k, chunk in enumerate(np.split(idx, cuts)):
                buckets[k].append(chunk)
        parts = [rng.permutation(np.concatenate(b)) for b in buckets]
        if min(len(p) for p in parts) >= min_size:
            return parts
    raise RuntimeError(f"No Dirichlet({alpha}) partition gives every client {min_size} flows")


def partition_by_host(hosts: np.ndarray, num_clients: int, rng: np.random.Generator) -> List[np.ndarray]:
    """Whole hosts to clients, largest first, always to the client holding the fewest flows."""
    ids, counts = np.unique(hosts, return_counts=True)
    if len(ids) < num_clients:
        raise ValueError(f"{len(ids)} hosts cannot feed {num_clients} clients")
    owner, load = {}, np.zeros(num_clients, dtype=np.int64)
    for i in np.argsort(-counts, kind="stable"):
        k = int(np.argmin(load))
        owner[ids[i]] = k
        load[k] += counts[i]
    client = np.array([owner[h] for h in hosts])
    return [rng.permutation(np.where(client == k)[0]) for k in range(num_clients)]


def make_partition(kind: str, num_clients: int, strat: np.ndarray, seed: int, alpha: float = 0.5,
                   hosts: Optional[np.ndarray] = None) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    if kind == "iid":
        return partition_iid(strat, num_clients, rng)
    if kind == "dirichlet":
        return partition_dirichlet(strat, num_clients, alpha, rng)
    if kind == "host":
        if hosts is None:
            raise ValueError("partition 'host' needs the host of every training flow")
        return partition_by_host(hosts, num_clients, rng)
    raise ValueError(f"Unknown partition: {kind!r} (iid | dirichlet | host)")


def describe_partition(parts: List[np.ndarray], y: np.ndarray, num_classes: int) -> List[Dict]:
    return [{"client": k, "flows": int(len(p)),
             "class_counts": np.bincount(y[p], minlength=num_classes).tolist()} for k, p in enumerate(parts)]
