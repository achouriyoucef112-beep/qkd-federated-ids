"""Mini-batches over numpy arrays held in memory."""
from __future__ import annotations

from typing import Optional

import numpy as np


class TensorBatches:
    """Shuffled mini-batches by direct tensor indexing.

    Same semantics as ``DataLoader(TensorDataset(...), shuffle=True)`` without
    collating the rows one by one in Python, which dominated the CPU time.
    """

    def __init__(self, tensors, batch_size: int, shuffle: bool) -> None:
        self.tensors = tensors
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __len__(self) -> int:
        return -(-len(self.tensors[0]) // self.batch_size)

    def __iter__(self):
        import torch

        n = len(self.tensors[0])
        order = torch.randperm(n) if self.shuffle else torch.arange(n)
        for i in range(0, n, self.batch_size):
            idx = order[i: i + self.batch_size]
            yield tuple(t[idx] for t in self.tensors)


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool = True,
                y_aux: Optional[np.ndarray] = None) -> TensorBatches:
    import torch

    tensors = [torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)]
    if y_aux is not None:
        tensors.append(torch.tensor(y_aux, dtype=torch.long))
    return TensorBatches(tensors, batch_size, shuffle)
