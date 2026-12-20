"""Client-side local training for one federated round."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


def local_train(
    model,
    dataloader,
    epochs: int,
    lr: float,
    device: str,
    prox_mu: float = 0.0,
    global_params: Optional[list] = None,
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.0,
    grad_clip: float = 1.0,
    aux_weight: float = 0.0,
    class_weights: Optional[np.ndarray] = None,
) -> Tuple[Dict, float, float]:
    """Train ``model`` locally; return (state_dict on CPU, mean last-epoch loss, accuracy).

    If ``prox_mu`` > 0 and ``global_params`` is provided, a FedProx proximal
    term ``(mu/2) * ||w - w_global||^2`` is added to the loss, which keeps local
    updates close to the global model and stabilizes training under
    heterogeneous (non-IID) client data.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay,
                                  fused=True)
    cw = None if class_weights is None else torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing, weight=cw)

    use_prox = prox_mu and prox_mu > 0.0 and global_params is not None
    if use_prox:
        global_params = [g.detach().to(device) for g in global_params]

    last_loss, correct, total = 0.0, 0, 0
    for _ in range(epochs):
        correct, total, run_loss, nb = 0, 0, 0.0, 0
        for batch in dataloader:
            xb, yb = batch[0].to(device), batch[1].to(device)
            optimizer.zero_grad()
            use_aux = aux_weight > 0 and len(batch) > 2 and getattr(model, "aux_head", None) is not None
            if use_aux:
                logits, aux_logits = model(xb, return_aux=True)
                loss = criterion(logits, yb) + aux_weight * F.cross_entropy(
                    aux_logits, batch[2].to(device), ignore_index=-100)
            else:
                logits = model(xb)
                loss = criterion(logits, yb)
            if use_prox:
                prox = 0.0
                for p, g in zip(model.parameters(), global_params):
                    prox = prox + ((p - g) ** 2).sum()
                loss = loss + (prox_mu / 2.0) * prox
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            run_loss += float(loss.item())
            nb += 1
            correct += int((logits.argmax(1) == yb).sum().item())
            total += int(yb.size(0))
        last_loss = run_loss / max(nb, 1)

    acc = correct / max(total, 1)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return state, last_loss, acc
