"""Federated training of the classifier over a protected channel (Algorithm 1).

Every round, each available client agrees on a key with the server, receives the global
model, trains on its own flows and returns its update; the server aggregates the updates
whose authentication succeeds.

Model selection. ONE criterion is used for every choice, on the validation split only:
the validation F1 (``select_metric``), ties broken by the lower validation cross-entropy. It
picks the checkpoint round, then the best-round weights or their stochastic average (SWA), the
head blend and the kNN-memory settings. Accuracy is reported, never used to select.

When updates are missing. A round with fewer than ``min_valid_updates`` accepted
updates leaves the global model unchanged. If no round is aggregated there is no candidate
model: ``fit`` returns the fallback model given by the caller (the last deployed model) or,
without one, the untrained initial model, and ``status["deployable"]`` is False in that
second case so that its metrics are never reported as a result.
"""
from __future__ import annotations

import copy
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.data.dataset import make_loader
from src.federated.client import local_train
from src.federated.partition import make_partition
from src.federated.server import aggregate
from src.security.qkd import QKDChannel
from src.utils.metrics import _predict, evaluate_from_predictions, validation_score


def _cpu_state(model) -> Dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _average(states: List[Dict]) -> Dict:
    """Unweighted average of model states (integer buffers: the last value)."""
    import torch

    return {k: (torch.stack([s[k].float() for s in states]).mean(0).to(ref.dtype)
                if torch.is_floating_point(ref) else states[-1][k].clone())
            for k, ref in states[0].items()}


class FederatedTrainer:
    def __init__(
        self,
        model_fn: Callable,
        num_clients: int,
        rounds: int,
        local_epochs: int,
        lr: float,
        batch_size: int,
        device: str,
        qkd_cfg=None,
        aggregation: str = "fedavg",
        prox_mu: float = 0.0,
        lr_schedule: str = "cosine",
        min_lr_ratio: float = 0.05,
        weight_decay: float = 1e-4,
        label_smoothing: float = 0.0,
        select_metric: str = "f1",
        aux_weight: float = 0.0,
        swa_last: int = 0,
        head_blends=(0.0,),
        aux_normal_index: int = -1,
        local_memory: bool = False,
        agg_kwargs: Optional[Dict] = None,
        min_valid_updates: int = 1,
        client_dropout: float = 0.0,
        round_dropout: float = 0.0,
        poisoned_clients: int = 0,
        seed: int = 0,
        logger=None,
    ) -> None:
        self.model_fn = model_fn
        self.num_clients = num_clients
        self.rounds = rounds
        self.local_epochs = local_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = device
        self.aggregation = aggregation
        self.prox_mu = prox_mu if aggregation.lower() == "fedprox" else 0.0
        self.lr_schedule = lr_schedule
        self.min_lr_ratio = min_lr_ratio
        self.weight_decay = weight_decay
        self.label_smoothing = label_smoothing
        self.select_metric = select_metric
        self.aux_weight = aux_weight
        self.swa_last = swa_last
        self.head_blends = tuple(head_blends)
        self.aux_normal_index = aux_normal_index
        self.local_memory = local_memory
        self.agg_kwargs = agg_kwargs or {}
        self.min_valid_updates = max(1, min_valid_updates)
        self.client_dropout = client_dropout
        self.round_dropout = round_dropout
        self.poisoned_clients = poisoned_clients
        self.seed = seed
        self.logger = logger

        self.global_model = model_fn().to(device)
        self.qkd: Optional[QKDChannel] = QKDChannel(qkd_cfg, num_clients, seed) if qkd_cfg is not None else None
        self.best_round: Optional[int] = None
        self.selection: Dict = {}
        self.memory_info: Dict = {}
        self.round_log: List[Dict] = []
        self.status: Dict = {}

    def _log(self, msg: str) -> None:
        (self.logger.info if self.logger else print)(msg)

    def _round_lr(self, r: int) -> float:
        if self.lr_schedule != "cosine" or self.rounds <= 1:
            return self.lr
        lo = self.lr * self.min_lr_ratio
        return lo + 0.5 * (self.lr - lo) * (1.0 + math.cos(math.pi * (r - 1) / (self.rounds - 1)))

    # --- one client, one round ---------------------------------------------------------
    def _client_update(self, ci: int, loader, global_state: Dict, lr: float, class_weights):
        """Returns (state, loss, outcome). ``state`` is None when nothing valid reached the server."""
        session, received = None, global_state
        if self.qkd is not None:
            session = self.qkd.open_session(ci)
            if session is None:
                return None, None, self.qkd.records[-1]["reason"]
            received = self.qkd.receive(session, self.qkd.send(session, global_state, "down"))
            if received is None:
                return None, None, "broadcast_rejected"
        local = self.model_fn().to(self.device)
        local.load_state_dict(received)
        reference = [p.detach().clone() for p in local.parameters()] if self.prox_mu > 0 else None
        state, loss, _ = local_train(
            local, loader, self.local_epochs, lr, self.device, prox_mu=self.prox_mu, global_params=reference,
            weight_decay=self.weight_decay, label_smoothing=self.label_smoothing, aux_weight=self.aux_weight,
            class_weights=class_weights)
        if ci < self.poisoned_clients:      # an authorised client lies: w_g - (w - w_g)
            state = {k: (2.0 * received[k] - v if v.is_floating_point() else v) for k, v in state.items()}
        if session is not None:
            state = self.qkd.receive(session, self.qkd.send(session, state, "up"))
            if state is None:
                return None, loss, "update_rejected"
        return state, loss, "accepted"

    # --- training -----------------------------------------------------------------------
    def fit(
        self, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray,
        X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None,
        y_aux_train: Optional[np.ndarray] = None,
        real_mask: Optional[np.ndarray] = None,
        parts: Optional[Sequence[np.ndarray]] = None,
        class_weights: Optional[np.ndarray] = None,
        fallback_state: Optional[Dict] = None,
    ) -> Tuple[object, List[Dict]]:
        if parts is None:
            strat = y_train
            if y_aux_train is not None:
                strat = np.where(y_aux_train >= 0, y_aux_train + 1000 * y_train, -1 - y_train)
            parts = make_partition("iid", self.num_clients, strat, self.seed)
        use_aux = y_aux_train is not None and self.aux_weight > 0
        loaders = [make_loader(X_train[p], y_train[p], self.batch_size, shuffle=True,
                               y_aux=y_aux_train[p] if use_aux else None) for p in parts]
        sizes = [int(len(p)) for p in parts]
        self._log(f"[FL] {self.aggregation} | clients={self.num_clients} sizes={sizes}")
        has_val = X_val is not None and y_val is not None and len(y_val) > 0
        events = np.random.default_rng([self.seed, 3])      # outages; independent of the training randomness

        history: List[Dict] = []
        best_score, best_state = (-np.inf, -np.inf), None
        recent_states: List[Dict] = []
        for r in range(1, self.rounds + 1):
            lr_r = self._round_lr(r)
            global_state = _cpu_state(self.global_model)
            states, weights, losses, outcomes = [], [], [], []
            lost_round = events.random() < self.round_dropout
            missing = events.random(self.num_clients) < self.client_dropout
            first_record = len(self.qkd.records) if self.qkd is not None else 0
            for ci, loader in enumerate(loaders):
                if lost_round or missing[ci]:
                    outcomes.append("round_lost" if lost_round else "client_offline")
                    continue
                state, loss, outcome = self._client_update(ci, loader, global_state, lr_r, class_weights)
                outcomes.append(outcome)
                if loss is not None:
                    losses.append(loss)
                if state is not None:
                    states.append(state)
                    weights.append(sizes[ci])

            qbers = [] if self.qkd is None else [
                q["qber"] for q in self.qkd.records[first_record:] if q["qber"] is not None]
            mean_qber = float(np.mean(qbers)) if qbers else None
            aggregated = len(states) >= self.min_valid_updates
            self.round_log.append({"round": r, "accepted": len(states), "aggregated": aggregated,
                                   "mean_qber": mean_qber, "outcomes": outcomes})
            if not aggregated:
                self._log(f"[round {r:>2}] {len(states)} valid update(s) -> global model unchanged ({outcomes})")
                continue

            new_global = aggregate(self.aggregation, states, weights, **self.agg_kwargs)
            self.global_model.load_state_dict(new_global)
            if self.swa_last > 0:
                recent_states = (recent_states + [_cpu_state(self.global_model)])[-self.swa_last:]

            p_test = _predict(self.global_model, X_test, self.device)
            metrics = evaluate_from_predictions(y_test, *p_test)
            record = {"round": r, "lr": lr_r, "train_loss": float(np.mean(losses)), "mean_qber": mean_qber,
                      "updates": len(states), **metrics}
            if has_val:
                preds, probs = _predict(self.global_model, X_val, self.device)
                record.update({f"val_{k}": v for k, v in evaluate_from_predictions(y_val, preds, probs).items()})
                score = validation_score(y_val, probs, self.select_metric)
                record["val_cross_entropy"] = -score[1]
                if score > best_score:
                    best_score, best_state, self.best_round = score, copy.deepcopy(_cpu_state(self.global_model)), r
            history.append(record)
            if r == 1 or r % 5 == 0 or r == self.rounds:
                self._log(f"[round {r:>2}] loss={record['train_loss']:.4f} | test: errors={metrics['errors']} "
                          f"acc={metrics['accuracy']:.4f} far={metrics['far']:.4f}"
                          + (f" | val_f1={record['val_f1']:.4f}" if has_val else ""))

        self._set_status(history, fallback_state)
        if not history:
            return self.global_model, history
        if has_val:
            self._final_selection(X_val, y_val, best_state, recent_states)
            if self.local_memory:
                self._attach_memory(X_train, y_train, parts, real_mask, X_val, y_val)
        return self.global_model, history

    def _set_status(self, history: List[Dict], fallback_state: Optional[Dict]) -> None:
        outcomes = [o for row in self.round_log for o in row["outcomes"]]
        counts = {o: outcomes.count(o) for o in sorted(set(outcomes))}
        base = {"rounds": self.rounds, "rounds_aggregated": len(history), "client_rounds": len(outcomes),
                "updates_accepted": counts.get("accepted", 0), "outcomes": counts}
        if history:
            self.status = {"state": "trained", "deployable": True, "returned_model": "selected on validation", **base}
        elif fallback_state is not None:
            self.global_model.load_state_dict(fallback_state)
            self.status = {"state": "no_valid_update", "deployable": True,
                           "returned_model": "last deployed model (unchanged)", **base}
        else:
            self.status = {"state": "no_valid_update", "deployable": False,
                           "returned_model": "untrained initial model", **base}
        if not history:
            self._log(f"[FL] no round was aggregated -> {self.status['returned_model']}, "
                      f"deployable={self.status['deployable']}")

    # --- choices made on the validation split -----------------------------------------------
    def _final_selection(self, X_val, y_val, best_state, recent_states) -> None:
        """Best-round weights or SWA of the last rounds, and the head blend."""
        candidates = [(f"best round ({self.best_round})", best_state)]
        if self.swa_last > 1 and len(recent_states) > 1:
            candidates.append((f"SWA of last {len(recent_states)} rounds", _average(recent_states)))
        has_aux = getattr(self.global_model, "aux_head", None) is not None and self.aux_normal_index >= 0
        self.global_model.aux_normal_index = self.aux_normal_index
        best, rows = None, []
        for name, state in candidates:
            self.global_model.load_state_dict(state)
            for w in (self.head_blends if has_aux else (0.0,)):
                self.global_model.head_blend = float(w)
                score = validation_score(y_val, _predict(self.global_model, X_val, self.device)[1],
                                         self.select_metric)
                rows.append({"weights": name, "head_blend": w, f"val_{self.select_metric}": score[0],
                             "val_cross_entropy": -score[1]})
                if best is None or score > best[0]:
                    best = (score, name, state, float(w))
        self.global_model.load_state_dict(best[2])
        self.global_model.head_blend = best[3]
        self.selection = {"criterion": f"validation {self.select_metric}, then validation cross-entropy",
                          "best_round": self.best_round, "weights": best[1], "head_blend": best[3],
                          f"val_{self.select_metric}": best[0][0], "candidates": rows}
        self._log(f"[FL] selected on validation: {best[1]}, head_blend={best[3]} "
                  f"(val {self.select_metric}={best[0][0]:.5f})")

    def _attach_memory(self, X_train, y_train, parts, real_mask, X_val, y_val) -> None:
        """Client-side kNN memories (kNN-Per); kept only if they help on validation."""
        self.global_model.memory = None
        mem = build_memory(self.global_model, X_train, y_train, parts, real_mask, self.device)
        self.memory_info = mem.fit_hyperparams(X_val, y_val, self.select_metric)
        self._log(f"[FL] local kNN memory: {self.memory_info}")
        self.global_model.memory = mem if mem.lam > 0 else None


def build_memory(model, X_train, y_train, parts, real_mask, device: str):
    """One datastore per client, filled with its real flows only."""
    from src.federated.memory import MemoryAugmentedClassifier

    kept = [p if real_mask is None else p[real_mask[p]] for p in parts]
    return MemoryAugmentedClassifier(model, [X_train[p] for p in kept], [y_train[p] for p in kept],
                                     num_classes=int(np.max(y_train)) + 1, device=device)
