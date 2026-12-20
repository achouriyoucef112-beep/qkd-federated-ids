"""Classification metrics and result plots.

Reports accuracy, support-weighted precision / recall / F1, false alarm rate
(FAR) and AUC, plus confusion-matrix / ROC figures. Weighted recall is by
definition equal to accuracy, so binary tasks also get the attack-class
precision / recall / F1 and the class-balanced scores (macro F1, balanced
accuracy, MCC, PR-AUC), which do not hide errors on the minority class.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _predict(model, X: np.ndarray, device: str, batch_size: int = 1024):
    """Return (hard predictions, class probabilities) for a feature matrix."""
    import torch

    memory = getattr(model, "memory", None)
    if memory is not None and getattr(memory, "lam", 0.0) > 0:
        probs = memory.predict_proba(np.asarray(X, dtype=np.float32))
        return probs.argmax(1), probs

    model.eval()
    preds: List[np.ndarray] = []
    probs: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.tensor(X[i : i + batch_size], dtype=torch.float32, device=device)
            logits = model(xb)
            p = torch.softmax(logits, dim=1)
            probs.append(p.detach().cpu().numpy())
            preds.append(p.argmax(1).detach().cpu().numpy())
    return np.concatenate(preds), np.concatenate(probs)


def false_alarm_rate(cm: np.ndarray) -> float:
    """False alarm rate.

    * binary (normal = class 0, attack = class 1): the standard IDS definition
      FAR = FP / (FP + TN), i.e. the fraction of NORMAL flows raised as attacks.
    * multi-class: unweighted mean over classes of FP / (FP + TN).
    """
    if cm.shape == (2, 2):
        tn, fp = float(cm[0, 0]), float(cm[0, 1])
        return fp / max(tn + fp, 1.0)
    fp = cm.sum(axis=0) - np.diag(cm)
    fn = cm.sum(axis=1) - np.diag(cm)
    tp = np.diag(cm)
    tn = cm.sum() - (fp + fn + tp)
    far = fp / np.maximum(fp + tn, 1)
    return float(np.mean(far))


def evaluate_classification(
    model, X: np.ndarray, y: np.ndarray, device: str, average: str = "weighted"
) -> Dict[str, float]:
    preds, probs = _predict(model, X, device)
    return evaluate_from_predictions(np.asarray(y), preds, probs, average=average)


def evaluate_from_predictions(
    y_true: np.ndarray,
    preds: np.ndarray,
    probs: Optional[np.ndarray] = None,
    average: str = "weighted",
) -> Dict[str, float]:
    """Compute accuracy, precision, recall, F1, FAR (macro), and AUC from arrays.

    Shared by the federated diffusion model and the baseline classifiers so that
    every method is scored with exactly the same metric definitions. ``probs``
    are class probabilities (N x C); if omitted, AUC is reported as NaN.
    """
    y_true = np.asarray(y_true)
    acc = accuracy_score(y_true, preds)
    prec = precision_score(y_true, preds, average=average, zero_division=0)
    rec = recall_score(y_true, preds, average=average, zero_division=0)
    f1 = f1_score(y_true, preds, average=average, zero_division=0)
    labels = np.unique(np.concatenate([y_true, np.asarray(preds)]))
    if probs is not None and np.asarray(probs).ndim == 2:
        labels = np.arange(np.asarray(probs).shape[1])
    cm = confusion_matrix(y_true, preds, labels=labels)
    far = false_alarm_rate(cm)

    auc = float("nan")
    if probs is not None:
        probs = np.asarray(probs)
        try:
            if probs.ndim == 2 and probs.shape[1] == 2:
                auc = roc_auc_score(y_true, probs[:, 1])
            else:
                auc = roc_auc_score(y_true, probs, multi_class="ovr", average="weighted")
        except Exception:
            auc = float("nan")

    out = {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "far": float(far),
        "auc": float(auc),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "mcc": float(matthews_corrcoef(y_true, preds)),
        "errors": int((y_true != np.asarray(preds)).sum()),
        "n": int(len(y_true)),
    }
    if cm.shape == (2, 2):      # attack = class 1 is the positive class
        p, r, f, _ = precision_recall_fscore_support(
            y_true, preds, labels=[1], average=None, zero_division=0)
        out.update({"attack_precision": float(p[0]), "attack_recall": float(r[0]),
                    "attack_f1": float(f[0]), "tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
                    "fn": int(cm[1, 0]), "tp": int(cm[1, 1])})
        if probs is not None and probs.ndim == 2 and probs.shape[1] == 2:
            try:
                out["pr_auc"] = float(average_precision_score(y_true, probs[:, 1]))
            except ValueError:      # diverged run: NaN probabilities, as for the AUC above
                out["pr_auc"] = float("nan")
    return out


def validation_score(y_true: np.ndarray, probs: np.ndarray, metric: str = "f1") -> Tuple[float, float]:
    """The single model-selection criterion: (validation metric, - validation cross-entropy).

    Compared as a tuple, so the cross-entropy only breaks ties. Both come from a confusion
    matrix and a sum of log-losses, which are additive over the clients: the score is the same
    whether the validation flows are pooled or each client reports its own counts.
    ``metric``: f1 (support-weighted), macro_f1 or accuracy.
    """
    y_true, probs = np.asarray(y_true), np.asarray(probs, dtype=np.float64)
    if not np.isfinite(probs).all():
        return -1.0, -np.inf
    k = probs.shape[1]
    cm = np.bincount(y_true * k + probs.argmax(1), minlength=k * k).reshape(k, k).astype(np.float64)
    loss = -np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, None)).mean()
    tp, support = np.diag(cm), cm.sum(axis=1)
    f1 = 2 * tp / np.maximum(support + cm.sum(axis=0), 1.0)
    values = {"accuracy": tp.sum() / cm.sum(), "f1": float((f1 * support).sum() / support.sum()),
              "macro_f1": float(f1[support > 0].mean())}
    if metric not in values:
        raise ValueError(f"Unknown selection metric: {metric!r} {sorted(values)}")
    return float(values[metric]), -float(loss)


def detection_at_far(y_true: np.ndarray, scores: np.ndarray, far: float) -> Dict[str, float]:
    """Detection rate at a fixed false alarm rate, read on the ROC curve of these flows.

    The threshold is the lowest one whose false alarm rate stays at or below ``far``.
    """
    y_true, scores = np.asarray(y_true), np.asarray(scores, dtype=np.float64)
    neg = np.sort(scores[y_true == 0])[::-1]
    allowed = int(np.floor(far * len(neg) + 1e-9))
    thr = neg[allowed] if allowed < len(neg) else -np.inf       # alarm when score > thr
    alarm = scores > thr
    return {"threshold": float(thr), "detection_rate": float(alarm[y_true == 1].mean()),
            "far": float(alarm[y_true == 0].mean()), "false_alarms": int(alarm[y_true == 0].sum())}


def apply_threshold(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, float]:
    """Detection and false alarm rate of a threshold chosen elsewhere (on validation flows)."""
    alarm = np.asarray(scores) > threshold
    y_true = np.asarray(y_true)
    return {"detection_rate": float(alarm[y_true == 1].mean()), "far": float(alarm[y_true == 0].mean())}


def per_class_report(y_true: np.ndarray, preds: np.ndarray, names: List[str]) -> List[Dict]:
    """Precision, recall and F1 of every class of the detection task, with its support."""
    p, r, f, n = precision_recall_fscore_support(y_true, preds, labels=range(len(names)), zero_division=0)
    return [{"class": c, "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(n[i])}
            for i, c in enumerate(names)]


def score_model(model, X: np.ndarray, y: np.ndarray):
    """Metrics, predictions and probabilities of a fitted classifier on (X, y)."""
    preds = model.predict(X)
    probs = model.predict_proba(X) if hasattr(model, "predict_proba") else None
    return evaluate_from_predictions(y, preds, probs), preds, probs


def wilson_interval(errors: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    """95 % Wilson score interval of an error rate (errors out of n)."""
    if n <= 0:
        return float("nan"), float("nan")
    p = errors / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def holm_adjust(pvalues: List[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values (several baselines tested on one test set)."""
    order = np.argsort(pvalues)
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * float(pvalues[i])))
        adjusted[i] = running
    return adjusted


def detection_by_category(y_true: np.ndarray, preds: np.ndarray, categories: np.ndarray,
                          names: List[str]) -> List[Dict]:
    """Per attack family: flows in the test set and share correctly classified."""
    rows = []
    for c, name in enumerate(names):
        mask = np.asarray(categories) == c
        if mask.any():
            rows.append({"category": name, "n": int(mask.sum()),
                         "correct": int((np.asarray(preds)[mask] == np.asarray(y_true)[mask]).sum())})
    return rows


def plot_confusion_matrix(
    model, X: np.ndarray, y: np.ndarray, device: str, path: str,
    class_names: Optional[List[str]] = None,
) -> None:
    from src.utils.plots import plot_confusion

    preds, _ = _predict(model, X, device)
    plot_confusion(np.asarray(y), preds, path, class_names)


def plot_roc(
    model, X: np.ndarray, y: np.ndarray, device: str, path: str,
    class_names: Optional[List[str]] = None,
) -> None:
    from src.utils.plots import plot_roc_curves

    _, probs = _predict(model, X, device)
    plot_roc_curves({"Proposed": (np.asarray(y), probs)}, path, class_names=class_names)
