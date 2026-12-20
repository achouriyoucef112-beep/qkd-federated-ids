"""Uncertainty of the comparisons.

Seeds. The repetitions re-draw the split of ONE dataset, so their training sets overlap and the
usual t interval is too narrow. The corrected resampled t statistic (Nadeau & Bengio, Machine
Learning 52, 2003) inflates the variance by 1/J + n_test/n_train.

Flows. Flows of one host pair are not independent. The cluster bootstrap draws whole host
pairs, so the interval reflects the number of sessions rather than the number of flows.
"""
from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import numpy as np
from scipy import stats


def corrected_t(differences: Sequence[float], test_train_ratio: float, level: float = 0.95) -> Dict[str, float]:
    """Mean paired difference over the seeds, its corrected interval and two-sided p-value."""
    d = np.asarray(differences, dtype=np.float64)
    j = len(d)
    out = {"seeds": j, "mean_difference": float(d.mean()), "std_difference": float("nan"),
           "ci_low": float("nan"), "ci_high": float("nan"), "p_value": float("nan")}
    if j < 2:
        return out
    sd = float(d.std(ddof=1))
    se = sd * math.sqrt(1.0 / j + test_train_ratio)
    half = stats.t.ppf(0.5 + level / 2.0, j - 1) * se
    p = 2.0 * stats.t.sf(abs(d.mean()) / se, j - 1) if se > 0 else (1.0 if d.mean() == 0 else 0.0)
    return {**out, "std_difference": sd, "ci_low": float(d.mean() - half), "ci_high": float(d.mean() + half),
            "p_value": float(p)}


def mean_interval(values: Sequence[float], level: float = 0.95) -> Tuple[float, float]:
    """t interval of a mean over the seeds (describes the spread over seeds only)."""
    v = np.asarray(values, dtype=np.float64)
    if len(v) < 2:
        return float("nan"), float("nan")
    half = stats.t.ppf(0.5 + level / 2.0, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
    return float(v.mean() - half), float(v.mean() + half)


def scores_from_counts(c: np.ndarray) -> Dict[str, np.ndarray]:
    """Rates from counts [..., (tn, fp, fn, tp)]."""
    tn, fp, fn, tp = np.moveaxis(c.astype(np.float64), -1, 0)
    f_pos = 2 * tp / np.maximum(2 * tp + fp + fn, 1.0)
    f_neg = 2 * tn / np.maximum(2 * tn + fp + fn, 1.0)
    return {"accuracy": (tn + tp) / np.maximum(tn + fp + fn + tp, 1.0), "macro_f1": 0.5 * (f_pos + f_neg),
            "attack_recall": tp / np.maximum(tp + fn, 1.0), "far": fp / np.maximum(fp + tn, 1.0)}


def cluster_counts(y: np.ndarray, pred: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """(tn, fp, fn, tp) of every cluster."""
    _, inv = np.unique(clusters, return_inverse=True)
    cell = 2 * np.asarray(y, dtype=np.int64) + np.asarray(pred, dtype=np.int64)
    return np.bincount(inv * 4 + cell, minlength=4 * (inv.max() + 1)).reshape(-1, 4)


def cluster_bootstrap(counts: Sequence[np.ndarray], draws: int = 4000, seed: int = 0, level: float = 0.95
                      ) -> Dict[str, Tuple[float, float]]:
    """Percentile intervals from whole clusters drawn with replacement.

    ``counts`` holds one array (one method: interval of its scores) or two (paired difference
    first - second on the same flows and the same draws).
    """
    rng = np.random.default_rng(seed)
    m = len(counts[0])
    weights = rng.multinomial(m, np.full(m, 1.0 / m), size=draws).astype(np.float64)
    boot = [scores_from_counts(weights @ c) for c in counts]
    lo, hi = 50.0 * (1 - level), 50.0 * (1 + level)
    out = {}
    for k in boot[0]:
        v = boot[0][k] if len(counts) == 1 else boot[0][k] - boot[1][k]
        out[k] = (float(np.percentile(v, lo)), float(np.percentile(v, hi)))
    return out


def mcnemar_exact(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """Exact McNemar test. It treats the flows as independent, so it is optimistic here, and a
    large p-value means "no difference detected", never "the methods are equivalent"."""
    only_a = int(((a == y) & (b != y)).sum())
    only_b = int(((a != y) & (b == y)).sum())
    n = only_a + only_b
    p = stats.binomtest(min(only_a, only_b), n, 0.5).pvalue if n else 1.0
    return {"only_first_correct": only_a, "only_second_correct": only_b, "mcnemar_p": float(p)}
