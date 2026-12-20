"""Intervals and tests used to compare the methods."""
from __future__ import annotations

import numpy as np
import pytest

from src.utils.stats import cluster_bootstrap, cluster_counts, corrected_t, mcnemar_exact, mean_interval


def test_corrected_t_is_wider_than_the_paired_t_test():
    from scipy import stats

    d = np.array([0.4, 0.1, 0.3, -0.1, 0.2])
    plain, corrected = stats.ttest_1samp(d, 0.0), corrected_t(d, 0.0)
    assert corrected["p_value"] == pytest.approx(plain.pvalue)          # no overlap term: the usual test
    r = corrected_t(d, 0.25)
    se = d.std(ddof=1) * np.sqrt(1 / 5 + 0.25)
    assert r["p_value"] == pytest.approx(2 * stats.t.sf(d.mean() / se, 4)) and r["p_value"] > plain.pvalue
    lo, hi = mean_interval(d)
    assert r["ci_low"] < lo < d.mean() < hi < r["ci_high"]


def test_cluster_counts_rebuild_the_confusion_matrix():
    from sklearn.metrics import confusion_matrix

    rng = np.random.default_rng(0)
    y, p, c = rng.integers(0, 2, 500), rng.integers(0, 2, 500), rng.integers(0, 30, 500)
    assert cluster_counts(y, p, c).sum(0).tolist() == confusion_matrix(y, p).ravel().tolist()


def test_cluster_bootstrap_is_wider_when_flows_of_a_session_fail_together():
    rng = np.random.default_rng(0)
    y = np.ones(2000, dtype=int)
    y[:400] = 0
    session = np.repeat(np.arange(100), 20)
    together = np.where(rng.random(100)[session] < 0.1, 1 - y, y)
    independent = np.where(rng.random(2000) < 0.1, 1 - y, y)

    def width(p):
        lo, hi = cluster_bootstrap([cluster_counts(y, p, session)])["accuracy"]
        return hi - lo
    assert width(together) > 2 * width(independent)
    same = cluster_bootstrap([cluster_counts(y, together, session)] * 2)
    assert same["macro_f1"] == (0.0, 0.0)                                  # paired: same draws


def test_mcnemar_counts_discordant_flows_only():
    y = np.array([1, 1, 1, 0, 0, 0])
    r = mcnemar_exact(y, np.array([1, 1, 1, 0, 0, 1]), np.array([1, 0, 0, 0, 0, 1]))
    assert (r["only_first_correct"], r["only_second_correct"]) == (2, 0) and r["mcnemar_p"] == 0.5
