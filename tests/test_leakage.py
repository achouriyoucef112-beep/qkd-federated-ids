"""The splits must never expose a feature vector on two sides (reviewer's leakage issue)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import (
    TabularEncoder,
    feature_groups,
    load_and_preprocess,
    resolve_duplicates,
    row_hashes,
    split_indices,
)


def _toy_frame(n: int = 6000, seed: int = 0) -> pd.DataFrame:
    """Flows with heavy duplication, near-duplicates, label conflicts and rare categories."""
    rng = np.random.default_rng(seed)
    label = rng.integers(0, 2, n)
    df = pd.DataFrame({
        "src_ip": rng.integers(0, 50, n).astype(str),
        "proto": rng.choice(["tcp", "udp", "icmp"], n),
        "service": rng.choice(["dns", "http", "-"], n, p=[0.2, 0.3, 0.5]),
        "dns_query": [f"host{v}" for v in rng.integers(0, 400, n)],
        "src_bytes": rng.integers(0, 40, n) * (label + 1),
        "duration": rng.choice([0.0, 0.5, 1.0], n) + rng.integers(0, 4, n) * 1e-6,
        "label": label,
        "type": np.where(label == 0, "normal", rng.choice(["dos", "xss", "mitm"], n, p=[.6, .3, .1])),
    })
    # exact copies, among which contradictory labels
    copies = df.sample(n // 2, random_state=seed, replace=True)
    flipped = df.sample(30, random_state=seed + 1).assign(label=lambda d: 1 - d["label"], type="dos")
    flipped.loc[flipped["label"] == 0, "type"] = "normal"
    return pd.concat([df, copies, flipped], ignore_index=True).sample(frac=1, random_state=seed)


def _cfg(tmp_path, seed: int = 42, **data):
    csv = tmp_path / f"toy_{seed}.csv"
    if not csv.exists():
        _toy_frame(seed=seed).to_csv(csv, index=False)
    defaults = dict(csv_path=str(csv), label_column="label", binary=True, normal_value=0, test_size=0.2,
                    val_size=0.1, drop_columns=["src_ip"], extra_label_columns=["type"], max_categories=8,
                    log_transform=True, frequency_encoding=True, duplicate_policy="drop",
                    conflict_policy="drop", timing_columns=["duration"], strict_duplicates=False,
                    aux_label_column="type")
    defaults.update(data)
    return SimpleNamespace(seed=seed, data=SimpleNamespace(**defaults))


def _shared(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.isin(row_hashes(b), row_hashes(a)).sum())


def test_feature_groups_is_exact_and_matches_pandas():
    df = pd.DataFrame({"a": ["x", "x", "y", None, None], "b": [1.0, 1.0, 1.0, 2.0, 2.0]})
    g = feature_groups(df)
    assert g[0] == g[1] and g[3] == g[4] and len(set(g)) == 3
    assert len(set(feature_groups(df, ignore=["a"]))) == 2
    big = _toy_frame().drop(columns=["label", "type"])
    assert len(set(feature_groups(big))) == len(big.drop_duplicates())


def test_conflicts_dropped_or_resolved_by_majority():
    groups = np.array([0, 0, 0, 1, 1, 2, 3, 3])
    y = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    aux = np.array([5, 6, 0, 0, 7, 8, 0, 0])
    keep, ynew, _, stats = resolve_duplicates(groups, y, aux, "drop")
    assert list(groups[keep]) == [2, 3] and list(ynew) == [1, 0]
    assert stats["conflicting_vectors"] == 2 and stats["conflicting_rows"] == 5
    keep, ynew, anew, stats = resolve_duplicates(groups, y, aux, "majority")
    assert list(groups[keep]) == [0, 2, 3] and list(ynew) == [1, 1, 0]   # group 1 is a tie
    assert anew[0] in (5, 6) and stats["removed_conflicting_vectors"] == 1


@pytest.mark.parametrize("policy,strict", [("drop", False), ("group", False), ("drop", True), ("group", True)])
def test_no_overlap_on_raw_and_encoded_vectors(tmp_path, policy, strict):
    cfg = _cfg(tmp_path, duplicate_policy=policy, strict_duplicates=strict)
    X_tr, X_val, X_te, y_tr, y_val, y_te, _, _, meta = load_and_preprocess(cfg)
    leak = meta["leakage"]
    assert all(v == 0 for v in leak["raw_vector_overlap"].values())
    assert all(v == 0 for v in leak["encoded_overlap_final"].values())
    assert _shared(X_tr, X_te) == 0 and _shared(X_tr, X_val) == 0 and _shared(X_val, X_te) == 0
    assert len(y_tr) == len(X_tr) and len(y_val) == len(X_val) and len(y_te) == len(X_te) > 0
    if strict:
        assert leak["signature_overlap"]["train_test_rows"] == 0


def test_original_protocol_really_leaks(tmp_path):
    """The audit must be able to see the problem: policy none reproduces the overlap."""
    cfg = _cfg(tmp_path, duplicate_policy="none")
    X_tr, _, X_te, *_, meta = load_and_preprocess(cfg)
    assert meta["leakage"]["raw_vector_overlap"]["train_test_rows"] > 0
    assert _shared(X_tr, X_te) > 0


def test_drop_policy_leaves_one_record_per_vector(tmp_path):
    cfg = _cfg(tmp_path)
    *_, meta = load_and_preprocess(cfg)
    leak = meta["leakage"]
    assert leak["rows_after_duplicate_policy"] == (
        leak["unique_feature_vectors"] - leak["removed_conflicting_vectors"])
    assert leak["conflicting_vectors"] > 0


def test_strict_policy_keeps_one_record_per_signature(tmp_path):
    cfg = _cfg(tmp_path, strict_duplicates=True)
    *_, y_te, _, _, meta = load_and_preprocess(cfg)
    leak = meta["leakage"]
    assert leak["signature_overlap"]["largest_signature_rows"] == 1
    assert leak["signature_overlap"]["train_test_rows"] == 0 and not meta["signature_seen_te"].any()
    assert len(meta["signature_seen_te"]) == len(y_te)
    exact = load_and_preprocess(_cfg(tmp_path))[-1]["leakage"]
    assert leak["rows_after_duplicate_policy"] < exact["rows_after_duplicate_policy"]


def test_encoders_are_fitted_on_training_rows_only(tmp_path, monkeypatch):
    """The encoder must never see the validation or test rows."""
    fitted_on = []
    original = TabularEncoder.fit

    def spy(self, X):
        fitted_on.append(len(X))
        return original(self, X)

    monkeypatch.setattr(TabularEncoder, "fit", spy)
    X_tr, X_val, X_te, *_ = load_and_preprocess(_cfg(tmp_path))
    assert fitted_on == [len(X_tr)] and len(X_val) > 0 and len(X_te) > 0
    assert X_tr.max(axis=0).max() == 1.0 and X_tr.min(axis=0).min() == 0.0


def test_group_split_keeps_groups_together():
    rng = np.random.default_rng(1)
    groups = rng.integers(0, 300, 3000)
    y = (groups % 3 == 0).astype(int)
    tr, val, te = split_indices(y, y, groups, 0.2, 0.1, seed=3)
    assert not set(groups[tr]) & set(groups[te])
    assert not set(groups[tr]) & set(groups[val])
    assert not set(groups[val]) & set(groups[te])
    assert len(tr) + len(val) + len(te) == 3000
    assert abs(len(te) / 3000 - 0.2) < 0.03 and abs(y[te].mean() - y.mean()) < 0.03


def test_rare_classes_do_not_break_the_split():
    """A rare (label, category) pair falls back to the label, a singleton class to no stratification."""
    y = np.array([0] * 400 + [1] * 400)
    strat = y.copy()
    strat[:2] = 7                  # 2 rows: can reach the validation level with a single row
    tr, val, te = split_indices(y, strat, None, 0.2, 0.1, seed=0)
    assert len(tr) + len(val) + len(te) == 800
    y_single = y.copy()
    y_single[0] = 2
    with pytest.warns(UserWarning):
        tr, val, te = split_indices(y_single, y_single, None, 0.2, 0.1, seed=0)
    assert len(tr) + len(val) + len(te) == 800


def test_signature_overlap_describes_the_final_test_set(tmp_path):
    *_, y_te, _, _, meta = load_and_preprocess(_cfg(tmp_path, max_categories=2))
    leak = meta["leakage"]
    assert leak["signature_overlap"]["test_rows"] == len(y_te) == leak["split_sizes"]["test"]
    assert leak["purged_after_encoding"]["test_rows"] > 0     # rare categories collapsed by the encoder


def test_row_hash_treats_negative_zero_as_zero():
    a = np.array([[0.0, 1.0]], dtype=np.float32)
    b = np.array([[-0.0, 1.0]], dtype=np.float32)
    assert row_hashes(a)[0] == row_hashes(b)[0]
