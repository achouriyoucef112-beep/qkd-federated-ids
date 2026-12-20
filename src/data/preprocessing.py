"""Load and preprocess the BoT-IoT / ToN-IoT CSV datasets.

Steps:
  1. read the CSV,
  2. drop identifier / leakage columns,
  3. build labels (binary normal-vs-attack, or multi-class),
  4. resolve duplicate feature vectors (``duplicate_policy``), BEFORE splitting,
  5. stratified train / validation / test split that never places one feature
     vector on two sides (done BEFORE any fitting -> no leakage),
  6. categorical columns: keep the ``max_categories`` most frequent values
     (learned on the training rows only) and one-hot encode them; rare values ->
     "__other__", plus a frequency-encoding column per categorical feature,
  7. heavy-tailed numeric columns -> ``log1p`` (byte / packet counters span
     many orders of magnitude; without this, Min-Max squashes almost every
     value to ~0 and neural models cannot separate them),
  8. coerce to numeric, clean NaN / inf,
  9. Min-Max scale (fit on the training rows only),
 10. purge validation / test rows that became identical to a training row once
     encoded, then check that no overlap is left (see ``leakage`` in the meta).

Tree models are invariant to the monotonic ``log1p`` transform, so the same
preprocessed matrix is a fair input for every method (proposed + baselines).
"""
from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


def _build_labels(y_raw: pd.Series, binary: bool, normal_value) -> Tuple[np.ndarray, int, List[str]]:
    """Return integer labels, the number of classes and the class names."""
    if binary:
        is_numeric = pd.api.types.is_numeric_dtype(y_raw)
        uniques = set(pd.unique(y_raw.dropna()))
        if is_numeric and uniques.issubset({0, 1}):
            vals = y_raw.fillna(0).astype(int).to_numpy()
            # Respect ``normal_value`` even for 0/1-encoded columns: some
            # dataset exports encode normal=1 / attack=0, in which case the
            # labels must be inverted so that "attack" is always class 1.
            try:
                normal_int = int(normal_value)
            except (TypeError, ValueError):
                normal_int = 0
            if normal_int not in (0, 1):
                normal_int = 0
            y = (vals != normal_int).astype(np.int64)
        else:
            normal = str(normal_value).lower()
            labels_lower = y_raw.astype(str).str.lower()
            if (labels_lower == normal).sum() == 0:
                sample = list(pd.unique(y_raw))[:6]
                raise ValueError(
                    f"normal_value={normal_value!r} did not match any value in "
                    f"label_column '{y_raw.name}', so every row would be labelled "
                    f"'attack'. Set normal_value to the column's normal class "
                    f"(values seen include: {sample})."
                )
            y = (labels_lower != normal).astype(int).to_numpy()
        return y, 2, ["normal", "attack"]

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw.astype(str))
    return y, len(encoder.classes_), [str(c) for c in encoder.classes_]


def _is_categorical(s: pd.Series) -> bool:
    return (
        pd.api.types.is_object_dtype(s)
        or pd.api.types.is_string_dtype(s)
        or isinstance(s.dtype, pd.CategoricalDtype)
        or pd.api.types.is_bool_dtype(s)
    )


class TabularEncoder:
    """Train-fitted encoder: top-K one-hot + frequency encoding + log1p + Min-Max."""

    def __init__(self, max_categories: int = 32, log_transform: bool = True,
                 frequency_encoding: bool = True) -> None:
        self.max_categories = max_categories
        self.log_transform = log_transform
        self.frequency_encoding = frequency_encoding
        self.cat_cols: List[str] = []
        self.num_cols: List[str] = []
        self.keep: Dict[str, List[str]] = {}
        self.freq: Dict[str, Dict[str, float]] = {}
        self.log_cols: List[str] = []
        self.log_offset: Dict[str, float] = {}
        self.columns_: List[str] = []
        self.scaler = MinMaxScaler(clip=True)

    def _raw_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        parts = []
        for c in self.cat_cols:
            values = X[c].astype(str).fillna("__nan__")
            s, kept = values, self.keep[c]
            s = s.where(s.isin(kept), "__other__")
            dummies = pd.get_dummies(
                pd.Categorical(s, categories=kept + ["__other__"]), prefix=c, dtype=np.float32
            )
            dummies.index = X.index
            parts.append(dummies)
            if self.frequency_encoding:
                f = values.map(self.freq[c]).fillna(0.0).astype(np.float32)
                parts.append(f.rename(f"{c}__freq").to_frame())
        if self.num_cols:
            num = X[self.num_cols].apply(pd.to_numeric, errors="coerce")
            num = num.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float64)
            for c in self.log_cols:
                v = num[c].to_numpy()
                # log1p(|v| / c): c = half the smallest positive magnitude seen
                # in TRAIN. For integer counters (c = 0.5) this is ~log1p; for
                # fine-grained real-valued columns (e.g. duration in seconds,
                # min ~1e-6) it spreads the many tiny values over the range
                # instead of collapsing them onto ~0 like plain log1p would.
                num[c] = np.sign(v) * np.log1p(np.abs(v) / self.log_offset[c])
            parts.append(num.astype(np.float32))
        out = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=X.index)
        return out

    def _set_vocabulary(self, col: str, counts: Dict[str, int], n_rows: int) -> None:
        """Top-K values (ties broken by name, so the result does not depend on the row order)."""
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))
        self.keep[col] = [str(v) for v, _ in ranked[: self.max_categories]]
        self.freq[col] = {v: c / max(n_rows, 1) for v, c in ranked}

    def fit(self, X: pd.DataFrame) -> "TabularEncoder":
        self.cat_cols = [c for c in X.columns if _is_categorical(X[c])]
        self.num_cols = [c for c in X.columns if c not in self.cat_cols]
        for c in self.cat_cols:
            vc = X[c].astype(str).fillna("__nan__").value_counts()
            self._set_vocabulary(c, vc.to_dict(), len(X))
        if self.log_transform:
            num = X[self.num_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
            # log-scale only heavy-tailed columns (large dynamic range)
            self.log_cols, self.log_offset = [], {}
            for c in self.num_cols:
                a = num[c].abs().to_numpy(dtype=np.float64)
                pos = a[a > 0]
                if pos.size == 0:
                    continue
                if pos.max() / pos.min() > 1e3 or pos.max() > 100.0:
                    self.log_cols.append(c)
                    self.log_offset[c] = float(pos.min()) / 2.0
        raw = self._raw_frame(X)
        self.columns_ = list(raw.columns)
        self.scaler.fit(raw.to_numpy(dtype=np.float32))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        raw = self._raw_frame(X).reindex(columns=self.columns_, fill_value=0.0)
        return self.scaler.transform(raw.to_numpy(dtype=np.float32)).astype(np.float32)

    def meta(self) -> Dict:
        """Column groups of the encoded matrix (used by the VAE / PLE stages)."""
        pos = {c: i for i, c in enumerate(self.columns_)}
        onehot_groups = []
        for c in self.cat_cols:
            names = [f"{c}_{v}" for v in self.keep[c] + ["__other__"]]
            idx = [pos[n] for n in names if n in pos]
            if len(idx) > 1:
                onehot_groups.append(np.asarray(idx, dtype=np.int64))
        continuous = [pos[f"{c}__freq"] for c in self.cat_cols if f"{c}__freq" in pos]
        continuous += [pos[c] for c in self.num_cols if c in pos]
        return {"columns": list(self.columns_), "onehot_groups": onehot_groups,
                "continuous": sorted(continuous)}


def feature_groups(X_df: pd.DataFrame, ignore: Sequence[str] = ()) -> np.ndarray:
    """Group id of every row: same id <=> same value in every non-ignored column.

    Built column by column from exact codes, so there are no hash collisions and
    no rounding: two rows are grouped only if they are truly identical.
    """
    gid = np.zeros(len(X_df), dtype=np.int64)
    for c in X_df.columns:
        if c in ignore:
            continue
        codes, uniques = pd.factorize(X_df[c], use_na_sentinel=False)
        gid = pd.factorize(gid * len(uniques) + codes)[0]
    return gid


def resolve_duplicates(groups: np.ndarray, y: np.ndarray, y_aux: Optional[np.ndarray] = None,
                       conflict_policy: str = "drop"):
    """Keep one record per feature vector.

    A vector seen under several labels is a contradiction: ``conflict_policy``
    "drop" removes it, "majority" keeps it under its most frequent label (ties
    have no majority and are always removed). The auxiliary target of a kept
    record is the most frequent one among its rows carrying the kept label.

    Returns (kept row positions, their y, their y_aux, statistics).
    """
    d = pd.DataFrame({"g": groups, "y": y})
    counts = d.groupby(["g", "y"]).size().unstack(fill_value=0)
    conflict = (counts > 0).sum(axis=1) > 1
    tie = counts.eq(counts.max(axis=1), axis=0).sum(axis=1) > 1
    remove = conflict if conflict_policy == "drop" else tie
    majority = counts.idxmax(axis=1)

    first = d.drop_duplicates("g")
    first = first[~first["g"].map(remove).to_numpy()]
    keep = first.index.to_numpy()
    y_new = first["g"].map(majority).to_numpy(dtype=np.int64)

    aux_new = None
    if y_aux is not None:
        d["a"] = y_aux
        same = d[d["y"].to_numpy() == d["g"].map(majority).to_numpy()]
        top = same.groupby(["g", "a"]).size().rename("n").reset_index()
        top = top.sort_values(["g", "n", "a"], ascending=[True, False, True]).drop_duplicates("g")
        aux_new = first["g"].map(top.set_index("g")["a"]).to_numpy(dtype=np.int64)

    stats = {"conflict_policy": conflict_policy,
             "conflicting_vectors": int(conflict.sum()),
             "conflicting_rows": int(d["g"].map(conflict).sum()),
             "removed_conflicting_vectors": int(remove.sum())}
    return keep, y_new, aux_new, stats


def split_indices(y: np.ndarray, strat: np.ndarray, groups: Optional[np.ndarray],
                  test_size: float, val_size: float, seed: int, fold: int = 0,
                  group_val: bool = True):
    """Stratified train / validation / test positions.

    With ``groups``, rows of a group always stay together (StratifiedGroupKFold:
    fold number ``fold`` of round(1/size) folds is held out at each of the two levels).
    ``group_val=False`` draws the validation rows record by record from the training groups
    (a handful of source hosts cannot fill three host-disjoint sides with both classes).
    """
    def usable(pos: np.ndarray) -> Optional[np.ndarray]:
        """The finest target whose classes all have 2+ rows among ``pos`` (split-level check)."""
        for target in (strat[pos], y[pos]):
            if np.unique(target, return_counts=True)[1].min() >= 2:
                return target
        warnings.warn("A class has <2 samples: this split is not stratified.")
        return None

    idx = np.arange(len(y))
    if groups is None:
        rest, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=usable(idx))
        if val_size <= 0:
            return rest, rest[:0], te
        tr, val = train_test_split(rest, test_size=val_size, random_state=seed, stratify=usable(rest))
        return tr, val, te

    def hold_out(pos: np.ndarray, size: float) -> Tuple[np.ndarray, np.ndarray]:
        folds = int(round(1.0 / size))
        if abs(1.0 / folds - size) > 1e-9:
            warnings.warn(f"Group-aware split: size {size} rounded to 1/{folds}.")
        sgkf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        keep, out = list(sgkf.split(pos, strat[pos], groups[pos]))[fold % folds]
        return pos[keep], pos[out]

    rest, te = hold_out(idx, test_size)
    if val_size <= 0:
        return rest, rest[:0], te
    if group_val:
        tr, val = hold_out(rest, val_size)
    else:
        tr, val = train_test_split(rest, test_size=val_size, random_state=seed, stratify=usable(rest))
    return tr, val, te


def host_groups(df: pd.DataFrame, host_columns: Sequence[str], split_by: str) -> Optional[np.ndarray]:
    """Group id of every flow: its unordered host pair ("session") or its first host ("host")."""
    cols = [c for c in host_columns if c in df.columns]
    if not cols:
        return None
    a = df[cols[0]].astype(str)
    if split_by == "host" or len(cols) < 2:
        return pd.factorize(a)[0]
    b = df[cols[1]].astype(str)
    return pd.factorize(np.where(a <= b, a + "|" + b, b + "|" + a))[0]


def row_hashes(X: np.ndarray) -> np.ndarray:
    """64-bit digest per encoded row: rows sharing it are identical for the model."""
    X = np.asarray(X, dtype=np.float32) + 0.0   # -0.0 -> 0.0
    return np.fromiter(
        (int.from_bytes(hashlib.blake2b(r.tobytes(), digest_size=8).digest(), "little") for r in X),
        dtype=np.uint64, count=len(X))


def read_flows(csv_path: str) -> pd.DataFrame:
    """Read the dataset CSV, cleaning the header (spaces, byte-order mark)."""
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = [str(c).strip().lstrip("﻿") for c in df.columns]
    return df


@dataclass
class SplitTable:
    """Deduplicated records and their split, before any encoder is fitted."""
    X_df: pd.DataFrame
    y: np.ndarray
    y_aux: Optional[np.ndarray]
    aux_names: List[str]
    num_classes: int
    class_names: List[str]
    vectors: np.ndarray
    signature: np.ndarray
    sessions: Optional[np.ndarray]      # unordered host pair: split groups and bootstrap clusters only
    hosts: Optional[np.ndarray]         # source host: split groups and host partition only
    row_id: np.ndarray                  # position in the original CSV
    tr_idx: np.ndarray
    val_idx: np.ndarray
    te_idx: np.ndarray
    timing: List[str]
    leakage: Dict


def load_and_preprocess(cfg, logger=None):
    """Centrally fitted encoder: X_tr, X_val, X_te, y_tr, y_val, y_te, num_classes, class_names, meta."""
    table = load_and_split(cfg, logger)
    enc = TabularEncoder(
        max_categories=getattr(cfg.data, "max_categories", 32),
        log_transform=getattr(cfg.data, "log_transform", True),
        frequency_encoding=getattr(cfg.data, "frequency_encoding", True),
    ).fit(table.X_df.iloc[table.tr_idx])        # training rows only (validation excluded)
    return encode_splits(cfg, table, enc, logger)


def load_and_split(cfg, logger=None) -> SplitTable:
    """Read the CSV, build the labels, resolve the duplicates and split. Nothing is fitted here.

    ``cfg.data.split_by`` "session" or "host" keeps whole host groups on one side.
    """
    def log(msg: str) -> None:
        (logger.info if logger else print)(msg)

    df = read_flows(cfg.data.csv_path)
    log(f"Loaded dataset: {df.shape[0]} rows x {df.shape[1]} columns")
    host_cols = list(getattr(cfg.data, "host_columns", []) or [])
    sessions = host_groups(df, host_cols, "session")
    hosts = host_groups(df, host_cols, "host")
    row_id = np.arange(len(df))

    drop = [c for c in cfg.data.drop_columns if c in df.columns]
    if drop:
        df = df.drop(columns=drop)
        log(f"Dropped identifier columns: {drop}")

    if cfg.data.label_column not in df.columns:
        raise ValueError(
            f"label_column '{cfg.data.label_column}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    y_raw = df[cfg.data.label_column]
    label_like = [cfg.data.label_column] + [
        c for c in cfg.data.extra_label_columns if c in df.columns
    ]
    X_df = df.drop(columns=list(dict.fromkeys(label_like)))

    y, num_classes, class_names = _build_labels(y_raw, cfg.data.binary, cfg.data.normal_value)

    # Optional fine-grained auxiliary target (e.g. ToN-IoT "type" = attack
    # category). It is NEVER an input feature: it is removed from X above and
    # only used as an extra training target (multi-task supervision).
    aux_col = getattr(cfg.data, "aux_label_column", None)
    y_aux, aux_names = None, []
    if aux_col and aux_col in df.columns and aux_col != cfg.data.label_column:
        aux_enc = LabelEncoder()
        y_aux = aux_enc.fit_transform(df[aux_col].astype(str)).astype(np.int64)
        aux_names = [str(c) for c in aux_enc.classes_]
        log(f"Auxiliary training target '{aux_col}': {len(aux_names)} classes (not an input feature)")
    log(f"Task: {'binary' if cfg.data.binary else 'multi-class'} | classes: {num_classes}")

    # ---- duplicate feature vectors --------------------------------------------
    policy = cfg.data.duplicate_policy
    if policy not in ("drop", "group", "none"):
        raise ValueError(f"Unknown duplicate_policy: {policy!r} (drop | group | none)")
    n_rows = len(X_df)
    vectors = feature_groups(X_df)
    # Signature = the record without its timing columns: flows that differ only by
    # their measured duration. Near-duplicates survive exact deduplication and one
    # signature can hold thousands of flows, so they are always reported and, with
    # strict_duplicates, count as one and the same flow.
    timing = [c for c in cfg.data.timing_columns if c in X_df.columns]
    signature = feature_groups(X_df, ignore=timing)
    same_flow = signature if cfg.data.strict_duplicates else vectors
    n_vectors = int(vectors.max()) + 1 if n_rows else 0
    leakage: Dict = {"duplicate_policy": policy, "strict_duplicates": bool(cfg.data.strict_duplicates),
                     "rows_loaded": n_rows, "unique_feature_vectors": n_vectors,
                     "rows_repeating_an_earlier_vector": n_rows - n_vectors}
    log(f"Feature vectors: {n_vectors} unique / {n_rows} rows "
        f"({100.0 * (n_rows - n_vectors) / max(n_rows, 1):.2f} % repeat an earlier record)")
    if policy == "drop":
        keep, y, y_aux, stats = resolve_duplicates(same_flow, y, y_aux, cfg.data.conflict_policy)
        X_df, vectors, signature = X_df.iloc[keep].reset_index(drop=True), vectors[keep], signature[keep]
        row_id = row_id[keep]
        sessions = sessions[keep] if sessions is not None else None
        hosts = hosts[keep] if hosts is not None else None
        leakage.update(stats)
        log(f"Removed {n_rows - len(keep)} duplicate rows; {stats['conflicting_vectors']} vectors "
            f"carried contradictory labels ({stats['conflicting_rows']} rows, "
            f"{stats['removed_conflicting_vectors']} removed) -> {len(keep)} records")

    # ---- group-aware train / validation / test split ---------------------------
    strat = y if (policy == "none" or y_aux is None) else y * 1000 + y_aux   # (label, attack category)
    # "none" is the original, leaky protocol; after "drop" every record is unique.
    groups = same_flow if policy == "group" else None
    split_by = getattr(cfg.data, "split_by", "record")
    if split_by not in ("record", "session", "host"):
        raise ValueError(f"Unknown split_by: {split_by!r} (record | session | host)")
    if split_by != "record":
        if policy != "drop":
            raise ValueError("split_by session / host needs duplicate_policy: drop")
        groups = sessions if split_by == "session" else hosts
        if groups is None:
            raise ValueError(f"split_by {split_by!r} needs host_columns present in the CSV: {host_cols}")
    val_size = float(cfg.data.val_size or 0.0)
    tr_idx, val_idx, te_idx = split_indices(y, strat, groups, cfg.data.test_size, val_size, cfg.seed,
                                           fold=int(getattr(cfg.data, "split_fold", 0)),
                                           group_val=split_by != "host")

    leakage["rows_after_duplicate_policy"] = len(y)

    leakage["split_by"] = split_by
    return SplitTable(X_df=X_df, y=y, y_aux=y_aux, aux_names=aux_names, num_classes=num_classes,
                      class_names=class_names, vectors=vectors, signature=signature, sessions=sessions,
                      hosts=hosts, row_id=row_id, tr_idx=tr_idx, val_idx=val_idx, te_idx=te_idx,
                      timing=timing, leakage=leakage)


def encode_splits(cfg, table: SplitTable, enc: TabularEncoder, logger=None):
    """Apply a fitted encoder, purge the encoded collisions and document the overlap.

    ``meta["leakage"]`` documents the duplicates found and the train / validation /
    test overlap, on the raw feature vectors and on the encoded ones.
    """
    def log(msg: str) -> None:
        (logger.info if logger else print)(msg)

    def overlap(a: np.ndarray, b: np.ndarray) -> int:
        """Number of rows of ``b`` whose key also occurs in ``a``."""
        return int(np.isin(b, a).sum())

    X_df, y, y_aux, leakage = table.X_df, table.y, table.y_aux, table.leakage
    vectors, signature, timing = table.vectors, table.signature, table.timing
    tr_idx, val_idx, te_idx = table.tr_idx, table.val_idx, table.te_idx
    policy = leakage["duplicate_policy"]
    X_tr = enc.transform(X_df.iloc[tr_idx])
    X_val = enc.transform(X_df.iloc[val_idx]) if len(val_idx) else X_tr[:0]
    X_te = enc.transform(X_df.iloc[te_idx])
    log(f"Categorical columns (top-{enc.max_categories} one-hot + freq): {len(enc.cat_cols)} | "
        f"log1p numeric columns: {len(enc.log_cols)}")
    log(f"Feature matrix after encoding: {X_tr.shape[1]} features")

    # ---- what the model actually sees: rare categories fall into "__other__" and
    # float32 scaling can merge close values, so distinct raw vectors may collide.
    h_tr, h_val, h_te = row_hashes(X_tr), row_hashes(X_val), row_hashes(X_te)
    leakage["encoded_overlap_before_purge"] = {
        "train_test_rows": overlap(h_tr, h_te),
        "train_val_rows": overlap(h_tr, h_val),
        "val_test_rows": overlap(h_val, h_te)}
    if leakage["split_by"] != "record":
        keys = table.sessions if leakage["split_by"] == "session" else table.hosts
        seen = np.concatenate([keys[tr_idx], keys[val_idx]])
        shared = len(np.intersect1d(seen, keys[te_idx]))
        leakage["group_overlap"] = {"test_groups_seen_in_training": shared,
                                    "test_groups": len(np.unique(keys[te_idx]))}
        if shared:
            raise RuntimeError(f"{shared} {leakage['split_by']} groups of the test set occur in training")
    if policy != "none":
        keep_val = ~np.isin(h_val, h_tr)
        keep_te = ~np.isin(h_te, np.concatenate([h_tr, h_val[keep_val]]))
        val_idx, X_val, h_val = val_idx[keep_val], X_val[keep_val], h_val[keep_val]
        te_idx, X_te, h_te = te_idx[keep_te], X_te[keep_te], h_te[keep_te]
        leakage["purged_after_encoding"] = {"val_rows": int((~keep_val).sum()),
                                            "test_rows": int((~keep_te).sum())}
    final = {"train_test_rows": overlap(h_tr, h_te), "train_val_rows": overlap(h_tr, h_val),
             "val_test_rows": overlap(h_val, h_te)}
    leakage["encoded_overlap_final"] = final
    if policy != "none" and any(final.values()):
        raise RuntimeError(f"Train / validation / test overlap left after the purge: {final}")
    leakage["raw_vector_overlap"] = {
        "train_test_rows": overlap(vectors[tr_idx], vectors[te_idx]),
        "train_val_rows": overlap(vectors[tr_idx], vectors[val_idx]),
        "val_test_rows": overlap(vectors[val_idx], vectors[te_idx])}
    leakage["signature_overlap"] = {
        "ignored_columns": timing,
        "unique_signatures": len(np.unique(signature)),
        "largest_signature_rows": int(np.unique(signature, return_counts=True)[1].max()),
        "train_test_rows": overlap(signature[tr_idx], signature[te_idx]),
        "test_rows": len(te_idx)}

    y_tr, y_val, y_te = y[tr_idx], y[val_idx], y[te_idx]
    leakage["split_sizes"] = {"train": len(y_tr), "val": len(y_val), "test": len(y_te),
                              "test_class_counts": np.bincount(y_te).tolist()}
    leakage["split_fingerprint"] = hashlib.sha1(np.sort(h_te).tobytes()).hexdigest()[:16]
    log(f"Train: {len(y_tr)} | Validation: {len(y_val)} | Test: {len(y_te)} samples")
    log(f"Overlap report: raw={leakage['raw_vector_overlap']} encoded(final)={final} "
        f"signature={leakage['signature_overlap']}")

    meta = enc.meta()
    meta["aux_names"] = table.aux_names
    meta["y_aux_tr"] = y_aux[tr_idx] if y_aux is not None else None
    meta["y_aux_te"] = y_aux[te_idx] if y_aux is not None else None
    meta["signature_seen_te"] = np.isin(signature[te_idx], signature[tr_idx])
    meta["leakage"] = leakage
    meta["row_id"] = {"train": table.row_id[tr_idx], "val": table.row_id[val_idx], "test": table.row_id[te_idx]}
    # bootstrap clusters of the test flows: near-duplicates and host pairs (never model inputs)
    meta["signature_te"] = signature[te_idx]
    meta["session_te"] = table.sessions[te_idx] if table.sessions is not None else None
    meta["hosts_tr"] = table.hosts[tr_idx] if table.hosts is not None else None
    meta["hosts_val"] = table.hosts[val_idx] if table.hosts is not None else None
    return (X_tr, X_val, X_te, y_tr.astype(np.int64), y_val.astype(np.int64), y_te.astype(np.int64),
            table.num_classes, table.class_names, meta)
