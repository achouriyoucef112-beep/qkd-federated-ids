"""How much did duplicate records inflate the earlier results?

Re-creates the original split (duplicates allowed on both sides, stratified on
the label only) and scores the predictions saved by that run separately on the
test rows whose exact feature vector also occurs in the training rows ("seen")
and on the others ("unseen"). Nothing is retrained.

Run from the project root:
    python -m experiments.leakage_audit
"""
from __future__ import annotations

import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import load_config
from src.data.preprocessing import _build_labels, feature_groups, read_flows
from src.utils.metrics import evaluate_from_predictions


def _load_features(cfg):
    df = read_flows(cfg.data.csv_path)
    y = _build_labels(df[cfg.data.label_column], cfg.data.binary, cfg.data.normal_value)[0]
    drop = set(cfg.data.drop_columns) | {cfg.data.label_column} | set(cfg.data.extra_label_columns)
    return df[[c for c in df.columns if c not in drop]], y


def main(config_path: str = os.path.join(_ROOT, "config.yaml"), legacy_dir: str = "results",
         legacy_seed: int = 42) -> pd.DataFrame:
    cfg = load_config(config_path)
    os.makedirs(cfg.output_dir, exist_ok=True)
    X, y = _load_features(cfg)
    vectors = feature_groups(X)
    signature = feature_groups(X, ignore=cfg.data.timing_columns)
    tr, te = train_test_split(np.arange(len(y)), test_size=cfg.data.test_size,
                              random_state=legacy_seed, stratify=y)
    seen = np.isin(vectors[te], vectors[tr])
    summary = {
        "rows": len(y), "unique_feature_vectors": int(vectors.max()) + 1,
        "rows_repeating_an_earlier_vector": len(y) - int(vectors.max()) - 1,
        "unique_signatures_without_timing": int(signature.max()) + 1,
        "legacy_test_rows": len(te), "legacy_test_rows_seen_in_train": int(seen.sum()),
        "legacy_test_seen_share": float(seen.mean()),
        "legacy_test_rows_signature_seen_in_train": int(np.isin(signature[te], signature[tr]).sum()),
    }
    with open(os.path.join(cfg.output_dir, "leakage_audit.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))

    path = os.path.join(legacy_dir, "baseline_predictions.npz")
    if not os.path.exists(path):
        print(f"{path} not found: per-method table skipped")
        return pd.DataFrame()
    z = np.load(path, allow_pickle=False)
    if not np.array_equal(z["y_true"], y[te]):
        raise RuntimeError(f"{path} was not produced by the re-created split")
    rows = []
    for i, name in enumerate(str(n) for n in z["names"]):
        p = z[f"pred_{i}"]
        for subset, mask in (("all", np.ones_like(seen)), ("seen", seen), ("unseen", ~seen)):
            m = evaluate_from_predictions(y[te][mask], p[mask])
            rows.append({"method": name, "subset": subset, **m})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(cfg.output_dir, "leakage_audit.csv"), index=False)
    print(df[["method", "subset", "n", "errors", "accuracy", "far", "attack_recall"]].to_string(index=False))
    return df


if __name__ == "__main__":
    main()
