"""Sensitivity of the metrics to the way duplicates and near-duplicates are handled.

Same tabular models, plain preprocessed features, one row per protocol and seed:

    none      -> original protocol: duplicates on both sides of the split
    drop      -> one record per feature vector (primary protocol)
    group     -> every row kept, identical vectors stay on one side
    strict    -> one record per signature (flows differing only by duration count as one)
    no_text   -> "drop", without the free-text fields that may fingerprint the testbed

Group-aware splits send a whole group to one side, and some groups hold thousands of
rows, so one split says little: compare the spread over the seeds. Rows of the CSV
finished with the same code and configuration are kept, so the experiment can resume.

Run from the project root:
    python -m experiments.sensitivity
"""
from __future__ import annotations

import copy
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pandas as pd

from src.baselines.models import get_classical_models
from experiments.study import code_version
from src.config import load_config
from src.data.preprocessing import load_and_preprocess
from src.utils.logger import get_logger
from src.utils.metrics import score_model

TEXT_FIELDS = ["dns_query", "http_uri", "http_user_agent", "ssl_subject", "ssl_issuer", "weird_addl"]
PROTOCOLS = {
    "none": {"duplicate_policy": "none"},
    "drop": {"duplicate_policy": "drop"},
    "group": {"duplicate_policy": "group"},
    "strict": {"duplicate_policy": "drop", "strict_duplicates": True},
    "no_text": {"duplicate_policy": "drop", "extra_drop": TEXT_FIELDS},
}
MODELS = ["Logistic Regression", "Random Forest", "HistGB"]
SEEDS = [42, 7, 123]


def main(config_path: str = os.path.join(_ROOT, "config.yaml")) -> pd.DataFrame:
    logger = get_logger()
    base = load_config(config_path)
    os.makedirs(base.output_dir, exist_ok=True)
    out = os.path.join(base.output_dir, "leakage_sensitivity.csv")
    key = code_version()
    rows = []
    if os.path.exists(out):
        rows = pd.read_csv(out, dtype={"run_key": str}).to_dict("records")
        rows = [r for r in rows if r.get("run_key") == key]
    done = {(r["protocol"], int(r["seed"]), r["method"]) for r in rows}

    for seed in SEEDS:
        for protocol, changes in PROTOCOLS.items():
            if all((protocol, seed, m) in done for m in MODELS):
                continue
            cfg = copy.deepcopy(base)
            cfg.seed = seed
            cfg.data.strict_duplicates = False
            for name, value in changes.items():
                if name == "extra_drop":
                    cfg.data.drop_columns = list(cfg.data.drop_columns) + value
                else:
                    setattr(cfg.data, name, value)
            logger.info("=" * 60 + f"\nPROTOCOL: {protocol}, seed {seed}\n" + "=" * 60)
            X_tr, _, X_te, y_tr, _, y_te, _, _, meta = load_and_preprocess(cfg, logger)
            leak = meta["leakage"]
            models = get_classical_models(seed=seed)
            for name in MODELS:
                if (protocol, seed, name) in done:
                    continue
                t0 = time.time()
                models[name].fit(X_tr, y_tr)
                m = score_model(models[name], X_te, y_te)[0]
                rows.append({
                    "run_key": key, "protocol": protocol, "seed": seed, "method": name,
                    "train_rows": len(y_tr), "test_rows": len(y_te),
                    "raw_overlap_test_rows": leak["raw_vector_overlap"]["train_test_rows"],
                    "encoded_overlap_test_rows": leak["encoded_overlap_final"]["train_test_rows"],
                    "signature_overlap_test_rows": leak["signature_overlap"]["train_test_rows"],
                    **m, "train_time_s": time.time() - t0})
                logger.info(f"  {protocol} / seed {seed} / {name}: accuracy={m['accuracy']:.5f} "
                            f"far={m['far']:.5f} recall={m['attack_recall']:.5f} errors={m['errors']}/{m['n']}")
                pd.DataFrame(rows).to_csv(out, index=False)

    df = pd.DataFrame(rows)
    logger.info("\n" + df.groupby(["protocol", "method"], sort=False)[
        ["test_rows", "signature_overlap_test_rows", "accuracy", "macro_f1", "far", "attack_recall"]
    ].agg(["mean", "std"]).to_string())
    return df


if __name__ == "__main__":
    main()
