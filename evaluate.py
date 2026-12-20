"""Re-evaluate a saved checkpoint on the test split (no training, no choice made here).

How the model was selected, and what this script reports:
    1. Training keeps the round with the best VALIDATION F1 (ties: lower validation cross-entropy).
    2. The same criterion chooses the weights (that round or the average of the last rounds), the
       head blend and the kNN-memory settings. They are stored in the checkpoint.
    3. Accuracy, F1, FAR ... on the TEST split are computed once, afterwards, and reported only.

Usage:
    python main.py --config config.yaml                                    # writes the checkpoint
    python evaluate.py --checkpoint results_r1/main/model_binary.pt
"""
from __future__ import annotations

import argparse
import json
import os
from types import SimpleNamespace

import numpy as np
import torch

from src.config import load_config
from src.data.preprocessing import TabularEncoder, encode_splits, load_and_split
from src.evaluation import evaluate_model
from src.features.cnn_extractor import CNNFeatureExtractor
from src.federated import stages
from src.federated.partition import make_partition
from src.federated.trainer import build_memory
from src.pipeline import _json_safe, build_model_fn
from src.utils.logger import get_logger
from src.utils.seed import set_seed
from src.utils.stats import cluster_bootstrap, cluster_counts


def rebuild_data(cfg, ckpt, logger):
    """Splits and features of the checkpoint, without training anything.

    The split and the encoders are deterministic; the CNN-AE and the PLE bins come from the checkpoint.
    Only the real training flows are needed (kNN memory): no synthetic flow is generated.
    """
    table = load_and_split(cfg, logger)
    fl, tr = cfg.federated, table.tr_idx
    strat = table.y_aux[tr] if table.y_aux is not None else table.y[tr]
    parts = make_partition(fl.partition, fl.num_clients, strat, cfg.seed, fl.dirichlet_alpha,
                           table.hosts[tr] if table.hosts is not None else None)
    c = cfg.data
    if fl.stages == "federated":
        enc = stages.fit_encoder([table.X_df.iloc[tr[p]] for p in parts], stages.StageLedger(), c.max_categories,
                                 c.log_transform, c.frequency_encoding, fl.min_category_count)
    else:
        enc = TabularEncoder(c.max_categories, c.log_transform, c.frequency_encoding).fit(table.X_df.iloc[tr])
    X_tr, X_val, X_te, y_tr, y_val, y_te, num_classes, class_names, meta = encode_splits(cfg, table, enc, logger)
    if ckpt["extractor"] is not None:
        ext = CNNFeatureExtractor.from_state(ckpt["extractor"], cfg.device)
        X_tr, X_val, X_te = ext.transform(X_tr), ext.transform(X_val), ext.transform(X_te)
    return SimpleNamespace(X_tr=X_tr, y_tr=y_tr, X_val=X_val, y_val=y_val, X_te=X_te, y_te=y_te, parts=parts,
                           num_classes=num_classes, class_names=class_names, y_aux_te=meta["y_aux_te"],
                           aux_names=meta["aux_names"], session_te=meta["session_te"], leakage=meta["leakage"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default=None, help="JSON report (default: evaluation.json next to the checkpoint)")
    args = ap.parse_args()
    logger = get_logger()
    cfg = load_config(args.config)
    ckpt = torch.load(args.checkpoint, map_location=cfg.device, weights_only=True)

    set_seed(cfg.seed)
    d = rebuild_data(cfg, ckpt, logger)
    if d.leakage["split_fingerprint"] != ckpt["split_fingerprint"]:
        raise SystemExit("The configuration does not rebuild the test split of this checkpoint.")
    model = build_model_fn(cfg, ckpt["input_dim"], ckpt["num_classes"], ckpt["num_aux"])().to(cfg.device)
    model.load_state_dict(ckpt["state_dict"])
    model.head_blend, model.aux_normal_index = ckpt["head_blend"], ckpt["aux_normal_index"]
    model.memory = None
    if ckpt["memory"]:
        memory = build_memory(model, d.X_tr, d.y_tr, d.parts, None, cfg.device)
        memory.lam, memory.k, memory.tau = (ckpt["memory"][k] for k in ("lam", "k", "tau"))
        model.memory = memory

    report, _, p = evaluate_model(model, d, cfg.device)
    report["status"] = ckpt["status"]
    if d.num_classes == 2 and d.session_te is not None:
        report["interval_95_cluster_bootstrap_host_pairs"] = cluster_bootstrap(
            [cluster_counts(d.y_te, p.argmax(1), d.session_te)])
        report["host_pairs_in_test"] = int(len(np.unique(d.session_te)))
    out = args.out or os.path.join(os.path.dirname(args.checkpoint), "evaluation.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(_json_safe(report), fh, indent=2)
    print(json.dumps(_json_safe({k: report[k] for k in ("metrics", "per_class") if k in report}), indent=2))
    for row in report.get("fixed_far", []):
        print(f"FAR {100 * row['target_far']:.1f} %: detection {100 * row['test_roc_detection']:.2f} % on the test ROC; "
              f"with the validation threshold {100 * row['validation_threshold_detection']:.2f} % "
              f"at an obtained FAR of {100 * row['far_obtained']:.2f} %")
    print(f"Full report: {out}")


if __name__ == "__main__":
    main()
