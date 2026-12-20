"""Every table of the revision, from the saved runs of experiments/study.py (nothing is retrained).

Run from the project root:
    python -m experiments.tables
"""
from __future__ import annotations

import glob
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import pandas as pd

from experiments.study import PROTOCOLS, VARIANTS
from src.utils.metrics import holm_adjust
from src.utils.stats import (
    cluster_bootstrap,
    cluster_counts,
    corrected_t,
    mcnemar_exact,
    mean_interval,
    scores_from_counts,
)

NAMES = {
    "proposed": "Proposed (federated classifier)", "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree", "random_forest": "Random Forest", "hist_gb": "HistGB",
    "gaussian_nb": "Gaussian NB", "mlp": "MLP", "random_forest_tuned": "Random Forest (tuned)",
    "hist_gb_tuned": "HistGB (tuned)", "centralised": "Same classifier, centralised",
    "local_only": "Same classifier, each client alone", "federated_mlp": "Federated MLP",
    "federated_forest": "Federated forest", "e2e_iid": "All stages federated, IID",
    "e2e_dirichlet_0.5": "All stages federated, Dirichlet 0.5",
    "e2e_dirichlet_0.1": "All stages federated, Dirichlet 0.1", "e2e_host": "All stages federated, by host",
    "classifier_dirichlet_0.1": "Classifier federated, Dirichlet 0.1",
    "classifier_host": "Classifier federated, by host", "no_noise": "No training noise",
    "gaussian_noise": "Gaussian noise, fixed sigma", "no_auxiliary_head": "No auxiliary head",
    "no_balancing": "No balancing", "no_feature_extraction": "No CNN-AE / PLE features",
    "no_balancing_no_features": "Neither balancing nor features", "balance_cvae": "CVAE oversampling",
    "balance_oversample": "Random oversampling", "balance_class_weight": "Class weights", "fedprox": "FedProx",
    "fedmedian": "FedMedian", "trimmed_mean": "Trimmed Mean", "krum": "Krum", "qkd": "QKD, no attack",
    "qkd_eve_all_links": "Full interception, all links", "qkd_eve_20pct_pulses": "20 % of pulses, all links",
    "qkd_eve_5pct_pulses": "5 % of pulses, all links", "qkd_eve_one_link": "Full interception, 1 of 5 links",
    "qkd_key_outage_50": "No key half of the time", "qkd_lost_rounds_30": "30 % of rounds lost",
    "qkd_degraded_noniid": "All stages federated, Dirichlet 0.1, outages",
    "poisoned_client_fedavg": "1 poisoned client, FedAvg", "poisoned_client_trimmed": "1 poisoned client, Trimmed Mean",
}
METRICS = ["accuracy", "macro_f1", "attack_precision", "attack_recall", "attack_f1", "far", "mcc", "auc", "pr_auc", "errors"]
REFERENCE = {"balancing": "no_balancing"}       # the balancing group shares one extractor: its control


def load(root: str) -> dict:
    runs = {}
    for f in glob.glob(os.path.join(root, "*", "*", "seed_*.json")):
        with open(f, "r", encoding="utf-8") as fh:
            r = json.load(fh)
        runs[(r["protocol"], r["variant"], int(r["seed"]))] = r
    return runs


def predictions(root: str, protocol: str, variant: str, seed: int):
    return np.load(os.path.join(root, protocol, variant, f"seed_{seed}.npz"))


def usable(r: dict) -> bool:
    return "metrics_not_applicable" not in r


def by_seed(runs: dict) -> pd.DataFrame:
    rows = [{"protocol": p, "variant": v, "group": r["group"], "method": NAMES[v], "seed": s,
             "n_test": r["metrics"]["n"], "deployable": usable(r),
             **{m: (r["metrics"].get(m) if usable(r) else None) for m in METRICS},
             "train_time_s": r.get("train_time_s"), "code_version": r["code_version"]}
            for (p, v, s), r in runs.items()]
    order = {v: i for i, v in enumerate(VARIANTS)}
    df = pd.DataFrame(rows)
    return df.sort_values(["protocol", "variant", "seed"], key=lambda c: c.map(order) if c.name == "variant" else c)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (p, v), g in df.groupby(["protocol", "variant"], sort=False):
        row = {"protocol": p, "variant": v, "group": g["group"].iloc[0], "method": g["method"].iloc[0],
               "seeds": len(g), "mean_test_flows": g["n_test"].mean()}
        for m in METRICS:
            x = g[m].dropna().astype(float)
            lo, hi = mean_interval(x) if len(x) else (np.nan, np.nan)
            row.update({f"{m}_mean": x.mean(), f"{m}_std": x.std(ddof=1), f"{m}_ci_low": lo, f"{m}_ci_high": hi})
        rows.append(row)
    return pd.DataFrame(rows)


def _pairs(root, protocol, a, b, seed):
    """Labels, host pairs and hard predictions of two methods on their common test flows."""
    za, zb = predictions(root, protocol, a, seed), predictions(root, protocol, b, seed)
    _, ia, ib = np.intersect1d(za["row_id"], zb["row_id"], return_indices=True)
    pa, pb = (np.atleast_2d(z["p_attack"])[:, i] > 0.5 for z, i in ((za, ia), (zb, ib)))
    return za["y_true"][ia].astype(int), za["session"][ia], pa.astype(int), pb.astype(int)


def paired(root: str, runs: dict) -> pd.DataFrame:
    """Reference - other, on the test flows that both methods were evaluated on.

    The federated encoders withhold rare categories, so a few more test flows become identical to a
    training flow and are purged; every difference is therefore computed on the common flows.
    Holm adjustment inside each (protocol, group, metric).
    """
    rows = []
    for protocol in PROTOCOLS:
        for group in dict.fromkeys(v[0] for v in VARIANTS.values()):
            if group == "security":
                continue
            ref = REFERENCE.get(group, "proposed")
            block = []
            for v in VARIANTS:
                seeds = sorted(s for (p, w, s) in runs if p == protocol and w == v and (protocol, ref, s) in runs)
                if VARIANTS[v][0] != group or v == ref or not seeds:
                    continue
                sizes = runs[(protocol, ref, seeds[0])]["leakage"]["split_sizes"]
                row = {"protocol": protocol, "group": group, "reference": NAMES[ref], "other": NAMES[v],
                       "variant": v}
                common = {s: _pairs(root, protocol, ref, v, s) for s in seeds}

                def score(y, preds, m):     # several predictions = one model per client: their mean
                    one = np.zeros(len(y), dtype=int)
                    return np.mean([scores_from_counts(cluster_counts(y, p, one))[m][0] for p in preds])
                for m in ("accuracy", "macro_f1", "far", "attack_recall"):
                    diff = [score(y, pa, m) - score(y, pb, m) for y, _, pa, pb in common.values()]
                    t = corrected_t(diff, sizes["test"] / sizes["train"])
                    row.update({"seeds": t["seeds"], f"{m}_diff": t["mean_difference"], f"{m}_ci_low": t["ci_low"],
                                f"{m}_ci_high": t["ci_high"], f"{m}_p": t["p_value"]})
                mc, outside = [], 0
                for s in seeds:
                    y, session, pa, pb = common[s]
                    mc.append(np.median([mcnemar_exact(y, x, z)["mcnemar_p"] for x in pa for z in pb]))
                    boot = cluster_bootstrap([sum(cluster_counts(y, x, session) for x in pa) / len(pa),
                                              sum(cluster_counts(y, z, session) for z in pb) / len(pb)])
                    lo, hi = boot["macro_f1"]
                    outside += int(lo > 0 or hi < 0)
                    if s == seeds[0]:
                        row.update({"cluster_ci_seed": s, "macro_f1_cluster_ci_low": lo, "macro_f1_cluster_ci_high": hi,
                                    "host_pairs_in_test": len(np.unique(session)), "common_test_flows": len(y)})
                row.update({"seeds_with_cluster_ci_excluding_0": outside, "mcnemar_p_median": float(np.median(mc)),
                            "mcnemar_p_below_0.05_seeds": int(np.sum(np.array(mc) < 0.05))})
                block.append(row)
            for m in ("accuracy", "macro_f1", "far", "attack_recall"):
                ps = [r[f"{m}_p"] for r in block]
                if ps and np.isfinite(ps).all():
                    for r, q in zip(block, holm_adjust(ps)):
                        r[f"{m}_p_holm"] = q
            rows += block
    return pd.DataFrame(rows)


def _long(runs: dict, field: str, keys: list) -> pd.DataFrame:
    rows = [{"protocol": p, "variant": v, "method": NAMES[v], "seed": s, **row}
            for (p, v, s), r in runs.items() if usable(r) for row in (r.get(field) or [])]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    values = [c for c in df.columns if c not in {"protocol", "variant", "method", "seed", *keys}]
    out = df.groupby(["protocol", "variant", "method", *keys], sort=False)[values].agg(["mean", "std"])
    out.columns = ["_".join(c) for c in out.columns]
    out.insert(0, "seeds", df.groupby(["protocol", "variant", "method", *keys], sort=False).size())
    return out.reset_index()


def security(runs: dict) -> pd.DataFrame:
    rows = []
    for (p, v, s), r in runs.items():
        if VARIANTS[v][0] != "security" and v != "proposed":
            continue
        q, st = r.get("qkd") or {}, r["status"]
        row = {"protocol": p, "scenario": "no QKD" if v == "proposed" else NAMES[v], "variant": v, "seed": s,
               "mean_qber": q.get("mean_qber"), "max_qber": q.get("max_qber"),
               "sessions": q.get("exchanges", 0), "keys_agreed": q.get("keys_agreed", 0),
               "updates_accepted": st["updates_accepted"], "client_rounds": st["client_rounds"],
               "rounds_aggregated": st["rounds_aggregated"], "returned_model": st["returned_model"],
               "deployable": st["deployable"], "outcomes": json.dumps(st["outcomes"])}
        for m in ("accuracy", "macro_f1", "attack_recall", "far", "errors"):
            row[m] = r["metrics"][m] if usable(r) else None
        rows.append(row)
    return pd.DataFrame(rows)


def leakage(runs: dict) -> pd.DataFrame:
    rows = []
    for protocol in PROTOCOLS:
        for s in sorted(s for (p, v, s) in runs if p == protocol and v == "proposed"):
            k = runs[(protocol, "proposed", s)]["leakage"]
            rows.append({"protocol": protocol, "seed": s, "records_used": k["rows_after_duplicate_policy"],
                         **{f"{a}_rows": k["split_sizes"][a] for a in ("train", "val", "test")},
                         "identical_vectors_train_test": k["raw_vector_overlap"]["train_test_rows"],
                         "identical_vectors_train_val": k["raw_vector_overlap"]["train_val_rows"],
                         "identical_vectors_val_test": k["raw_vector_overlap"]["val_test_rows"],
                         "identical_encoded_vectors_any_split": sum(k["encoded_overlap_final"].values()),
                         "test_flows_with_a_training_twin_except_duration": k["signature_overlap"]["train_test_rows"],
                         "test_groups": (k.get("group_overlap") or {}).get("test_groups"),
                         "test_groups_seen_in_training": (k.get("group_overlap") or {}).get("test_groups_seen_in_training")})
    return pd.DataFrame(rows)


def main(root: str = None) -> None:
    root = root or os.path.join(_ROOT, "results_r1")
    out = os.path.join(root, "tables")
    os.makedirs(out, exist_ok=True)
    runs = load(root)
    df = by_seed(runs)
    tables = {"metrics_by_seed": df, "metrics_summary": summary(df), "paired_comparisons": paired(root, runs),
              "fixed_far": _long(runs, "fixed_far", ["target_far"]), "per_class": _long(runs, "per_class", ["class"]),
              "inference_options": _long(runs, "inference_options", ["option"]),
              "security": security(runs), "leakage": leakage(runs)}
    cat = pd.DataFrame([{"protocol": p, "method": NAMES[v], "seed": s, **row} for (p, v, s), r in runs.items()
                        if VARIANTS[v][0] == "main" for row in (r.get("detection_by_category") or [])])
    if len(cat):
        g = cat.groupby(["protocol", "category", "method"], sort=False)[["n", "correct"]].sum().reset_index()
        g["correct_pct"] = 100 * g["correct"] / g["n"]
        tables["detection_by_category"] = g
    tables["selected_models"] = pd.DataFrame([
        {"protocol": p, "variant": v, "seed": s, "criterion": r["selection"].get("criterion"),
         "checkpoint_round": r["selection"].get("best_round"), "weights": r["selection"].get("weights"),
         "head_blend": r["selection"].get("head_blend"), "validation_f1": r["selection"].get("val_f1"),
         "memory_lambda": (r.get("local_memory") or {}).get("lam"), "memory_k": (r.get("local_memory") or {}).get("k")}
        for (p, v, s), r in runs.items() if r.get("selection") and "parameters" not in r["selection"]])
    tables["client_partitions"] = pd.DataFrame([
        {"protocol": p, "variant": v, "seed": s, "client": c["client"], "flows_with_synthetic": c["flows"],
         "normal": c["class_counts"][0], "attack": c["class_counts"][1]}
        for (p, v, s), r in runs.items() if v in ("proposed",) or VARIANTS[v][0] == "e2e" for c in r["clients"]])
    for v, name in (("proposed", "classifier_federated"), ("e2e_iid", "all_stages_federated")):
        hit = next((r for (p, w, s), r in runs.items() if w == v), None)
        if hit:
            tables[f"data_access_{name}"] = pd.DataFrame(hit["data_access"])
    for name, t in tables.items():
        t.to_csv(os.path.join(out, name + ".csv"), index=False)
        print(f"{name}.csv: {len(t)} rows")


if __name__ == "__main__":
    main()
