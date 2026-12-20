"""Redraw every figure of the revision from the saved tables and runs (no training).

Run from the project root, after experiments/tables.py:
    python -m experiments.make_figures
"""
from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import pandas as pd

from experiments.study import VARIANTS
from experiments.tables import NAMES, load, predictions
from src.config import load_config
from src.security.finite_key import expected_session
from src.utils import plots as P

TITLES = {"exact": "Exact duplicates\nremoved", "strict": "Near-duplicates\nremoved",
          "session": "Unseen\nhost pairs", "host": "Unseen\nsource hosts"}


XLABEL = ("Change in macro F1 (percentage points), mean and 95 % interval over the seeds\n"
          "Filled: p < 0.05 after Holm adjustment")


def main(root: str = None) -> None:
    root = root or os.path.join(_ROOT, "results_r1")
    fig, tab = os.path.join(root, "figures"), os.path.join(root, "tables")
    cfg = load_config(os.path.join(_ROOT, "config.yaml"))
    df = pd.read_csv(os.path.join(tab, "metrics_by_seed.csv"))
    pairs = pd.read_csv(os.path.join(tab, "paired_comparisons.csv"))
    proposed = NAMES["proposed"]

    # ---- main comparison, one panel per protocol
    main_rows = df[df["group"].eq("main") | df["variant"].eq("e2e_iid")]
    order = (df[df.protocol.eq("strict") & df.variant.isin(main_rows.variant.unique())]
             .groupby("method")["macro_f1"].mean().sort_values(ascending=False).index.tolist())
    panels = []
    for p, title in TITLES.items():
        g = main_rows[main_rows.protocol.eq(p)]
        if len(g):
            values = {m: v["macro_f1"].to_numpy() for m, v in g.groupby("method") if m in order}
            off_scale = [NAMES["gaussian_nb"]] if p in ("exact", "strict") else []     # drawn as an arrow
            rest = np.concatenate([v for m, v in values.items() if m not in off_scale]) * 100
            panels.append({"title": title, "values": values, "xmin": rest.min() - 0.08 * (rest.max() - rest.min())})
    P.plot_seed_dots(panels, order, os.path.join(fig, "main_comparison.png"), proposed, "Macro F1 (%)")

    # ---- ablation: paired differences (variant - reference)
    s = pairs[pairs.protocol.eq("strict")].set_index("variant")

    def rows(names):
        return [{"label": NAMES[v], "mean": -s.loc[v, "macro_f1_diff"], "low": -s.loc[v, "macro_f1_ci_high"],
                 "high": -s.loc[v, "macro_f1_ci_low"], "clear": bool(s.loc[v, "macro_f1_p_holm"] < 0.05)} for v in names if v in s.index]
    by_group = {g: [v for v in VARIANTS if VARIANTS[v][0] == g and v != "proposed"] for g in
                ("ablation", "balancing", "federation", "e2e", "aggregation")}
    P.plot_differences([
        {"title": "One component removed or replaced, against the complete model", "rows": rows(by_group["ablation"])},
        {"title": "Balancing method, against no balancing (same feature extractor)", "rows": rows(by_group["balancing"])}],
        os.path.join(fig, "ablation.png"), XLABEL)
    P.plot_differences([
        {"title": "How the classifier is trained, against the proposed model", "rows": rows(by_group["federation"])},
        {"title": "Every stage federated, or label skew, against the proposed model", "rows": rows(by_group["e2e"])},
        {"title": "Aggregation rule, against FedAvg", "rows": rows(by_group["aggregation"])}],
        os.path.join(fig, "federation.png"), XLABEL)

    # ---- detection at fixed low false alarm rates
    far = pd.read_csv(os.path.join(tab, "fixed_far.csv"))
    shown = ["proposed", "e2e_iid", "random_forest_tuned", "hist_gb_tuned", "mlp", "logistic_regression"]
    for p in ("exact", "strict"):
        g = far[far.protocol.eq(p)]
        data = {NAMES[v]: [(r.target_far, r.test_roc_detection_mean, r.test_roc_detection_std)
                           for r in g[g.variant.eq(v)].itertuples()] for v in shown if g.variant.eq(v).any()}
        if data:
            P.plot_fixed_far(data, os.path.join(fig, f"low_false_alarm_{p}.png"), proposed,
                             f"Detection at fixed false alarm rates ({TITLES[p].lower()})".replace("\n", " "))

    # ---- finite-key analysis
    q = cfg.qkd
    x = np.unique(np.geomspace(1000, 1e7, 160).astype(int))
    ideal = dict(distance_km=0.0, attenuation_db_km=0.0, detector_efficiency=1.0, dark_count=0.0, misalignment=0.0)
    curves = {t: (x, np.array([expected_session(int(n), q.key_basis_prob, t, q.ec_efficiency, q.eps_sec, q.eps_cor,
                                                **ideal)["secret_bits"] for n in x])) for t in (0.01, 0.03, 0.05)}
    d = pd.read_csv(os.path.join(tab, "qkd_detection.csv"))
    P.plot_finite_key(curves, {"fraction": d["intercepted_fraction"], "old": d["demo_sessions_accepted_pct"],
                               "new": d["finite_key_sessions_accepted_pct"]}, os.path.join(fig, "qkd_finite_key.png"))

    # ---- channel and availability scenarios
    sec = pd.read_csv(os.path.join(tab, "security.csv"))
    sec = sec[sec.protocol.eq("strict")]
    seeds = set(sec[sec.variant.ne("proposed")].seed)
    out = []
    for v in ["proposed"] + [v for v in VARIANTS if VARIANTS[v][0] == "security"]:
        g = sec[sec.variant.eq(v) & sec.seed.isin(seeds)]
        if len(g):
            out.append({"label": "No QKD" if v == "proposed" else NAMES[v],
                        "mean_qber": None if g.mean_qber.isna().all() else float(g.mean_qber.mean()),
                        "accepted_share": float(g.updates_accepted.sum() / g.client_rounds.sum()),
                        "deployable": bool(g.deployable.all()), "macro_f1": g.macro_f1.to_numpy()})
    if len(out) > 1:
        P.plot_security(out, os.path.join(fig, "security_analysis.png"), q.qber_tolerance)

    # ---- ROC curves and confusion matrices of one split (seed 42, exact duplicates removed)
    runs = load(root)
    store = {}
    for v in ["proposed", *[v for v in VARIANTS if VARIANTS[v][0] == "main" and v != "proposed"]]:
        if ("exact", v, 42) in runs:
            z = predictions(root, "exact", v, 42)
            store["Proposed" if v == "proposed" else NAMES[v]] = (
                z["y_true"].astype(int), np.c_[1 - z["p_attack"], z["p_attack"]])
    if len(store) > 1:
        # single trees and naive Bayes give a handful of thresholds, not a curve
        curves = {k: x for k, x in store.items() if k not in (NAMES["decision_tree"], NAMES["gaussian_nb"])}
        P.plot_roc_curves(curves, os.path.join(fig, "roc_exact_seed42.png"), highlight="Proposed",
                          title="ROC curves, test split, seed 42")
        P.plot_confusion_grid({k: (y, (p[:, 1] > 0.5).astype(int)) for k, (y, p) in store.items()},
                              os.path.join(fig, "confusion_exact_seed42.png"), class_names=["normal", "attack"],
                              title="Confusion matrices, test split, seed 42")

    # ---- convergence of the aggregation rules
    hist = {("FedAvg" if v == "proposed" else NAMES[v]): runs[("strict", v, 42)]["history"]
            for v in ["proposed", *by_group["aggregation"]] if ("strict", v, 42) in runs}
    if len(hist) > 1:
        P.plot_fl_curves(hist, os.path.join(fig, "aggregation_convergence.png"), highlight="FedAvg",
                         metrics=("accuracy", "macro_f1", "far"), title="Aggregation rules: test metrics per round (seed 42)")
    print("Figures written to", fig)


if __name__ == "__main__":
    main()
