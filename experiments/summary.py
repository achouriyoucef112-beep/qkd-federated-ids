"""Collect the revision tables into results_r1/SUMMARY.md. Numbers only come from the CSV files.

Run from the project root, after experiments/tables.py:
    python -m experiments.summary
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

from experiments.study import VARIANTS
from experiments.tables import NAMES

PROTOCOLS = {
    "exact": "Protocol `exact`: one record per feature vector (duplicates removed before the split)",
    "strict": "Protocol `strict`: flows that differ only by their duration count once",
    "session": "Protocol `session`: strict, and no host pair on both sides (5 folds)",
    "host": "Protocol `host`: strict, and no test source host in training (5 folds)"}


def md(head: list, rows: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + [
        "| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def ms(r, m, scale=100.0, nd=2) -> str:
    if pd.isna(r[f"{m}_mean"]):
        return "n/a"
    std = r[f"{m}_std"]
    return f"{scale * r[f'{m}_mean']:.{nd}f}" + ("" if pd.isna(std) else f" ± {scale * std:.{nd}f}")


def pval(p) -> str:
    return "n/a" if pd.isna(p) else "< 0.001" if p < 0.001 else f"{p:.3f}"


def main(root: str = None) -> str:
    root = root or os.path.join(_ROOT, "results_r1")
    tab = os.path.join(root, "tables")

    def read(name):
        path = os.path.join(tab, name + ".csv")
        return pd.read_csv(path) if os.path.exists(path) and os.path.getsize(path) > 2 else None

    s, pairs = read("metrics_summary"), read("paired_comparisons")
    parts = ["# Results of the revision", "",
             "Values are percentages on the test split, mean ± standard deviation over the seeds (or folds). "
             "FAR = false alarms among normal flows; lower is better. MCC is raw.", "",
             "How to read the comparisons:", "",
             "- Differences are paired: same splits, and only the test flows that both methods were evaluated on. Intervals and p-values use the corrected resampled t test "
             "(Nadeau & Bengio, 2003), because the splits overlap; p-values are Holm-adjusted inside each table.",
             "- The second interval is a bootstrap over whole host pairs of one split, because flows of one session "
             "are not independent.",
             "- An interval that contains 0 means that no difference was detected. It does not show that two methods "
             "are equivalent.", ""]

    leak = read("leakage")
    if leak is not None:
        parts += ["## Duplicates and overlap between the splits", ""]
        g = leak.groupby("protocol", sort=False)
        parts += md(["Protocol", "Records", "Train", "Validation", "Test", "Identical vectors train-test",
                     "Identical after encoding (any pair of splits)", "Test flows with a training twin except duration",
                     "Test groups seen in training"],
                    [[p, f"{x.records_used.iloc[0]:,}", f"{x.train_rows.mean():,.0f}", f"{x.val_rows.mean():,.0f}",
                      f"{x.test_rows.mean():,.0f}", int(x.identical_vectors_train_test.max()),
                      int(x.identical_encoded_vectors_any_split.max()),
                      f"{x.test_flows_with_a_training_twin_except_duration.mean():,.0f}",
                      "not grouped" if x.test_groups.isna().all() else int(x.test_groups_seen_in_training.max())]
                     for p, x in g])
        audit = os.path.join(root, "main", "leakage_audit.json")
        if os.path.exists(audit):
            with open(audit, encoding="utf-8") as fh:
                a = json.load(fh)
            parts += [f"First version of the paper: {a['legacy_test_rows_seen_in_train']:,} of {a['legacy_test_rows']:,} "
                      f"test flows ({100 * a['legacy_test_seen_share']:.1f} %) had an identical vector in training.", ""]

    parts += ["## Main comparison", ""]
    show = [("Accuracy", "accuracy", 100, 2), ("Macro F1", "macro_f1", 100, 2), ("Attack precision", "attack_precision", 100, 2),
            ("Attack recall", "attack_recall", 100, 2), ("FAR", "far", 100, 2), ("MCC", "mcc", 1, 4), ("AUC", "auc", 100, 3),
            ("Errors", "errors", 1, 1)]
    for p, title in PROTOCOLS.items():
        g = s[s.protocol.eq(p) & (s.group.eq("main") | (s.variant.eq("e2e_iid") & s.protocol.ne("strict")))]
        if not len(g):
            continue
        parts += [f"### {title}", "", f"{int(g.seeds.max())} {'folds' if p in ('session', 'host') else 'seeds'}, about "
                  f"{g.mean_test_flows.mean():,.0f} test flows each.", ""]
        g = g.sort_values("macro_f1_mean", ascending=False)
        parts += md(["Method", *[t for t, *_ in show]],
                    [[("**" + r.method + "**") if r.variant == "proposed" else r.method,
                      *[ms(r, m, k, nd) for _, m, k, nd in show]] for _, r in g.iterrows()])
        if pairs is not None:
            parts += _pair_table(pairs[pairs.protocol.eq(p) & (pairs.group.eq("main") | (
                pairs.variant.eq("e2e_iid") & (p != "strict")))], "proposed minus other")

    sections = [("ablation", "## Ablation (strict protocol)", "Same architecture, seeds and training budget "
                 "(25 rounds of 2 local epochs). One element is changed at a time."),
                ("balancing", "## Balancing method with one fixed feature extractor (strict protocol)",
                 "The extractor is fitted once on the real training flows and is identical in the four rows."),
                ("federation", "## Effect of the federation and of the architecture (strict protocol)",
                 "`Centralised` pools the flows of the five clients; `each client alone` is the mean of five models "
                 "trained on one fifth of the flows. Same number of local epochs everywhere."),
                ("e2e", "## No pooling of raw flows, and label skew (strict protocol)",
                 "`All stages federated` fits the encoders, the CVAE, the CNN-AE and the PLE bins without pooling a flow "
                 "or a label. `tables/data_access_*.csv` lists who sees what and what each client sends."),
                ("aggregation", "## Aggregation rules (strict protocol, no attack)", "")]
    for group, title, note in sections:
        ref = "no_balancing" if group == "balancing" else "proposed"
        g = s[s.protocol.eq("strict") & (s.group.eq(group) | s.variant.eq(ref))]
        if len(g) < 2:
            continue
        g = g.sort_values("macro_f1_mean", ascending=False)
        parts += [title, "", note, ""] if note else [title, ""]
        parts += md(["Configuration", "Seeds", *[t for t, *_ in show]],
                    [[("**" + r.method + "** (reference)") if r.variant == ref else r.method, r.seeds,
                      *[ms(r, m, k, nd) for _, m, k, nd in show]] for _, r in g.iterrows()])
        parts += _pair_table(pairs[pairs.protocol.eq("strict") & pairs.group.eq(group)], "reference minus other")

    opt = read("inference_options")
    if opt is not None:
        g = opt[opt.variant.eq("proposed") & opt.protocol.isin(["exact", "strict"])]
        parts += ["## Head blend and local memory, on the same trained model", "",
                  "Nothing is retrained between two rows of one protocol.", ""]
        parts += md(["Protocol", "Inference", "Macro F1", "FAR", "Errors"],
                    [[r.protocol, r.option, ms(r, "macro_f1"), ms(r, "far"), ms(r, "errors", 1, 1)] for _, r in g.iterrows()])

    far = read("fixed_far")
    if far is not None:
        parts += ["## Detection at fixed low false alarm rates", "",
                  "`Test ROC`: threshold read on the test curve. `Validation threshold`: threshold fixed on the validation "
                  "flows, then applied to the test flows, with the false alarm rate that it really gives.", ""]
        for p in ("exact", "strict"):
            g = far[far.protocol.eq(p) & (far.variant.map(lambda v: VARIANTS[v][0]).eq("main") | far.variant.eq("e2e_iid"))]
            if not len(g):
                continue
            rows = []
            for m, x in g.groupby("method", sort=False):
                x = x.set_index("target_far")
                rows.append([m, *[ms(x.loc[f], "test_roc_detection") for f in (0.001, 0.005, 0.01)],
                             *[f"{100 * x.loc[f].validation_threshold_detection_mean:.2f} at {100 * x.loc[f].far_obtained_mean:.2f}"
                               for f in (0.001, 0.01)]])
            parts += [f"### {p}", ""] + md(["Method", "Test ROC, FAR 0.1 %", "FAR 0.5 %", "FAR 1 %",
                                            "Validation threshold 0.1 %: detection at obtained FAR", "1 %"], rows)
        parts += ["A detection rate of 0 at a low FAR means that some normal flow gets the highest score of the method "
                  "(single trees and naive Bayes give many tied scores).", ""]

    per = read("per_class")
    if per is not None:
        parts += ["## Normal and attack classes separately", ""]
        for p in ("exact", "strict"):
            g = per[per.protocol.eq(p) & (per.variant.map(lambda v: VARIANTS[v][0]).eq("main") | per.variant.eq("e2e_iid"))]
            if len(g):
                parts += [f"### {p}", ""] + md(
                    ["Method", "Class", "Precision", "Recall", "F1", "Flows"],
                    [[r.method, r["class"], ms(r, "precision"), ms(r, "recall"), ms(r, "f1"), f"{r.support_mean:,.0f}"]
                     for _, r in g.iterrows()])
        parts += ["The ten-category auxiliary head is a training signal. It is not evaluated as a multi-class detector.", ""]

    cat = read("detection_by_category")
    if cat is not None:
        g = cat[cat.protocol.eq("exact")]
        cols = [NAMES[v] for v in ("proposed", "random_forest_tuned", "hist_gb_tuned", "mlp")]
        if len(g):
            w, n = g.pivot(index="category", columns="method", values="correct_pct"), g.groupby("category").n.first()
            cols = [c for c in cols if c in w]
            parts += ["## Correctly classified flows per category (protocol `exact`, all seeds pooled, %)", ""]
            parts += md(["Category", "Flows", *cols], [[c, f"{n[c]:,}", *[f"{w.loc[c, m]:.2f}" for m in cols]] for c in w.index])

    sec = read("security")
    if sec is not None and sec.variant.nunique() > 1:
        parts += ["## Key agreement, attacks and availability (strict protocol)", "",
                  "When every update is rejected, no model is trained: detection metrics do not apply.", ""]
        rows = []
        seeds = set(sec[sec.variant.ne("proposed")].seed)
        for v, g in sec[sec.protocol.eq("strict") & sec.seed.isin(seeds)].groupby("variant", sort=False):
            f1 = "n/a" if g.macro_f1.isna().all() else (f"{100 * g.macro_f1.mean():.2f}" + (
                f" ± {100 * g.macro_f1.std():.2f}" if len(g) > 1 else ""))
            rows.append([g.scenario.iloc[0], len(g), "n/a" if g.mean_qber.isna().all() else f"{100 * g.mean_qber.mean():.2f}",
                         f"{g.updates_accepted.sum()} / {g.client_rounds.sum()}", f"{g.rounds_aggregated.mean():.1f} / 25",
                         f1, g.returned_model.iloc[0]])
        rows.sort(key=lambda r: list(NAMES.values()).index(r[0]) if r[0] in NAMES.values() else -1)
        parts += md(["Scenario", "Seeds", "Mean QBER (%)", "Updates accepted", "Rounds aggregated", "Macro F1", "Returned model"], rows)

    ses, det, blk = read("qkd_sessions"), read("qkd_detection"), read("qkd_minimum_block")
    if ses is not None:
        parts += ["## Finite-key analysis of the BB84 simulation", "",
                  "Bound of Tomamichel et al. (Nature Communications 3, 634, 2012), eps_sec = 1e-10, eps_cor = 1e-15, ideal "
                  "single-photon source. A session must yield 512 bits: 256 for the session key and 256 for authentication.", "",
                  "First version (1,280 pulses, 320 key bits, 320 check bits): **0 provably secret bits**, even without errors.", ""]
        parts += md(["Distance (km)", "QBER (%)", "Key / check bits", "Leaked by reconciliation", "Secret bits per session",
                     "Keys agreed (50 sessions)", "Public traffic (kB)"],
                    [[int(r.distance_km), "n/a" if pd.isna(r.measured_qber) else f"{100 * r.measured_qber:.2f}",
                      f"{int(r.key_basis_bits):,} / {int(r.check_bits):,}", f"{r.mean_leaked_bits:,.0f}",
                      f"{int(r.secret_bits_per_session):,}", int(r.keys_agreed_of_50), f"{r.public_bytes_per_session / 1e3:,.0f}"]
                     for _, r in ses.iterrows()])
        b = blk[blk.qber_tolerance.eq(0.03)]
        parts += ["Pulses needed for 512 secret bits with a 3 % tolerance: " + "; ".join(
            f"{int(r.distance_km)} km: {int(r.pulses_for_512_bits):,}" for _, r in b.iterrows()) + ".", "",
            "Sessions accepted when Eve intercepts a fraction of the pulses:", ""]
        parts += md(["Intercepted (%)", "First version, 11 % rule: accepted (%)", "... of which the two keys differ (% of sessions)",
                     "Finite-key session, 3 % tolerance: accepted (%)"],
                    [[f"{100 * r.intercepted_fraction:g}", f"{r.demo_sessions_accepted_pct:.1f}",
                      f"{r.demo_accepted_with_unequal_keys_pct:.1f}", f"{r.finite_key_sessions_accepted_pct:.1f}"] for _, r in det.iterrows()])

    om, ok, orr, oi = (read("overhead_" + n) for n in ("message", "key", "round", "inference"))
    if om is not None:
        parts += ["## Measured overhead", "", f"Machine: {om.machine.iloc[0]}. Medians.", ""]
        parts += md(["Protection of one model message", "Size (MB)", "Encrypt + tag (ms)", "Verify + decrypt (ms)"],
                    [[r.protection, f"{r.message_bytes / 1e6:.2f}", f"{r.seal_ms:.1f}", f"{r.open_ms:.1f}"] for _, r in om.iterrows()])
        parts += md(["Agreement of one 256-bit key", "Computation (ms)", "Quantum transmission (ms, assumed rate)",
                     "Public traffic (bytes)", "Secrecy of the key rests on"],
                    [[r.key_agreement, f"{r.computation_ms:.2f}", f"{r.quantum_transmission_ms_assumed:.1f}",
                      f"{r.public_bytes:,.0f}", r.key_secrecy_rests_on] for _, r in ok.iterrows()])
        parts += md(["One round, 5 clients", "Broadcast + upload (MB)", "Local training (s)", "Encryption and authentication (s)",
                     "Key agreement, computation (s)", "Protection / training (%)"],
                    [[f"{r.key_agreement} + {r.protection}", f"{(r.downlink_bytes + r.uplink_bytes) / 1e6:.1f}",
                      f"{r.local_training_ms_all_clients / 1e3:.1f}", f"{r.encryption_and_authentication_ms / 1e3:.2f}",
                      f"{r.key_agreement_computation_ms / 1e3:.3f}", f"{r.protection_vs_training_pct:.2f}"] for _, r in orr.iterrows()])
        parts += md(["Detector", "Parameters", "Stored (MB)", "One flow (ms)", "Per flow, batch of 1,024 (ms)"],
                    [[r.detector, f"{int(r.parameters):,}", f"{r.stored_bytes / 1e6:.1f}", f"{r.latency_one_flow_ms:.2f}",
                      f"{r.per_flow_in_batch_of_1024_ms:.4f}"] for _, r in oi.iterrows()])

    text = "\n".join(parts)
    with open(os.path.join(root, "SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"{os.path.join(root, 'SUMMARY.md')}: {len(text.splitlines())} lines")
    return text


def _pair_table(g: pd.DataFrame, direction: str) -> list:
    if g is None or not len(g):
        return []
    rows = [[r.other, f"{100 * r.macro_f1_diff:+.2f}",
             "n/a" if pd.isna(r.macro_f1_ci_low) else f"{100 * r.macro_f1_ci_low:+.2f} to {100 * r.macro_f1_ci_high:+.2f}",
             pval(r.get("macro_f1_p_holm", np.nan)),
             f"{100 * r.macro_f1_cluster_ci_low:+.2f} to {100 * r.macro_f1_cluster_ci_high:+.2f}",
             f"{int(r.seeds_with_cluster_ci_excluding_0)} / {int(r.seeds)}",
             f"{100 * r.far_diff:+.2f}", pval(r.mcnemar_p_median)] for _, r in g.iterrows()]
    return [f"Paired differences in macro F1, {direction} (percentage points):", ""] + md(
        ["Other", "Difference", "95 % interval over seeds", "p (Holm)", "95 % interval over host pairs (first seed)",
         "Seeds whose host-pair interval excludes 0", "FAR difference", "McNemar p (median)"], rows)


if __name__ == "__main__":
    main()
