"""Every training run of the revision, as a resumable queue.

A job is (protocol, variant, seed). It writes
    <root>/<protocol>/<variant>/seed_<seed>.json    metrics, selection, history, traffic ...
    <root>/<protocol>/<variant>/seed_<seed>.npz     test probabilities, CSV row numbers, clusters
and is skipped when the JSON file exists, so an interrupted study resumes with the same command.
All tables and figures are computed from these files (experiments/tables.py, make_figures.py).

Protocols (how the same CSV is split):
    exact     one record per feature vector, stratified record split
    strict    one record per signature: flows that differ only by their duration count once
    session   strict + no (unordered) host pair on both sides; seed i uses fold i of 5
    host      strict + no source host of the test set in training; seed i uses fold i of 5
ToN-IoT's processed CSV has no timestamp, so a split by capture period cannot be built from it.

The QKD channel is off except in the security variants: it hands over the exact bytes
(tests/test_security.py), so it cannot change a detection metric when every key is agreed.

Run from the project root:
    python -m experiments.study --workers 2                        # the whole study
    python -m experiments.study --protocols strict --groups ablation
    python -m experiments.study --list
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import re
import subprocess
import sys
import time
import traceback

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np

from src.baselines.models import FederatedForest, MLPBaseline, federated_mlp_fn, get_classical_models, tuning_grid
from src.config import load_config
from src.data.prepare import client_partition, prepare_data
from src.evaluation import evaluate_probabilities
from src.federated.partition import make_partition
from src.pipeline import _json_safe, train_and_evaluate
from src.utils.logger import get_logger
from src.utils.metrics import evaluate_from_predictions, validation_score
from src.utils.seed import set_seed

ROOT = os.path.join(_ROOT, "results_r1")
SEEDS = [42, 7, 123, 2024, 31337, 1, 2, 3, 4, 5]

PROTOCOLS = {
    "exact": {},
    "strict": {"data.strict_duplicates": True},
    "session": {"data.strict_duplicates": True, "data.split_by": "session"},
    "host": {"data.strict_duplicates": True, "data.split_by": "host"},
}

E2E = {"federated.stages": "federated"}
QKD = {"qkd.enabled": True}
EVE = {**QKD, "qkd.eavesdropper": True}

# name -> (group, kind, config changes, extra arguments)
VARIANTS = {
    # --- main comparison ---------------------------------------------------------------------
    "proposed": ("main", "fl", {}, {}),
    "logistic_regression": ("main", "classical", {}, {"model": "Logistic Regression"}),
    "decision_tree": ("main", "classical", {}, {"model": "Decision Tree"}),
    "random_forest": ("main", "classical", {}, {"model": "Random Forest"}),
    "hist_gb": ("main", "classical", {}, {"model": "HistGB"}),
    "gaussian_nb": ("main", "classical", {}, {"model": "Gaussian NB"}),
    "mlp": ("main", "classical", {}, {"model": "MLP"}),
    "random_forest_tuned": ("main", "tuned", {}, {"model": "Random Forest"}),
    "hist_gb_tuned": ("main", "tuned", {}, {"model": "HistGB"}),
    # --- same classifier, same features, same number of local epochs; only the federation changes --
    "centralised": ("federation", "fl", {"federated.num_clients": 1}, {}),
    "local_only": ("federation", "local", {}, {}),
    "federated_mlp": ("federation", "fl", {"federated.local_memory": False, "diffusion.aux_weight": 0.0},
                      {"network": "mlp"}),
    "federated_forest": ("federation", "forest", {}, {}),
    # --- every stage federated, IID then label skew ------------------------------------------------
    "e2e_iid": ("e2e", "fl", E2E, {}),
    "e2e_dirichlet_0.5": ("e2e", "fl", {**E2E, "federated.partition": "dirichlet",
                                        "federated.dirichlet_alpha": 0.5}, {}),
    "e2e_dirichlet_0.1": ("e2e", "fl", {**E2E, "federated.partition": "dirichlet",
                                        "federated.dirichlet_alpha": 0.1}, {}),
    "e2e_host": ("e2e", "fl", {**E2E, "federated.partition": "host"}, {}),
    "classifier_dirichlet_0.1": ("e2e", "fl", {"federated.partition": "dirichlet",
                                               "federated.dirichlet_alpha": 0.1}, {}),
    "classifier_host": ("e2e", "fl", {"federated.partition": "host"}, {}),
    # --- ablation: training noise, auxiliary head, stages --------------------------------------------
    "no_noise": ("ablation", "fl", {"diffusion.noise": "none"}, {}),
    "gaussian_noise": ("ablation", "fl", {"diffusion.noise": "gaussian"}, {}),
    "no_auxiliary_head": ("ablation", "fl", {"diffusion.aux_weight": 0.0}, {}),
    "no_balancing": ("ablation", "fl", {"use_balancing": False}, {}),
    "no_feature_extraction": ("ablation", "fl", {"use_feature_extraction": False}, {}),
    "no_balancing_no_features": ("ablation", "fl", {"use_balancing": False, "use_feature_extraction": False}, {}),
    # --- balancing methods with ONE extractor, fitted on the real training flows (= no_balancing's) ---
    "balance_cvae": ("balancing", "fl", {"cnn.fit_on": "real"}, {}),
    "balance_oversample": ("balancing", "fl", {"cnn.fit_on": "real", "vae.method": "oversample"}, {}),
    "balance_class_weight": ("balancing", "fl", {"cnn.fit_on": "real", "vae.method": "class_weight"}, {}),
    # --- aggregation rules --------------------------------------------------------------------------------
    "fedprox": ("aggregation", "fl", {}, {"aggregation": "fedprox", "prox_mu": 0.01}),
    "fedmedian": ("aggregation", "fl", {}, {"aggregation": "median"}),
    "trimmed_mean": ("aggregation", "fl", {}, {"aggregation": "trimmed_mean", "agg_kwargs": {"trim_ratio": 0.2}}),
    "krum": ("aggregation", "fl", {}, {"aggregation": "krum", "agg_kwargs": {"f": 1}}),
    # --- channel, availability, and what the channel does not protect against -----------------------------
    "qkd": ("security", "fl", QKD, {}),
    "qkd_eve_all_links": ("security", "fl", EVE, {}),
    "qkd_eve_20pct_pulses": ("security", "fl", {**EVE, "qkd.eve_fraction": 0.2}, {}),
    "qkd_eve_5pct_pulses": ("security", "fl", {**EVE, "qkd.eve_fraction": 0.05}, {}),
    "qkd_eve_one_link": ("security", "fl", {**EVE, "qkd.eve_links": 1}, {}),
    "qkd_key_outage_50": ("security", "fl", {**QKD, "qkd.key_outage": 0.5}, {}),
    "qkd_lost_rounds_30": ("security", "fl", {**QKD, "federated.round_dropout": 0.3}, {}),
    "qkd_degraded_noniid": ("security", "fl", {
        **QKD, **E2E, "federated.partition": "dirichlet", "federated.dirichlet_alpha": 0.1,
        "qkd.key_outage": 0.3, "federated.client_dropout": 0.2, "federated.round_dropout": 0.1}, {}),
    "poisoned_client_fedavg": ("security", "fl", {**QKD, "federated.poisoned_clients": 1}, {}),
    "poisoned_client_trimmed": ("security", "fl", {**QKD, "federated.poisoned_clients": 1},
                                {"aggregation": "trimmed_mean", "agg_kwargs": {"trim_ratio": 0.2}}),
}


def configure(base, protocol: str, variant: str, seed: int):
    cfg = copy.deepcopy(base)
    cfg.seed = seed
    cfg.qkd.enabled = False
    cfg.cache_dir = os.path.join(ROOT, ".cache")
    for path, value in {**PROTOCOLS[protocol], **VARIANTS[variant][2]}.items():
        target, *parents = cfg, *path.split(".")
        for name in parents[:-1]:
            target = getattr(target, name)
        if not hasattr(target, parents[-1]):
            raise AttributeError(path)
        setattr(target, parents[-1], value)
    if cfg.data.split_by != "record":
        cfg.data.split_fold = SEEDS.index(seed) % 5
    return cfg


# ---- the kinds of jobs ---------------------------------------------------------------------------
def _fl(cfg, extra, logger):
    d = prepare_data(cfg, logger)
    fn = federated_mlp_fn(d.X_tr.shape[1], d.num_classes) if extra.get("network") == "mlp" else None
    _, _, report, p, options = train_and_evaluate(
        cfg, d, logger, extra.get("aggregation"), extra.get("prox_mu", 0.0), extra.get("agg_kwargs"), fn)
    return d, report, p, options


def _local(cfg, extra, logger):
    """Every client trains alone, on its own flows, with its own validation share."""
    d = prepare_data(cfg, logger)
    parts = client_partition(cfg, d)
    val = make_partition("iid", cfg.federated.num_clients, d.y_val, cfg.seed)
    alone = copy.deepcopy(cfg)
    alone.federated.num_clients = 1
    reports, probs = [], []
    for k, rows in enumerate(parts):
        mine = dataclasses.replace(d, parts=[rows], X_val=d.X_val[val[k]], y_val=d.y_val[val[k]])
        _, _, rep, p, _ = train_and_evaluate(alone, mine, logger)
        reports.append({"client": k, "metrics": rep["metrics"], "train_time_s": rep["train_time_s"]})
        probs.append(p)
    mean = {k: float(np.mean([r["metrics"][k] for r in reports])) for k in reports[0]["metrics"]}
    return d, {"metrics": mean, "per_client": reports, "leakage": d.leakage,
               "train_time_s": sum(r["train_time_s"] for r in reports),
               "note": "mean over the clients, each evaluated on the whole test split"}, np.stack(probs), {}


def _classical(cfg, extra, logger):
    d = prepare_data(cfg, logger)
    t0 = time.time()
    if extra["model"] == "MLP":
        model = MLPBaseline(d.num_classes, device=cfg.device, seed=cfg.seed).fit(d.X_tr, d.y_tr, d.X_val, d.y_val)
    else:
        model = get_classical_models(seed=cfg.seed)[extra["model"]].fit(d.X_tr, d.y_tr)
    seconds = time.time() - t0
    p = model.predict_proba(d.X_te)
    return d, {**evaluate_probabilities(d, model.predict_proba(d.X_val), p), "leakage": d.leakage,
               "train_time_s": seconds}, p, {}


def _tuned(cfg, extra, logger):
    """Small grid on the plain preprocessed features, with the criterion of the proposed model.

    Trees gain nothing from the PLE columns (thresholds of columns they already split) and the
    earlier runs found them at their best without synthetic flows, so this is their strongest setting.
    """
    d = prepare_data(cfg, logger, use_balancing=False, use_feature_extraction=False)
    t0, best, rows = time.time(), None, []
    for label, model in tuning_grid(extra["model"], cfg.seed):
        model.fit(d.X_tr, d.y_tr)
        p_val = model.predict_proba(d.X_val)
        score = validation_score(d.y_val, p_val, cfg.federated.select_metric)
        rows.append({"parameters": label, "val_f1": score[0], "val_cross_entropy": -score[1]})
        if best is None or score > best[0]:
            best = (score, p_val, model.predict_proba(d.X_te), rows[-1])
    _, p_val, p, chosen = best
    return d, {**evaluate_probabilities(d, p_val, p), "leakage": d.leakage, "train_time_s": time.time() - t0,
               "features": "plain preprocessed, no synthetic flows",
               "selection": {"criterion": "validation f1, then validation cross-entropy", **chosen},
               "selection_candidates": rows}, p, {}


def _forest(cfg, extra, logger):
    d = prepare_data(cfg, logger, use_balancing=False, use_feature_extraction=False)
    t0 = time.time()
    model = FederatedForest(d.num_classes, seed=cfg.seed).fit_clients(
        [(d.X_tr[p], d.y_tr[p]) for p in client_partition(cfg, d)])
    seconds = time.time() - t0
    p = model.predict_proba(d.X_te)
    return d, {**evaluate_probabilities(d, model.predict_proba(d.X_val), p), "leakage": d.leakage,
               "train_time_s": seconds}, p, {}


KINDS = {"fl": _fl, "local": _local, "classical": _classical, "tuned": _tuned, "forest": _forest}


def paths(protocol: str, variant: str, seed: int):
    folder = os.path.join(ROOT, protocol, variant)
    return os.path.join(folder, f"seed_{seed}.json"), os.path.join(folder, f"seed_{seed}.npz")


def code_version() -> str:
    """Hash of the code that determines a result, stored with every result."""
    import glob
    import hashlib

    h = hashlib.sha1()
    for f in sorted(glob.glob(os.path.join(_ROOT, "src", "**", "*.py"), recursive=True)):
        if not f.endswith(("plots.py", "stats.py")):      # used after the runs
            with open(f, "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()[:12]


def run_job(base, protocol: str, variant: str, seed: int, logger) -> None:
    group, kind, _, extra = VARIANTS[variant]
    cfg = configure(base, protocol, variant, seed)
    set_seed(seed)
    d, report, p, options = KINDS[kind](cfg, extra, logger)
    js, npz = paths(protocol, variant, seed)
    attack = p[..., 1].astype(np.float32)
    np.savez_compressed(npz, y_true=d.y_te.astype(np.int8), p_attack=attack, row_id=d.row_id["test"],
                        signature=d.signature_te, session=d.session_te,
                        **{f"option_{i}": v[:, 1].astype(np.float32) for i, v in enumerate(options.values())})
    report = {"protocol": protocol, "variant": variant, "group": group, "seed": seed, "extra": extra,
              "code_version": code_version(), "option_names": list(options),
              "config": {**dataclasses.asdict(cfg), "cache_dir": ".cache"}, **report}
    tmp = js + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(_json_safe(report), fh, indent=1, default=str)
    os.replace(tmp, js)


def job_list(args) -> list:
    names = [v for v in VARIANTS if (not args.variants or v in args.variants)
             and (not args.groups or VARIANTS[v][0] in args.groups)]
    return [(p, v, s) for s in args.seeds for p in args.protocols for v in names]


def worker(args) -> None:
    logger = get_logger()
    base = load_config(args.config)
    for protocol, variant, seed in job_list(args):
        js, _ = paths(protocol, variant, seed)
        lock = re.sub(r"\.json$", ".lock", js)
        if os.path.exists(js):
            continue
        os.makedirs(os.path.dirname(js), exist_ok=True)
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))     # taken by another worker
        except FileExistsError:
            continue
        t0 = time.time()
        try:
            run_job(base, protocol, variant, seed, logger)
            print(f"DONE {protocol}/{variant}/{seed} in {time.time() - t0:.0f} s", flush=True)
        except Exception:
            print(f"FAILED {protocol}/{variant}/{seed}\n{traceback.format_exc()}", flush=True)
        finally:
            os.remove(lock)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(_ROOT, "config.yaml"))
    ap.add_argument("--protocols", nargs="*", default=["exact", "strict"], choices=list(PROTOCOLS))
    ap.add_argument("--groups", nargs="*", default=None)
    ap.add_argument("--variants", nargs="*", default=None, choices=list(VARIANTS))
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS[:5])
    ap.add_argument("--workers", type=int, default=1, help="processes; each one gets cpu_count / workers threads")
    ap.add_argument("--root", default=ROOT, help="output folder")
    ap.add_argument("--list", action="store_true", help="show the jobs and whether they are finished")
    args = ap.parse_args(argv)
    globals()["ROOT"] = os.path.abspath(args.root)
    if args.list:
        for job in job_list(args):
            print("done   " if os.path.exists(paths(*job)[0]) else "missing", "/".join(map(str, job)))
        return
    if args.workers <= 1:
        return worker(args)
    forwarded = list(sys.argv[1:] if argv is None else argv)
    if "--workers" in forwarded:
        i = forwarded.index("--workers")
        del forwarded[i: i + 2]
    env = {**os.environ, "OMP_NUM_THREADS": str(max(1, (os.cpu_count() or 1) // args.workers))}
    procs = [subprocess.Popen([sys.executable, "-m", "experiments.study", *forwarded], cwd=_ROOT, env=env)
             for _ in range(args.workers)]
    for p in procs:
        p.wait()


if __name__ == "__main__":
    main()
