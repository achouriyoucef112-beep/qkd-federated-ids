"""Reproduce every result of the revision. Finished runs are kept: the same command resumes.

    1. leakage   duplicate audit and sensitivity of simple models to the split protocol
    2. qkd       finite-key tables, partial interception, key rates (no training)
    3. study     every training run, over protocols, variants and seeds (the long part)
    4. main      one full run of the proposed pipeline with its figures and checkpoint
    5. evaluate  the checkpoint of step 4, reloaded from disk
    6. overhead  computation and communication costs (leave the machine idle)
    7. tables, figures, SUMMARY.md

Usage:
    python run_all.py --workers 2
    python run_all.py --only qkd tables
    python run_all.py --quick            # one seed, strict protocol only
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

STEPS = ["leakage", "qkd", "study", "main", "evaluate", "overhead", "tables"]
SECONDARY = ["proposed", "e2e_iid", "logistic_regression", "decision_tree", "random_forest", "hist_gb",
             "gaussian_nb", "mlp", "random_forest_tuned", "hist_gb_tuned"]


def run(*args: str) -> None:
    print("\n>>> python " + " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=STEPS, default=STEPS)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 4))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds5, seeds3 = ("42 7 123 2024 31337".split(), "42 7 123".split()) if not args.quick else (["42"], ["42"])
    workers = ["--workers", str(args.workers)]
    if "leakage" in args.only:
        run("-m", "experiments.leakage_audit")
        run("-m", "experiments.sensitivity")
    if "qkd" in args.only:
        run("-m", "experiments.qkd_analysis")
    if "study" in args.only:
        study = ["-m", "experiments.study", *workers]
        run(*study, "--protocols", "strict", "--groups", "main", "federation", "e2e", "ablation", "balancing",
            "--seeds", *seeds5)
        run(*study, "--protocols", "strict", "--groups", "aggregation", "security", "--seeds", *seeds3)
        if not args.quick:
            run(*study, "--protocols", "exact", "--variants", *SECONDARY, "--seeds", *seeds3)
            run(*study, "--protocols", "session", "host", "--variants", *SECONDARY, "--seeds", *seeds5)
    if "main" in args.only:
        run("main.py", "--config", "config.yaml")
    if "evaluate" in args.only:
        run("evaluate.py", "--checkpoint", "results_r1/main/model_binary.pt")
    if "overhead" in args.only:
        run("-m", "experiments.overhead")
    if "tables" in args.only:
        for module in ("tables", "make_figures", "summary"):
            run("-m", f"experiments.{module}")


if __name__ == "__main__":
    main()
