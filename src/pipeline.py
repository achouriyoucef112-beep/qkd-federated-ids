"""End-to-end pipeline.

Wires together every stage of the framework:

    preprocess -> balancing -> CNN-AE feature fusion
               -> federated diffusion-trained classifier over a QKD-keyed channel -> evaluation

Stages can be toggled via ``cfg.use_balancing`` / ``cfg.use_feature_extraction``
to support the ablation study. Data preparation and training are shared with every
experiment (``prepare_data``, ``train_and_evaluate``): same splits, same protocol.
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.data.prepare import PreparedData, client_partition, prepare_data
from src.evaluation import evaluate_model, inference_components
from src.federated.partition import describe_partition
from src.federated.trainer import FederatedTrainer
from src.models.diffusion_classifier import DiffusionClassifier
from src.utils.metrics import evaluate_from_predictions
from src.utils.plots import (
    plot_balancing,
    plot_confusion,
    plot_fl_performance,
    plot_roc_curves,
    plot_training_loss,
)
from src.utils.seed import set_seed


def _json_safe(obj):
    """Recursively replace non-finite floats (NaN/inf) with None."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        obj = float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def build_model_fn(cfg, input_dim: int, num_classes: int, num_aux: int = 0):
    def model_fn():
        return DiffusionClassifier(
            input_dim=input_dim,
            num_classes=num_classes,
            timesteps=cfg.diffusion.timesteps,
            hidden=cfg.diffusion.hidden,
            time_emb_dim=cfg.diffusion.time_emb_dim,
            eval_timestep=cfg.diffusion.eval_timestep,
            beta_end=cfg.diffusion.beta_end,
            depth=cfg.diffusion.depth,
            dropout=cfg.diffusion.dropout,
            clean_prob=cfg.diffusion.clean_prob,
            num_aux_classes=num_aux if cfg.diffusion.aux_weight > 0 else 0,
            noise=cfg.diffusion.noise,
        )
    return model_fn


def build_trainer(cfg, model_fn, logger=None, aggregation: Optional[str] = None,
                  prox_mu: float = 0.0, agg_kwargs: Optional[Dict] = None, aux_names=None) -> FederatedTrainer:
    names = [str(a).lower() for a in (aux_names or [])]
    normal = str(cfg.data.normal_value).lower()
    aux_normal_index = names.index("normal") if "normal" in names else (
        names.index(normal) if normal in names else -1)
    fl = cfg.federated
    return FederatedTrainer(
        model_fn=model_fn, num_clients=fl.num_clients, rounds=fl.rounds, local_epochs=fl.local_epochs,
        lr=fl.lr, batch_size=fl.batch_size, device=cfg.device, qkd_cfg=cfg.qkd if cfg.qkd.enabled else None,
        aggregation=aggregation or fl.aggregation, prox_mu=prox_mu, lr_schedule=fl.lr_schedule,
        weight_decay=fl.weight_decay, label_smoothing=fl.label_smoothing, select_metric=fl.select_metric,
        aux_weight=cfg.diffusion.aux_weight, swa_last=fl.swa_last, head_blends=tuple(cfg.diffusion.head_blends),
        aux_normal_index=aux_normal_index, local_memory=fl.local_memory, agg_kwargs=agg_kwargs,
        min_valid_updates=fl.min_valid_updates, client_dropout=fl.client_dropout, round_dropout=fl.round_dropout,
        poisoned_clients=fl.poisoned_clients, seed=cfg.seed, logger=logger)


def train_and_evaluate(cfg, d: PreparedData, logger=None, aggregation: Optional[str] = None, prox_mu: float = 0.0,
                       agg_kwargs: Optional[Dict] = None, model_fn=None):
    """Train the classifier on prepared data and evaluate it once on the test split.

    Returns (model, trainer, report, test probabilities, test probabilities per inference option).
    """
    set_seed(cfg.seed)
    parts = client_partition(cfg, d)
    model_fn = model_fn or build_model_fn(cfg, d.X_tr.shape[1], d.num_classes, d.num_aux)
    trainer = build_trainer(cfg, model_fn, logger, aggregation, prox_mu, agg_kwargs, d.aux_names)
    t0 = time.time()
    model, history = trainer.fit(d.X_tr, d.y_tr, d.X_te, d.y_te, d.X_val, d.y_val, y_aux_train=d.y_aux_tr,
                                 real_mask=d.real_mask_tr, parts=parts, class_weights=d.class_weights)
    seconds = time.time() - t0
    evaluation, _, p_te = evaluate_model(model, d, cfg.device)
    options = inference_components(model, d, cfg.device, cfg.diffusion.head_blends) if history else {}
    report = {
        "num_classes": d.num_classes, "input_dim": int(d.X_tr.shape[1]), "seed": cfg.seed,
        "status": trainer.status, "best_round": trainer.best_round,
        "selection": {k: v for k, v in trainer.selection.items() if k != "candidates"},
        "selection_candidates": trainer.selection.get("candidates"), "local_memory": trainer.memory_info,
        **evaluation,
        "inference_options": [{"option": k, **evaluate_from_predictions(d.y_te, p.argmax(1), p)}
                              for k, p in options.items()],
        "clients": describe_partition(parts, d.y_tr, d.num_classes),
        "qkd": trainer.qkd.summary() if trainer.qkd is not None else None,
        "round_log": trainer.round_log, "history": history, "train_time_s": seconds,
        "data_access": d.data_access, "leakage": d.leakage,
    }
    if not trainer.status.get("deployable", True):
        report["metrics_not_applicable"] = "no update was accepted: these are the metrics of an untrained network"
    return model, trainer, report, p_te, options


def save_checkpoint(path: str, cfg, model, trainer: FederatedTrainer, d: PreparedData) -> None:
    """Everything evaluate.py needs: classifier, selected settings and the fitted feature extractor.

    The extractor is stored because training it again on another machine, or with another number of
    threads, gives slightly different features.
    """
    import dataclasses

    import torch

    mem = getattr(model, "memory", None)
    torch.save({"state_dict": model.state_dict(), "head_blend": model.head_blend,
                "aux_normal_index": model.aux_normal_index,
                "extractor": None if d.extractor is None else d.extractor.to_state(),
                "memory": None if mem is None else {"lam": mem.lam, "k": mem.k, "tau": mem.tau},
                "config": json.loads(json.dumps(dataclasses.asdict(cfg), default=str)),
                "input_dim": int(d.X_tr.shape[1]), "num_classes": d.num_classes, "num_aux": d.num_aux,
                "split_fingerprint": d.leakage["split_fingerprint"], "status": trainer.status}, path)


class Pipeline:
    """One complete run of the proposed framework, with its figures (python main.py)."""

    def __init__(self, cfg, logger=None, make_plots: bool = True) -> None:
        self.cfg = cfg
        self.logger = logger
        self.make_plots = make_plots

    def _log(self, msg: str) -> None:
        (self.logger.info if self.logger else print)(msg)

    def run(self) -> Dict:
        cfg = self.cfg
        out = cfg.output_dir
        os.makedirs(out, exist_ok=True)
        self._log(f"Device: {cfg.device}")
        d = prepare_data(cfg, self.logger)
        self._stage_curves(d)
        model, trainer, report, p_te, _ = train_and_evaluate(cfg, d, self.logger)

        tag = "binary" if cfg.data.binary else "multiclass"
        report = {"task": tag, **report}
        save_checkpoint(os.path.join(out, f"model_{tag}.pt"), cfg, model, trainer, d)
        np.savez_compressed(os.path.join(out, f"predictions_{tag}.npz"), y_true=d.y_te, y_pred=p_te.argmax(1),
                            y_prob=p_te, row_id=d.row_id["test"])
        np.savez_compressed(os.path.join(out, f"split_seed{cfg.seed}.npz"), **d.row_id)
        if report["history"]:
            pd.DataFrame(report["history"]).to_csv(os.path.join(out, f"history_{tag}.csv"), index=False)
        with open(os.path.join(out, f"report_{tag}.json"), "w", encoding="utf-8") as fh:
            json.dump(_json_safe(report), fh, indent=2)
        with open(os.path.join(out, "leakage_report.json"), "w", encoding="utf-8") as fh:
            json.dump(_json_safe(d.leakage), fh, indent=2)
        if self.make_plots and report["history"]:
            names = d.class_names
            plot_fl_performance(report["history"], os.path.join(out, "fl_performance.png"),
                                best_round=report["best_round"],
                                qber_threshold=cfg.qkd.qber_tolerance if cfg.qkd.mode == "finite_key"
                                else cfg.qkd.qber_threshold)
            plot_confusion(d.y_te, p_te.argmax(1), os.path.join(out, f"confusion_{tag}.png"), names,
                           title="Proposed framework - confusion matrix (test split)")
            plot_roc_curves({"Proposed": (d.y_te, p_te)}, os.path.join(out, f"roc_{tag}.png"), class_names=names)
        self._log(f"Status: {trainer.status}")
        if trainer.status["deployable"]:
            self._log("Test metrics: " + ", ".join(f"{k}={v:.4f}" for k, v in report["metrics"].items()))
        return report

    def _stage_curves(self, d: PreparedData) -> None:
        out = self.cfg.output_dir
        b, e = d.balancer, d.extractor
        if b is not None and b.counts_before is not None:
            pd.DataFrame({"class": d.class_names, "before": b.counts_before, "after": b.counts_after}
                         ).to_csv(os.path.join(out, "balancing_counts.csv"), index=False)
            if self.make_plots:
                plot_balancing(b.counts_before, b.counts_after, os.path.join(out, "vae_balancing.png"),
                               class_names=d.class_names)
        for name, stage, title, ylabel, label in (
                ("vae_loss", b, "Conditional VAE training loss", "ELBO loss", "CVAE loss"),
                ("cae_loss", e, "CNN autoencoder reconstruction loss", "MSE", "CAE reconstruction MSE")):
            if stage is not None and stage.loss_history:
                pd.DataFrame({"epoch": range(1, len(stage.loss_history) + 1), "loss": stage.loss_history}
                             ).to_csv(os.path.join(out, f"{name}.csv"), index=False)
                if self.make_plots:
                    plot_training_loss(stage.loss_history, os.path.join(out, f"{name}.png"), title=title,
                                       ylabel=ylabel, label=label)
