"""Shared data preparation used by the pipeline AND every experiment.

    preprocess -> train/val split -> [balancing] -> [CNN-AE feature fusion]

``federated.stages`` decides who fits these stages: "central" pools the training
flows of every client (the setting of the paper: only the classifier is federated),
"federated" fits them without pooling raw flows (see ``src/federated/stages.py``).
``PreparedData.data_access`` lists, for the setting used, who sees what.

Running exactly the same function everywhere guarantees that the proposed
model, the baselines, the ablation variants and the FL-aggregation variants
are all trained/evaluated on identical splits and features (fair comparison).

The validation split is carved out before any fitting and before balancing; it
only contains real samples and is used for model selection (best round), never
the test set. All three splits are free of shared feature vectors: see
``PreparedData.leakage`` for the measured overlap.
"""
from __future__ import annotations

import os
import pickle
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from src.balancing.simple import RandomOversampler, balanced_class_weights
from src.balancing.vae_balancer import VAEBalancer
from src.data.preprocessing import encode_splits, load_and_preprocess, load_and_split
from src.features.cnn_extractor import CNNFeatureExtractor
from src.federated import stages
from src.federated.partition import describe_partition, make_partition
from src.utils.seed import set_seed


@dataclass
class PreparedData:
    X_tr: np.ndarray
    y_tr: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_te: np.ndarray
    y_te: np.ndarray
    num_classes: int
    class_names: List[str]
    raw_dim: int = 0
    y_aux_tr: Optional[np.ndarray] = None   # auxiliary (attack-category) targets, -100 = unknown
    y_aux_te: Optional[np.ndarray] = None   # test attack category: per-attack reporting only
    leakage: dict = field(default_factory=dict)   # duplicates and split overlap (see load_and_preprocess)
    signature_seen_te: Optional[np.ndarray] = None  # test flow matches a training flow except for its timing
    num_aux: int = 0
    real_mask_tr: Optional[np.ndarray] = None   # True = real flow, False = VAE synthetic
    aux_names: List[str] = field(default_factory=list)
    balancer: Optional[VAEBalancer] = None
    extractor: Optional[CNNFeatureExtractor] = None
    notes: dict = field(default_factory=dict)
    class_weights: Optional[np.ndarray] = None      # loss weights (balancing method "class_weight")
    source_index_tr: Optional[np.ndarray] = None    # real training flow behind every training row
    hosts_real_tr: Optional[np.ndarray] = None      # source host of the real training flows (partition only)
    y_aux_real_tr: Optional[np.ndarray] = None
    parts: Optional[List[np.ndarray]] = None        # rows of each client; set here by the federated stages
    signature_te: Optional[np.ndarray] = None       # bootstrap clusters of the test flows
    session_te: Optional[np.ndarray] = None
    row_id: dict = field(default_factory=dict)      # split -> row numbers in the original CSV
    data_access: List[dict] = field(default_factory=list)


def _code_fingerprint(federated: bool = False) -> str:
    """Hash of the source files that influence the prepared data (cache invalidation)."""
    import hashlib

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = ["data/preprocessing.py", "data/prepare.py", "balancing/vae_balancer.py",
             "models/vae.py", "models/cnn_autoencoder.py", "features/cnn_extractor.py",
             "features/ple.py", "balancing/simple.py"]
    if federated:
        files += ["federated/stages.py", "federated/partition.py", "federated/server.py"]
    h = hashlib.sha1()
    for f in files:
        with open(os.path.join(here, f), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:12]


def _cache_path(cfg, use_balancing: bool, use_feature_extraction: bool) -> str:
    import dataclasses
    import hashlib
    import json

    key = {
        "seed": cfg.seed, "bal": use_balancing, "fe": use_feature_extraction,
        "data": dataclasses.asdict(cfg.data), "vae": dataclasses.asdict(cfg.vae),
        "cnn": dataclasses.asdict(cfg.cnn), "code": _code_fingerprint(cfg.federated.stages == "federated"),
    }
    if cfg.federated.stages == "federated":       # the client partition changes the fitted stages
        fl = cfg.federated
        key["fed"] = [fl.num_clients, fl.partition, fl.dirichlet_alpha, fl.min_category_count,
                      fl.ple_histogram_bins]
    h = hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:12]
    return os.path.join(cfg.cache_dir, f"prepared_bal{int(use_balancing)}_fe{int(use_feature_extraction)}_{h}.pkl")


def prepare_data(cfg, logger=None, use_balancing: Optional[bool] = None,
                 use_feature_extraction: Optional[bool] = None,
                 use_cache: bool = True) -> PreparedData:
    """Prepare (or load from cache) the shared data for one configuration."""
    def log(msg: str) -> None:
        (logger.info if logger else print)(msg)

    use_balancing = cfg.use_balancing if use_balancing is None else use_balancing
    use_feature_extraction = (
        cfg.use_feature_extraction if use_feature_extraction is None else use_feature_extraction
    )
    path = _cache_path(cfg, use_balancing, use_feature_extraction) if cfg.cache_dir else None
    if use_cache and path and os.path.exists(path):
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        log(f"Loaded prepared data from cache: {path}")
        return data

    set_seed(cfg.seed)
    data = _prepare(cfg, log, logger, use_balancing, use_feature_extraction)
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"        # atomic: parallel workers never read a partial file
        with open(tmp, "wb") as fh:
            pickle.dump(data, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    return data


def client_partition(cfg, data: PreparedData) -> List[np.ndarray]:
    """Training rows of each client.

    The real flows are partitioned; a synthetic or copied flow goes to the client that
    holds the real flow it comes from, so every client only balances its own data.
    """
    if data.parts is not None:
        return data.parts
    fl = cfg.federated
    strat = data.y_aux_real_tr if data.y_aux_real_tr is not None else None
    if strat is None:
        strat = data.y_tr[np.argsort(data.source_index_tr)][: int(data.real_mask_tr.sum())]
    parts = make_partition(fl.partition, fl.num_clients, strat, cfg.seed, fl.dirichlet_alpha, data.hosts_real_tr)
    owner = np.empty(len(strat), dtype=np.int64)
    for k, p in enumerate(parts):
        owner[p] = k
    row_owner = owner[data.source_index_tr]
    return [np.where(row_owner == k)[0] for k in range(fl.num_clients)]


def _finish(cfg, meta, arrays, num_classes, class_names, raw_dim, **extra) -> PreparedData:
    X_tr, y_tr, X_val, y_val, X_te, y_te, y_aux = arrays
    hidden = ("leakage", "signature_seen_te", "row_id", "signature_te", "session_te", "hosts_tr", "hosts_val")
    return PreparedData(
        X_tr=X_tr.astype(np.float32), y_tr=y_tr.astype(np.int64),
        X_val=X_val.astype(np.float32), y_val=y_val.astype(np.int64),
        X_te=X_te.astype(np.float32), y_te=y_te.astype(np.int64),
        num_classes=num_classes, class_names=class_names, raw_dim=raw_dim,
        y_aux_tr=y_aux.astype(np.int64) if meta.get("aux_names") else None,
        y_aux_te=meta.get("y_aux_te"), leakage=meta["leakage"], signature_seen_te=meta["signature_seen_te"],
        num_aux=len(meta.get("aux_names") or []), aux_names=list(meta.get("aux_names") or []),
        hosts_real_tr=meta.get("hosts_tr"), y_aux_real_tr=meta.get("y_aux_tr"),
        signature_te=meta["signature_te"], session_te=meta["session_te"], row_id=meta["row_id"],
        notes={"meta": {k: v for k, v in meta.items() if not k.startswith("y_aux") and k not in hidden}},
        **extra,
    )


def _prepare(cfg, log, logger, use_balancing: bool, use_feature_extraction: bool) -> PreparedData:
    if cfg.federated.stages not in ("central", "federated"):
        raise ValueError(f"Unknown federated.stages: {cfg.federated.stages!r} (central | federated)")
    if cfg.federated.stages == "federated":
        return _prepare_federated(cfg, log, logger, use_balancing, use_feature_extraction)

    X_tr, X_val, X_te, y_tr, y_val, y_te, num_classes, class_names, meta = load_and_preprocess(cfg, logger)
    raw_dim, n_real = X_tr.shape[1], len(y_tr)
    y_aux = meta["y_aux_tr"] if meta.get("y_aux_tr") is not None else np.full(n_real, -100, dtype=np.int64)

    def fit_extractor(X, y):
        ext = CNNFeatureExtractor(
            input_dim=X.shape[1], latent_dim=cfg.cnn.latent_dim, channels=tuple(cfg.cnn.channels),
            epochs=cfg.cnn.epochs, batch_size=cfg.cnn.batch_size, lr=cfg.cnn.lr,
            supervised_weight=cfg.cnn.supervised_weight, fusion=cfg.cnn.fusion, ple_bins=cfg.cnn.ple_bins,
            num_classes=num_classes, device=cfg.device, logger=logger)
        return ext.fit(X, y, continuous_cols=meta["continuous"])

    if cfg.cnn.fit_on not in ("balanced", "real"):
        raise ValueError(f"Unknown cnn.fit_on: {cfg.cnn.fit_on!r} (balanced | real)")
    extractor = None
    if use_feature_extraction and cfg.cnn.fit_on == "real":     # same extractor whatever the balancing method
        extractor = fit_extractor(X_tr, y_tr)
        set_seed(cfg.seed + 1)

    balancer, class_weights = None, None
    method = cfg.vae.method if use_balancing else "none"
    if method == "cvae":
        balancer = VAEBalancer(
            num_classes=num_classes, latent_dim=cfg.vae.latent_dim, hidden_dims=tuple(cfg.vae.hidden_dims),
            epochs=cfg.vae.epochs, batch_size=cfg.vae.batch_size, lr=cfg.vae.lr, beta=cfg.vae.beta,
            sampling=cfg.vae.sampling, temperature=cfg.vae.temperature, target_ratio=cfg.vae.target_ratio,
            onehot_groups=meta["onehot_groups"] if cfg.vae.snap_categorical else None,
            device=cfg.device, logger=logger)
    elif method == "oversample":
        balancer = RandomOversampler(num_classes, cfg.vae.target_ratio, logger)
    elif method == "class_weight":
        class_weights = balanced_class_weights(np.bincount(y_tr, minlength=num_classes))
        log(f"[Class weights] {np.round(class_weights, 4).tolist()}")
    elif method != "none":
        raise ValueError(f"Unknown vae.method: {method!r} (cvae | oversample | class_weight)")
    else:
        log("[skip] balancing disabled")
    if balancer is not None:
        X_tr, y_tr, y_aux = balancer.fit_resample(X_tr, y_tr, y_aux=y_aux)

    if use_feature_extraction:
        if extractor is None:
            extractor = fit_extractor(X_tr, y_tr)
        X_tr = extractor.transform(X_tr)
        X_val = extractor.transform(X_val) if len(X_val) else X_val
        X_te = extractor.transform(X_te)
        log(f"[Feature extraction] {raw_dim} -> {X_tr.shape[1]} dims "
            f"({'fused [x, PLE(x), CNN-AE z]' if cfg.cnn.fusion else 'CNN-AE latent only'})")
    else:
        log("[skip] CNN-AE feature extraction disabled")

    access = [{"component": c, "fitted_on": "pooled training flows (real"
               + (" + synthetic)" if c in ("CNN-AE", "PLE bins") and balancer is not None
                  and cfg.cnn.fit_on == "balanced" else ")"),
               "raw_flows_seen_by": "one central party", "labels_used": lab}
              for c, lab in (("category vocabulary, scaling", "none"), ("balancing (" + method + ")", "normal / attack"),
                             ("CNN-AE", "normal / attack"), ("PLE bins", "normal / attack"))]
    access.append({"component": "classifier", "fitted_on": "local flows, FedAvg on the weights",
                   "raw_flows_seen_by": "the owning client", "labels_used": "normal / attack, attack category"})
    return _finish(
        cfg, meta, (X_tr, y_tr, X_val, y_val, X_te, y_te, y_aux), num_classes, class_names, raw_dim,
        real_mask_tr=(~balancer.is_synthetic) if balancer is not None else np.ones(len(y_tr), dtype=bool),
        source_index_tr=balancer.source_index if balancer is not None else np.arange(n_real),
        balancer=balancer, extractor=extractor, class_weights=class_weights, data_access=access)


def _prepare_federated(cfg, log, logger, use_balancing: bool, use_feature_extraction: bool) -> PreparedData:
    """Every stage fitted by the clients; the server only receives what the ledger lists."""
    fl, ledger = cfg.federated, stages.StageLedger()
    table = load_and_split(cfg, logger)
    y_real = table.y[table.tr_idx]
    strat = table.y_aux[table.tr_idx] if table.y_aux is not None else y_real
    hosts = table.hosts[table.tr_idx] if table.hosts is not None else None
    own = make_partition(fl.partition, fl.num_clients, strat, cfg.seed, fl.dirichlet_alpha, hosts)
    for row in describe_partition(own, y_real, table.num_classes):
        log(f"  client {row['client']}: {row['flows']} flows, classes {row['class_counts']}")

    frames = [table.X_df.iloc[table.tr_idx[p]] for p in own]
    enc = stages.fit_encoder(frames, ledger, cfg.data.max_categories, cfg.data.log_transform,
                             cfg.data.frequency_encoding, fl.min_category_count)
    X_all, X_val, X_te, y_tr, y_val, y_te, num_classes, class_names, meta = encode_splits(cfg, table, enc, logger)
    raw_dim = X_all.shape[1]
    y_aux_all = meta["y_aux_tr"] if meta.get("y_aux_tr") is not None else np.full(len(y_tr), -100, dtype=np.int64)
    X = [X_all[p] for p in own]
    y = [y_tr[p] for p in own]
    aux = [y_aux_all[p] for p in own]
    real = [np.ones(len(p), dtype=bool) for p in own]

    balancer, class_weights = None, None
    method = cfg.vae.method if use_balancing else "none"
    if method == "cvae":
        balancer, total, need = stages.fit_balancer(
            X, y, num_classes, cfg.vae, meta["onehot_groups"] if cfg.vae.snap_categorical else None,
            cfg.device, ledger, logger)
        # a synthetic flow inherits the attack category of its class only when the class has a single one
        aux_of_class = np.array([(lambda v: int(v[0]) if len(v) == 1 else -100)(np.unique(y_aux_all[y_tr == c]))
                                 for c in range(num_classes)], dtype=np.int64)
        for k in range(fl.num_clients):
            X[k], y[k], aux[k], synth = stages.oversample_locally(balancer, X[k], y[k], aux[k], need[k], aux_of_class)
            real[k] = ~synth
        balancer.counts_before = total
        balancer.counts_after = np.sum([np.bincount(v, minlength=num_classes) for v in y], axis=0)
        log(f"[Fed. balancing] class counts {total.tolist()} -> {balancer.counts_after.tolist()}")
    elif method == "class_weight":
        class_weights = balanced_class_weights(np.bincount(y_tr, minlength=num_classes))
        ledger.add("balancing", "number of flows per class", True, 8 * num_classes)
    elif method != "none":
        raise ValueError(f"vae.method {method!r} is not available with federated stages")

    extractor = None
    if use_feature_extraction:
        extractor = stages.fit_extractor(X, y, meta["continuous"], num_classes, cfg.cnn, cfg.device, ledger,
                                         logger, fl.ple_histogram_bins)
        X = [extractor.transform(a) for a in X]
        X_val, X_te = extractor.transform(X_val), extractor.transform(X_te)
        log(f"[Fed. feature extraction] {raw_dim} -> {X[0].shape[1]} dims")

    bounds = np.cumsum([0] + [len(v) for v in y])
    access = [{"component": r["stage"], "fitted_on": "local flows only", "raw_flows_seen_by": "the owning client",
               "labels_used": "normal / attack" if r["derived_from_labels"] else "none",
               "sent_to_server": r["sent_by_each_client"], "rounds": r["rounds"],
               "bytes_per_client_per_round": r["bytes_per_client_per_round"]} for r in ledger.rows]
    access.append({"component": "classifier", "fitted_on": "local flows only", "raw_flows_seen_by": "the owning client",
                   "labels_used": "normal / attack, attack category", "sent_to_server": "classifier weights",
                   "rounds": fl.rounds})
    real_mask = np.concatenate(real)
    return _finish(
        cfg, meta, (np.concatenate(X), np.concatenate(y), X_val, y_val, X_te, y_te, np.concatenate(aux)),
        num_classes, class_names, raw_dim, real_mask_tr=real_mask, balancer=balancer, extractor=extractor,
        class_weights=class_weights, data_access=access,
        parts=[np.arange(bounds[k], bounds[k + 1]) for k in range(fl.num_clients)])
