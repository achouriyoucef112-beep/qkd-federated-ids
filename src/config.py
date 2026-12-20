"""Typed configuration objects loaded from a YAML file.

Keeping every hyper-parameter in one place makes experiments reproducible and
keeps the pipeline modules free of magic numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List

import yaml


@dataclass
class DataCfg:
    csv_path: str
    label_column: str
    binary: bool = True
    normal_value: Any = 0
    test_size: float = 0.2
    drop_columns: List[str] = field(default_factory=list)
    extra_label_columns: List[str] = field(default_factory=list)
    val_size: float = 0.1              # validation split carved from TRAIN (model selection)
    max_categories: int = 32           # top-K categories kept per categorical column
    log_transform: bool = True         # log1p on heavy-tailed numeric columns
    frequency_encoding: bool = True    # add a frequency-encoded column per categorical
    duplicate_policy: str = "drop"     # drop: one record per vector | group: keep rows, group-aware | none: leaky
    conflict_policy: str = "drop"      # same vector, contradictory labels: drop | majority (policy "drop")
    timing_columns: List[str] = field(default_factory=lambda: ["duration"])  # ignored in the "signature"
    strict_duplicates: bool = False    # flows differing only by timing_columns count as the same flow
    aux_label_column: Any = None       # optional fine-grained training-only target (e.g. "type")
    split_by: str = "record"           # record | session (unordered host pair) | host (source host):
                                       # with session / host, a whole group stays on one side of every split
    split_fold: int = 0                # group-aware splits: which of the 1/test_size folds is the test set
                                       # (a few huge groups make the folds nearly independent of the seed)
    host_columns: List[str] = field(default_factory=lambda: ["src_ip", "dst_ip"])  # grouping only, never inputs


@dataclass
class VAECfg:
    latent_dim: int = 32
    hidden_dims: List[int] = field(default_factory=lambda: [256, 128])
    epochs: int = 30
    batch_size: int = 128
    lr: float = 1e-3
    beta: float = 1.0
    sampling: str = "posterior"        # posterior (latent-neighbourhood) | prior
    snap_categorical: bool = True      # decode one-hot blocks to a valid category
    temperature: float = 0.5
    target_ratio: float = 1.0
    method: str = "cvae"               # cvae | oversample (copies of real flows) | class_weight (loss weights)


@dataclass
class CNNCfg:
    latent_dim: int = 64
    channels: List[int] = field(default_factory=lambda: [32, 64])
    epochs: int = 30
    batch_size: int = 128
    lr: float = 1e-3
    supervised_weight: float = 0.5     # auxiliary CE loss on the latent (supervised AE)
    fusion: bool = True                # output [x, PLE(x), z] instead of z only
    ple_bins: int = 64                 # target-aware piecewise-linear encoding bins (0 = off)
    fit_on: str = "balanced"           # balanced = after the balancing stage | real = real training flows only
                                       # ("real" keeps the extractor identical whatever the balancing method)


@dataclass
class DiffCfg:
    timesteps: int = 100
    hidden: int = 256
    time_emb_dim: int = 64
    eval_timestep: int = 0
    beta_end: float = 0.002
    depth: int = 3
    dropout: float = 0.1
    clean_prob: float = 0.5
    noise: str = "diffusion"           # diffusion | gaussian (one fixed sigma, same mean variance) | none
    aux_weight: float = 0.0            # weight of the auxiliary (attack-category) loss
    head_blends: List[float] = field(default_factory=lambda: [0.0])  # candidates, chosen on val


@dataclass
class FLCfg:
    num_clients: int = 3
    rounds: int = 5
    local_epochs: int = 1
    lr: float = 1e-3
    batch_size: int = 64
    aggregation: str = "fedavg"
    lr_schedule: str = "cosine"
    weight_decay: float = 1e-4
    label_smoothing: float = 0.0
    local_memory: bool = False         # client-side kNN memory at inference (kNN-Per)
    swa_last: int = 0                  # SWA over the last K global models (0 = off), chosen on val
    select_metric: str = "f1"          # the ONE validation criterion used for every choice (checkpoint, SWA,
                                       # head blend, kNN memory); ties -> lower validation cross-entropy
    partition: str = "iid"             # iid | dirichlet (label skew on the attack category) | host
    dirichlet_alpha: float = 0.5
    stages: str = "central"            # central = encoders, CVAE, CNN-AE, PLE fitted on pooled training flows
                                       # federated = every stage is fitted without pooling raw flows
    min_category_count: int = 5        # federated stages: a client withholds category values it saw less often
    ple_histogram_bins: int = 4096     # federated PLE: resolution of the class histograms sent by the clients
    min_valid_updates: int = 1         # a round is aggregated only with at least this many accepted updates
    client_dropout: float = 0.0        # probability that a client misses a round (availability study)
    round_dropout: float = 0.0         # probability that a whole round is lost (availability study)
    poisoned_clients: int = 0          # clients sending sign-flipped updates THROUGH the secure channel


@dataclass
class QKDCfg:
    enabled: bool = True
    mode: str = "finite_key"           # finite_key | demo (first version: 1,280 noiseless pulses, hash only)
    cipher: str = "sha256-ctr"         # sha256-ctr (keystream + HMAC-SHA256) | aes-256-gcm
    key_length: int = 256              # demo mode only
    qber_threshold: float = 0.11       # demo mode only: asymptotic decision rule, NOT a finite-key guarantee
    eavesdropper: bool = False         # intercept-resend attack
    eve_fraction: float = 1.0          # fraction of the pulses Eve intercepts when eavesdropper is true
    eve_links: int = -1                # number of attacked client links (-1 = all)
    # --- finite_key mode: quantum channel -----------------------------------------
    pulses: int = 400000               # pulses sent per session (single-photon source assumed)
    key_basis_prob: float = 0.5        # probability of the key basis, for both parties
    distance_km: float = 20.0
    attenuation_db_km: float = 0.2
    detector_efficiency: float = 0.2
    dark_count: float = 1.0e-6         # per pulse
    misalignment: float = 0.01         # intrinsic error rate of a detected signal
    pulse_rate_hz: float = 1.0e8       # assumed source rate, used only to convert pulses into seconds
    # --- finite_key mode: security parameters ---------------------------------------
    qber_tolerance: float = 0.03       # Q_tol: the session aborts above it
    ec_efficiency: float = 1.25        # reconciliation leakage budget = ec_efficiency * n * h(Q_tol)
    eps_sec: float = 1.0e-10
    eps_cor: float = 1.0e-15
    preshared_bits: int = 8192         # initial secret shared by each client and the server (authentication)
    max_attempts: int = 1              # QKD sessions tried per client and round before giving up
    key_outage: float = 0.0            # probability that a link delivers no key (availability study)


@dataclass
class Config:
    seed: int
    device: str
    output_dir: str
    use_balancing: bool
    use_feature_extraction: bool
    data: DataCfg
    vae: VAECfg
    cnn: CNNCfg
    diffusion: DiffCfg
    federated: FLCfg
    qkd: QKDCfg
    cache_dir: str = "results/.cache"


def _resolve_device(name: str) -> str:
    if name == "auto":
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    return name


def load_config(path: str) -> Config:
    """Read a YAML file and build a fully-typed Config object."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    return Config(
        seed=raw.get("seed", 42),
        device=_resolve_device(raw.get("device", "auto")),
        output_dir=raw.get("output_dir", "results"),
        use_balancing=raw.get("use_balancing", True),
        use_feature_extraction=raw.get("use_feature_extraction", True),
        data=DataCfg(**raw["data"]),
        vae=VAECfg(**raw.get("vae", {})),
        cnn=CNNCfg(**raw.get("cnn", {})),
        diffusion=DiffCfg(**raw.get("diffusion", {})),
        federated=FLCfg(**raw.get("federated", {})),
        qkd=QKDCfg(**raw.get("qkd", {})),
        cache_dir=raw.get("cache_dir", "results/.cache"),
    )
