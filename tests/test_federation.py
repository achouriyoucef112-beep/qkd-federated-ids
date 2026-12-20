"""Partitions, federated stages, model selection and what happens without valid updates."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
import torch

from src.config import CNNCfg, QKDCfg, VAECfg
from src.balancing.simple import RandomOversampler, balanced_class_weights
from src.data.preprocessing import TabularEncoder
from src.features.ple import PiecewiseLinearEncoder
from src.federated import stages
from src.federated.partition import make_partition
from src.federated.trainer import FederatedTrainer
from src.models.diffusion_classifier import DiffusionClassifier
from src.utils.metrics import detection_at_far, validation_score


def _frame(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"proto": rng.choice(["tcp", "udp", "icmp"], n, p=[.6, .3, .1]),
                         "query": [f"h{v}" for v in rng.integers(0, 60, n)],
                         "bytes": (10 ** rng.uniform(0, 6, n)).round() * rng.integers(0, 2, n),
                         "duration": rng.exponential(1.0, n)})


# ---- partitions ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["iid", "dirichlet", "host"])
def test_partitions_cover_every_flow_once(kind):
    rng = np.random.default_rng(0)
    strat, hosts = rng.integers(0, 4, 4000), rng.integers(0, 40, 4000)
    parts = make_partition(kind, 5, strat, seed=1, alpha=0.1, hosts=hosts)
    assert np.array_equal(np.sort(np.concatenate(parts)), np.arange(4000)) and min(map(len, parts)) > 0
    if kind == "host":
        owners = [set(hosts[p]) for p in parts]
        assert sum(map(len, owners)) == len(set.union(*owners))
    skew = np.std([np.bincount(strat[p], minlength=4) / len(p) for p in parts], axis=0).max()
    assert skew < 0.02 if kind == "iid" else True
    assert skew > 0.2 if kind == "dirichlet" else True


# ---- federated stages -------------------------------------------------------------------------
def test_federated_encoder_equals_the_pooled_one():
    df = _frame()
    parts = make_partition("dirichlet", 4, pd.factorize(df["proto"])[0], seed=2, alpha=0.3)
    pooled = TabularEncoder(max_categories=8).fit(df)
    fed = stages.fit_encoder([df.iloc[p] for p in parts], stages.StageLedger(), 8, True, True, min_category_count=1)
    assert fed.columns_ == pooled.columns_ and np.allclose(fed.transform(df), pooled.transform(df), atol=1e-6)


def test_rare_categories_stay_on_the_client():
    df = _frame(200)
    df.loc[0, "query"] = "only-once.example"
    fed = stages.fit_encoder([df.iloc[:100], df.iloc[100:]], stages.StageLedger(), 500, True, True, min_category_count=5)
    assert "only-once.example" not in fed.keep["query"]


def test_ple_from_histograms_is_close_to_the_pooled_tree():
    rng = np.random.default_rng(0)
    x = rng.random((6000, 1), dtype=np.float32)
    y = ((x[:, 0] > 0.37) ^ (x[:, 0] > 0.81)).astype(np.int64)
    pooled = PiecewiseLinearEncoder(8).fit(x, y, [0])
    hist = sum(stages.class_histograms(x[i::3], y[i::3], [0], 2, 4096) for i in range(3))
    fed = stages.ple_from_histograms(hist, x.min(0), x.max(0), [0], 8)
    assert len(fed.edges[0]) == len(pooled.edges[0]) == 4
    assert np.allclose(fed.edges[0], pooled.edges[0], atol=2 / 4096)


def test_each_client_balances_only_its_own_flows():
    rng = np.random.default_rng(0)
    X = [rng.random((300, 6), dtype=np.float32) for _ in range(3)]
    y = [np.r_[np.zeros(m, int), np.ones(300 - m, int)] for m in (60, 30, 0)]
    cfg = VAECfg(latent_dim=2, hidden_dims=[8, 4], epochs=1, batch_size=64)
    ledger = stages.StageLedger()
    bal, total, need = stages.fit_balancer(X, y, 2, cfg, None, "cpu", ledger, None)
    assert need[:, 0].sum() == total[1] - total[0] and need[2, 0] == 0 and need[0, 0] == pytest.approx(2 * need[1, 0], abs=1)
    Xb, yb, _, synth = stages.oversample_locally(bal, X[0], y[0], y[0], need[0], np.array([0, -100]))
    assert synth.sum() == need[0, 0] and np.array_equal(Xb[~synth], X[0]) and (yb[synth] == 0).all()
    assert all(r["raw_flows_sent"] == 0 for r in ledger.rows)


def test_saved_extractor_gives_the_same_features(tmp_path):
    from src.features.cnn_extractor import CNNFeatureExtractor

    rng = np.random.default_rng(0)
    X = rng.random((300, 12), dtype=np.float32)
    ext = CNNFeatureExtractor(12, latent_dim=4, channels=(4, 8), epochs=1, batch_size=64, ple_bins=4,
                              supervised_weight=0.5, logger=None).fit(X, (X[:, 0] > 0.5).astype(int), [0, 1])
    torch.save(ext.to_state(), tmp_path / "e.pt")
    back = CNNFeatureExtractor.from_state(torch.load(tmp_path / "e.pt", weights_only=True))
    assert np.array_equal(ext.transform(X), back.transform(X))


def test_oversampler_and_class_weights():
    X, y = np.arange(10, dtype=np.float32)[:, None], np.array([0, 0] + [1] * 8)
    ros = RandomOversampler(2)
    Xb, yb, _ = ros.fit_resample(X, y, y)
    assert np.bincount(yb).tolist() == [8, 8] and np.array_equal(X[ros.source_index], Xb)
    assert ros.is_synthetic.sum() == 6 and set(Xb[ros.is_synthetic, 0]) <= {0.0, 1.0}
    assert np.allclose(balanced_class_weights(np.array([2, 8])), [2.5, 0.625])


# ---- training noise ------------------------------------------------------------------------------
def test_noise_controls_share_the_architecture_and_the_mean_variance():
    nets = {n: DiffusionClassifier(6, 2, beta_end=0.002, clean_prob=0.0, noise=n) for n in ("diffusion", "gaussian", "none")}
    sizes = {n: sum(p.numel() for p in m.parameters()) for n, m in nets.items()}
    assert len(set(sizes.values())) == 1
    var = float((nets["diffusion"].sqrt_one_minus_abar[1:] ** 2).mean())
    assert nets["gaussian"].gaussian_sigma ** 2 == pytest.approx(var, rel=1e-5)
    seen = []
    nets["none"]._features = lambda x, t: seen.append(x) or torch.zeros(len(x), 256)
    x = torch.rand(5, 6)
    nets["none"].train()(x)
    assert torch.equal(seen[0], x)


# ---- selection and metrics --------------------------------------------------------------------------
def test_validation_score_is_the_same_pooled_or_reported_per_client():
    from sklearn.metrics import f1_score, log_loss

    rng = np.random.default_rng(0)
    y, p1 = rng.integers(0, 2, 900), rng.random(900)
    P = np.c_[1 - p1, p1]
    f1, neg_loss = validation_score(y, P)
    assert f1 == pytest.approx(f1_score(y, P.argmax(1), average="weighted"))
    assert -neg_loss == pytest.approx(log_loss(y, P))
    assert -neg_loss == pytest.approx(np.average([-validation_score(y[i::3], P[i::3])[1] for i in range(3)]))


def test_detection_at_far_never_exceeds_the_target():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(2000, int), np.ones(2000, int)]
    s = np.r_[rng.normal(0, 1, 2000), rng.normal(3, 1, 2000)]
    for far in (0.001, 0.01, 0.1):
        r = detection_at_far(y, s, far)
        assert r["false_alarms"] == int(far * 2000) and r["far"] <= far
    tied = detection_at_far(np.array([0, 0, 0, 1]), np.array([.5, .5, .5, .9]), 0.4)
    assert tied["false_alarms"] == 0 and tied["detection_rate"] == 1.0


# ---- Algorithm 1 ----------------------------------------------------------------------------------------
def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((n, 5), dtype=np.float32)
    return X, (X[:, 0] + 0.2 * X[:, 1] > 0.6).astype(np.int64)


def _trainer(qkd=None, **kw):
    torch.manual_seed(0)
    fn = lambda: DiffusionClassifier(5, 2, hidden=16, time_emb_dim=8, depth=1, beta_end=0.002)   # noqa: E731
    args = dict(num_clients=2, rounds=3, local_epochs=1, lr=0.01, batch_size=32, device="cpu", qkd_cfg=qkd, seed=0)
    return FederatedTrainer(fn, **{**args, **kw})


def _fit(tr, **kw):
    (X, y), (Xv, yv) = _toy(), _toy(200, 1)
    return tr.fit(X, y, Xv, yv, Xv, yv, **kw)


def test_channel_does_not_change_the_training():
    plain, _ = _fit(_trainer())
    secured, _ = _fit(_trainer(QKDCfg()))
    assert all(torch.equal(a, b) for a, b in zip(plain.state_dict().values(), secured.state_dict().values()))


def test_all_updates_rejected_without_fallback():
    tr = _trainer(QKDCfg(eavesdropper=True))
    start = copy.deepcopy(tr.global_model.state_dict())
    model, history = _fit(tr)
    assert history == [] and tr.best_round is None
    assert tr.status["state"] == "no_valid_update" and tr.status["deployable"] is False
    assert all(torch.equal(start[k], v) for k, v in model.state_dict().items())


def test_all_updates_rejected_returns_the_deployed_model():
    tr = _trainer(QKDCfg(eavesdropper=True))
    deployed = {k: v + 1 if v.is_floating_point() else v for k, v in tr.global_model.state_dict().items()}
    model, _ = _fit(tr, fallback_state=deployed)
    assert tr.status["deployable"] is True and tr.status["state"] == "no_valid_update"
    assert all(torch.equal(deployed[k], v) for k, v in model.state_dict().items())


def test_round_below_the_quorum_leaves_the_model_unchanged():
    tr = _trainer(QKDCfg(eavesdropper=True, eve_links=1), min_valid_updates=2)
    _, history = _fit(tr)
    assert history == [] and all(r["accepted"] == 1 and not r["aggregated"] for r in tr.round_log)


def test_lost_rounds_and_offline_clients_are_logged():
    tr = _trainer(rounds=12, round_dropout=0.5, client_dropout=0.5)
    _fit(tr)
    seen = set(tr.status["outcomes"])
    assert {"accepted", "client_offline", "round_lost"} <= seen
    assert tr.status["rounds_aggregated"] == sum(r["aggregated"] for r in tr.round_log) < 12
