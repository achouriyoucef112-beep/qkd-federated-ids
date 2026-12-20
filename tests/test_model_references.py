"""Numerical checks of every model component against its reference implementation.

Each oracle below is an independent re-statement of the code in the cited GitHub
file (see MODEL_VERIFICATION.md for the pinned commits). The reference repositories
are not imported: most need heavy dependencies and are research snapshots.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.baselines.models import MLPBaseline
from src.features.cnn_extractor import CNNFeatureExtractor
from src.features.ple import PiecewiseLinearEncoder
from src.federated.client import local_train
from src.federated.memory import knn_proba
from src.federated.server import aggregate, coordinate_median, fedavg, krum, trimmed_mean
from src.models.cnn_autoencoder import CNN1DAutoencoder
from src.models.diffusion_classifier import DiffusionClassifier, FiLMResBlock, SinusoidalTimeEmbedding
from src.models.vae import CVAE, cvae_loss
from src.security.qkd import BB84
from src.utils.metrics import evaluate_from_predictions, holm_adjust, wilson_interval


def _states(n: int, seed: int = 0):
    torch.manual_seed(seed)
    return [{"w": torch.randn(4, 3), "b": torch.randn(5), "steps": torch.tensor(n)} for _ in range(n)]


# ---- adap/flower framework/py/flwr/server/strategy/aggregate.py ---------------
def test_fedavg_matches_flower_aggregate():
    states = _states(5)
    sizes = [10, 20, 30, 40, 50]
    out = fedavg(states, sizes)
    # aggregate(): sum(layer * num_examples) / num_examples_total
    oracle = sum(s["w"].numpy() * m for s, m in zip(states, sizes)) / sum(sizes)
    assert np.allclose(out["w"].numpy(), oracle, atol=1e-6)
    assert out["steps"].dtype == states[0]["steps"].dtype


@pytest.mark.parametrize("n", [3, 4, 5])
def test_median_matches_flower_np_median(n):
    states = _states(n)
    out = coordinate_median(states)
    oracle = np.median(np.stack([s["w"].numpy() for s in states]), axis=0)
    assert np.allclose(out["w"].numpy(), oracle, atol=1e-6)


@pytest.mark.parametrize("ratio", [0.0, 0.2, 0.4])
def test_trimmed_mean_matches_flower_trim_mean(ratio):
    states = _states(5)
    out = trimmed_mean(states, trim_ratio=ratio)
    arr = np.stack([s["w"].numpy() for s in states])
    low = int(ratio * 5)                      # _trim_mean: lowercut / uppercut after np.partition
    oracle = np.mean(np.sort(arr, axis=0)[low: 5 - low], axis=0)
    assert np.allclose(out["w"].numpy(), oracle, atol=1e-6)


def test_krum_matches_flower_aggregate_krum():
    states = [{"w": torch.tensor(v, dtype=torch.float32)} for v in
              ([0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [0.1, 0.1], [9.0, 9.0], [8.0, -7.0])]
    f = 2
    flat = np.array([s["w"].numpy() for s in states])
    dist = ((flat[:, None] - flat[None]) ** 2).sum(-1)       # _compute_distances: squared distances
    num_closest = max(1, len(states) - f - 2)
    scores = [dist[i][np.argsort(dist[i])[1: num_closest + 1]].sum() for i in range(len(states))]
    oracle = flat[int(np.argmin(scores))]
    assert np.allclose(krum(states, f=f)["w"].numpy(), oracle)


def test_krum_ignores_a_byzantine_update():
    states = _states(5)
    states[0] = {k: (v * 1000 if v.is_floating_point() else v) for k, v in states[0].items()}
    chosen = krum(states, f=1)["w"]
    assert not torch.equal(chosen, states[0]["w"])


def test_aggregate_dispatch_uses_fedavg_for_fedprox():
    states = _states(3)
    assert torch.equal(aggregate("fedprox", states, [1, 2, 3])["w"], fedavg(states, [1, 2, 3])["w"])


# ---- litian96/FedProx flearn/optimizer/pgd.py ----------------------------------
def test_fedprox_gradient_matches_reference_update():
    """pgd.py: w <- w - lr * (grad + mu * (w - w_global)), the gradient of mu/2 ||w - w_g||^2."""
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(6))
    w_g = torch.randn(6)
    mu = 0.01
    ((mu / 2.0) * ((w - w_g) ** 2).sum()).backward()
    assert torch.allclose(w.grad, mu * (w.detach() - w_g))


def test_local_train_applies_the_proximal_term():
    """A huge mu pins the local model to the global one; mu = 0 lets it move."""
    def run(mu: float) -> float:
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 2)
        start = [p.detach().clone() for p in model.parameters()]
        X, y = torch.randn(64, 4), torch.randint(0, 2, (64,))
        loader = [(X[i: i + 16], y[i: i + 16]) for i in range(0, 64, 16)]
        state, *_ = local_train(model, loader, 3, 0.05, "cpu", prox_mu=mu, global_params=start, grad_clip=0.0)
        return float(sum(((state[k] - p) ** 2).sum() for k, p in zip(["weight", "bias"], start)))
    assert run(1000.0) < 0.2 * run(0.0)


# ---- openai/guided-diffusion guided_diffusion/{nn,gaussian_diffusion,unet}.py ---
def test_time_embedding_matches_guided_diffusion():
    dim, max_period = 64, 10000
    t = torch.tensor([0, 1, 7, 99])
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32) / half)
    args = t[:, None].float() * freqs[None]
    # timestep_embedding() concatenates [cos, sin]; here it is [sin, cos]: same basis
    oracle = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    assert torch.allclose(SinusoidalTimeEmbedding(dim)(t), oracle, atol=1e-6)


def test_q_sample_matches_ddpm_forward_process():
    model = DiffusionClassifier(8, 2, timesteps=100, beta_end=0.002)
    betas = np.linspace(1e-4, 0.002, 100, dtype=np.float64)
    abar = np.cumprod(1.0 - betas)                    # alphas_cumprod
    torch.manual_seed(0)
    x0, noise = torch.rand(5, 8), torch.randn(5, 8)
    t = torch.tensor([0, 1, 10, 50, 99])
    out = model.q_sample(x0, t, noise).numpy()
    oracle = (np.sqrt(abar[t.numpy()])[:, None] * x0.numpy()
              + np.sqrt(1 - abar[t.numpy()])[:, None] * noise.numpy())
    assert np.allclose(out, oracle, atol=1e-5)
    assert 0.88 < abar[-1] < 0.92          # stated in the module docstring: mild corruption only


def test_film_block_matches_guided_diffusion_scale_shift_norm():
    """unet.py ResBlock: h = out_norm(h) * (1 + scale) + shift; conditioning starts at identity."""
    torch.manual_seed(0)
    block = FiLMResBlock(16, 8, dropout=0.0).eval()
    h, temb = torch.randn(3, 16), torch.randn(3, 8)
    with torch.no_grad():
        block.film.weight.normal_()
        scale, shift = block.film(temb).chunk(2, dim=1)
        x = block.norm(h) * (1.0 + scale) + shift
        oracle = h + block.fc2(F.silu(block.fc1(x)))
        assert torch.allclose(block(h, temb), oracle)
    fresh = FiLMResBlock(16, 8)
    assert (fresh.film.weight == 0).all() and (fresh.film.bias == 0).all()   # zero_module


def test_classifier_uses_the_clean_input_at_evaluation():
    torch.manual_seed(0)
    model = DiffusionClassifier(8, 2, timesteps=100, beta_end=0.002).eval()
    x = torch.rand(4, 8)
    with torch.no_grad():
        assert torch.equal(model(x), model(x))   # deterministic: no noise at t = 0


# ---- pytorch/examples vae/main.py + timbmg/VAE-CVAE-MNIST train.py ---------------
def test_cvae_loss_matches_reference():
    torch.manual_seed(0)
    x = torch.rand(8, 10)
    recon = torch.sigmoid(torch.randn(8, 10))
    mu, logvar = torch.randn(8, 4), torch.randn(8, 4)
    bce = F.binary_cross_entropy(recon, x, reduction="sum")
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    assert torch.allclose(cvae_loss(recon, x, mu, logvar), (bce + kld) / x.size(0))     # train.py loss_fn


def test_cvae_conditions_encoder_and_decoder_like_reference():
    model = CVAE(10, 2, latent_dim=4, hidden_dims=(16, 8))
    assert model.encoder[0].in_features == 10 + 2    # Encoder: layer_sizes[0] += num_labels
    assert model.decoder[0].in_features == 4 + 2     # Decoder: latent_size + num_labels
    out, mu, logvar = model(torch.rand(3, 10), torch.eye(2)[[0, 1, 0]])
    assert out.shape == (3, 10) and 0.0 <= out.min() and out.max() <= 1.0
    assert mu.shape == logvar.shape == (3, 4)


# ---- yandex-research/rtdl-num-embeddings package/rtdl_num_embeddings.py ----------
def test_ple_bins_and_encoding_match_rtdl():
    from sklearn.tree import DecisionTreeClassifier

    rng = np.random.default_rng(0)
    x = rng.random(2000, dtype=np.float32)
    y = (x + rng.normal(0, 0.1, 2000) > 0.5).astype(int)
    X = x[:, None]
    ple = PiecewiseLinearEncoder(n_bins=8, min_samples_leaf=20).fit(X, y, [0])
    # compute_bins(): [min, max] + the threshold of every non-leaf node, unique and sorted
    tree = DecisionTreeClassifier(max_leaf_nodes=8, min_samples_leaf=20, random_state=0).fit(X.astype(np.float64), y).tree_
    thr = [tree.threshold[i] for i in range(tree.node_count) if tree.children_left[i] != tree.children_right[i]]
    edges = np.unique(np.array([x.min(), x.max()] + thr, dtype=np.float32))
    assert np.allclose(ple.edges[0], edges, atol=1e-6) and ple.out_dim == len(edges) - 1

    # _PiecewiseLinearEncodingImpl.forward(): (x - lo) / width, clamped per bin
    q = rng.random(200, dtype=np.float32)[:, None]
    q = np.clip(q, x.min(), x.max())           # inputs are clipped to the training range by the scaler
    lo, width = edges[:-1], np.diff(edges)
    raw = (q - lo[None]) / width[None]
    oracle = np.concatenate([np.minimum(raw[:, :1], 1.0), np.clip(raw[:, 1:-1], 0.0, 1.0),
                             np.maximum(raw[:, -1:], 0.0)], axis=1)
    assert np.allclose(ple.transform(q), oracle, atol=1e-5)


# ---- omarfoq/knn-per client.py ----------------------------------------------------
def test_knn_kernel_matches_knn_per():
    rng = np.random.default_rng(0)
    d = np.sort(rng.random((20, 8), dtype=np.float32) * 5, axis=1)
    labels = rng.integers(0, 2, (20, 8))
    tau = 1.3
    similarities = np.exp(-d / tau)              # gather_knn_outputs(): exp(-distances / (dim * scale))
    masks = np.stack([labels == c for c in range(2)])
    oracle = ((similarities * masks).sum(axis=2) / similarities.sum(axis=1)).T
    # subtracting the smallest distance only prevents underflow: the ratio is unchanged
    assert np.allclose(knn_proba(d, labels, 8, tau, 2), oracle, atol=1e-5)


# ---- keras-team/keras-io examples/timeseries/timeseries_anomaly_detection.py ------
@pytest.mark.parametrize("dim", [31, 32, 262, 263])
def test_conv1d_autoencoder_reconstructs_the_input_length(dim):
    model = CNN1DAutoencoder(dim, latent_dim=8, channels=(4, 8))
    out, z = model(torch.rand(2, dim))
    assert out.shape == (2, dim) and z.shape == (2, 8)
    assert model.encoder_conv[0].stride == (2,) and model.decoder_conv[0].stride == (2,)


def test_feature_extractor_fusion_keeps_the_input_columns():
    rng = np.random.default_rng(0)
    X = rng.random((400, 12), dtype=np.float32)
    y = (X[:, 0] > 0.5).astype(int)
    fe = CNNFeatureExtractor(12, latent_dim=4, channels=(4, 8), epochs=1, batch_size=64, ple_bins=4,
                             supervised_weight=0.5).fit(X, y, continuous_cols=[0, 1])
    out = fe.transform(X[:10])
    assert np.array_equal(out[:, :12], X[:10]) and out.shape[1] == 12 + fe.ple.out_dim + 4


# ---- statsmodels statsmodels/stats/contingency_tables.py + metric definitions -----
@pytest.mark.parametrize("b,c", [(74, 13), (23, 17), (0, 5), (48, 23)])
def test_exact_mcnemar_matches_statsmodels(b, c):
    from scipy.stats import binomtest
    from statsmodels.stats.contingency_tables import mcnemar

    assert binomtest(min(b, c), b + c, 0.5).pvalue == pytest.approx(
        mcnemar([[100, b], [c, 100]], exact=True).pvalue, rel=1e-9)


def test_holm_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests

    p = [0.01, 0.04, 0.03, 0.2, 1e-5]
    assert np.allclose(holm_adjust(p), multipletests(p, method="holm")[1])


def test_wilson_matches_statsmodels():
    from statsmodels.stats.proportion import proportion_confint

    assert np.allclose(wilson_interval(65, 42209), proportion_confint(65, 42209, method="wilson"))


def test_binary_metrics_definitions():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    p = np.array([0, 0, 0, 1, 1, 1, 1, 1, 0, 0])
    m = evaluate_from_predictions(y, p, np.eye(2)[p])
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (3, 1, 2, 4)
    assert m["far"] == pytest.approx(1 / 4)
    assert m["attack_precision"] == pytest.approx(4 / 5) and m["attack_recall"] == pytest.approx(4 / 6)
    assert m["recall"] == pytest.approx(m["accuracy"])    # why weighted recall alone says nothing
    assert m["errors"] == 3 and m["n"] == 10


def test_diverged_probabilities_do_not_crash_the_evaluation():
    y = np.array([0, 1, 0, 1])
    m = evaluate_from_predictions(y, np.zeros(4, dtype=int), np.full((4, 2), np.nan))
    assert math.isnan(m["auc"]) and math.isnan(m["pr_auc"]) and m["errors"] == 2


def test_mlp_baseline_keeps_the_best_validation_epoch():
    rng = np.random.default_rng(0)
    X = rng.random((600, 6), dtype=np.float32)
    y = (X[:, 0] > 0.5).astype(np.int64)
    mlp = MLPBaseline(2, hidden=32, epochs=40, batch_size=32, lr=0.01, patience=40)
    mlp.fit(X[:400], y[:400], X[400:], y[400:])
    assert 1 <= mlp.best_epoch <= 40 and (mlp.predict(X[400:]) == y[400:]).mean() > 0.9


# ---- BB84: Qiskit/textbook ch-algorithms/quantum-key-distribution + tqsd/QuNetSim --
def test_bb84_without_eve_gives_identical_keys_and_no_errors():
    bb = BB84(seed=1)
    for _ in range(20):
        a, b, qber = bb.generate_key()
        assert a == b and qber == 0.0 and len(a) == 32


def test_bb84_intercept_resend_gives_a_quarter_qber():
    bb = BB84(eavesdropper=True, seed=2)
    runs = [bb.generate_key() for _ in range(200)]
    assert np.mean([r[2] for r in runs]) == pytest.approx(0.25, abs=0.01)
    assert all(a != b for a, b, _ in runs)      # kept bits differ too: the keys disagree
