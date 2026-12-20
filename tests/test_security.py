"""BB84 post-processing, finite-key bound, key accounting and the protected exchange."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from src.config import QKDCfg
from src.security import ciphers
from src.security.finite_key import (
    asymptotic_rate,
    channel_model,
    expected_session,
    h2,
    leakage_budget,
    minimum_pulses,
    secret_key_length,
)
from src.security.postprocessing import (
    P61,
    ChannelAuthenticator,
    KeyStore,
    cascade,
    toeplitz_hash,
    verification_tag,
)
from src.security.qkd import QKDChannel

IDEAL = dict(distance_km=0.0, attenuation_db_km=0.2, detector_efficiency=1.0, dark_count=0.0, misalignment=0.0)
SMALL = {"w": torch.arange(12.0).reshape(3, 4), "n": torch.tensor(7)}


# ---- finite-key bound -----------------------------------------------------------------
def test_bound_matches_the_published_formula():
    n, k, q, leak, es, ec = 10000, 8000, 0.02, 1700, 1e-10, 1e-15
    mu = math.sqrt((n + k) / (n * k) * (k + 1) / k * math.log(4 / es))
    expected = n * (1 - h2(q + mu)) - leak - math.log2(2 / (es ** 2 * ec))
    assert secret_key_length(n, k, q, leak, es, ec) == math.floor(expected) > 0


def test_first_version_block_size_gives_no_provably_secret_bit():
    """1,280 pulses, even lossless and error-free: 320 key bits, 320 check bits, length 0."""
    for q_tol in (0.0, 0.11):
        s = expected_session(1280, 0.5, q_tol, 1.2, 1e-10, 1e-15, **IDEAL)
        assert (s["key_basis_bits"], s["check_bits"], s["secret_bits"]) == (320, 320, 0)


def test_eleven_percent_is_only_the_asymptotic_limit():
    assert asymptotic_rate(0.109) > 0 == asymptotic_rate(0.1101)
    for n in (10 ** 3, 10 ** 5, 10 ** 7):
        assert secret_key_length(n, n, 0.11, leakage_budget(n, 0.11, 1.0)) == 0


def test_minimum_pulses_is_minimal():
    args = (0.5, 0.03, 1.25, 1e-10, 1e-15)
    n = minimum_pulses(512, *args, **IDEAL)
    assert expected_session(n, *args, **IDEAL)["secret_bits"] >= 512
    assert expected_session(int(n * 0.98), *args, **IDEAL)["secret_bits"] < 512


def test_intercept_resend_adds_a_quarter_of_the_intercepted_fraction():
    for f in (0.0, 0.2, 1.0):
        assert channel_model(**IDEAL, eve_fraction=f)["expected_qber"] == pytest.approx(f / 4)


# ---- post-processing ------------------------------------------------------------------------
@pytest.mark.parametrize("qber", [0.0, 0.01, 0.03, 0.08])
def test_cascade_corrects_the_errors_within_the_leakage_budget(qber):
    rng = np.random.default_rng(0)
    n = 8000
    for _ in range(5):
        a = rng.integers(0, 2, n, dtype=np.int8)
        b = a ^ (rng.random(n) < qber).astype(np.int8)
        fixed, leaked, _ = cascade(a, b, max(qber, 1e-3), rng)
        assert np.array_equal(fixed, a)
        if qber:
            assert n * h2(qber) * 0.9 < leaked < 1.3 * n * h2(qber)


def test_verification_detects_a_single_wrong_bit():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 2, 4000, dtype=np.int8)
    for i in rng.integers(0, 4000, 50):
        b = a.copy()
        b[i] ^= 1
        key = int(rng.integers(1, P61))
        assert verification_tag(a, key) != verification_tag(b, key) and verification_tag(a, key) < 2 ** 61


def test_toeplitz_matches_the_explicit_matrix_and_is_linear():
    rng = np.random.default_rng(2)
    n, m = 130, 41
    seed = rng.integers(0, 2, n + m - 1, dtype=np.uint8)
    x, y = rng.integers(0, 2, (2, n), dtype=np.uint8)
    T = np.array([[seed[i - j + n - 1] for j in range(n)] for i in range(m)])
    assert np.array_equal(toeplitz_hash(x, m, seed), T @ x % 2)
    assert np.array_equal(toeplitz_hash(x ^ y, m, seed), toeplitz_hash(x, m, seed) ^ toeplitz_hash(y, m, seed))


def test_channel_authentication_rejects_a_modified_transcript():
    auth = ChannelAuthenticator(bytes(range(16)))
    mask = bytes(16)
    tag = auth.tag(b"bases and parities", mask)
    assert auth.verify(b"bases and parities", mask, tag)
    assert not auth.verify(b"bases and paritieS", mask, tag) and not auth.verify(b"bases and parities", b"\x01" * 16, tag)
    assert ChannelAuthenticator.forgery_bound(200_000) < 1e-26


def test_key_store_never_hands_out_a_bit_twice():
    store = KeyStore(512, np.random.default_rng(3))
    first, second = store.take(256, "encryption"), store.take(256, "authentication")
    assert first != second and store.available == 0 and store.ledger["encryption"] == 256
    with pytest.raises(KeyError):
        store.take(1, "encryption")


# ---- sessions -----------------------------------------------------------------------------------
def test_honest_sessions_agree_on_fresh_keys_and_replenish_the_store():
    ch = QKDChannel(QKDCfg(), num_links=2, seed=1)
    keys = []
    for _ in range(5):
        for link in range(2):
            s = ch.open_session(link)
            assert s.client_key == s.server_key and len(s.client_key) == 32
            keys.append(s.client_key)
    assert len(set(keys)) == 10
    out = ch.summary()
    ledger = out["key_ledger_bits"]
    assert out["keys_agreed"] == 10 and out["secret_bits_per_session"] > 512
    assert ledger["encryption"] == 2560 and ledger["authentication"] == 10 * 256 + 2 * 128
    assert sum(out["bits_left_per_link"]) == (ledger["preshared"] + ledger["produced"] - ledger["encryption"]
                                              - ledger["authentication"])


def test_full_interception_is_always_rejected_and_drains_the_authentication_key():
    ch = QKDChannel(QKDCfg(eavesdropper=True, preshared_bits=128 + 3 * 256), seed=2)
    assert all(ch.open_session() is None for _ in range(5))
    assert ch.summary()["outcomes"] == {"qber_above_tolerance": 3, "authentication_key_exhausted": 2}
    assert ch.summary()["mean_qber"] == pytest.approx(0.255, abs=0.02)


def test_interception_of_a_fifth_of_the_pulses_passes_11_percent_but_not_the_tolerance():
    ch = QKDChannel(QKDCfg(eavesdropper=True, eve_fraction=0.2), seed=3)
    assert ch.open_session() is None
    assert 0.03 < ch.records[0]["qber"] < 0.11 and ch.records[0]["reason"] == "qber_above_tolerance"


def test_only_the_attacked_links_fail():
    ch = QKDChannel(QKDCfg(eavesdropper=True, eve_links=1), num_links=3, seed=4)
    assert [ch.open_session(i) is not None for i in range(3)] == [False, True, True]


def test_too_small_a_block_never_yields_a_key():
    ch = QKDChannel(QKDCfg(pulses=20000), seed=5)
    assert ch.open_session() is None and ch.records[0]["reason"] == "no_secret_key_at_this_block_size"


def test_no_exchange_means_no_qber():
    assert QKDChannel(QKDCfg(), seed=6).summary()["mean_qber"] is None
    ch = QKDChannel(QKDCfg(key_outage=1.0), seed=6)
    assert ch.open_session() is None and ch.summary()["mean_qber"] is None


def test_demo_mode_keeps_the_first_version():
    assert QKDChannel(QKDCfg(mode="demo"), seed=7).open_session() is not None
    eve = QKDChannel(QKDCfg(mode="demo", eavesdropper=True), seed=7)
    assert eve.open_session() is None and eve.records[0]["reason"] == "qber_above_threshold"
    # threshold disabled: nothing reconciles the keys, so the update fails authentication
    careless = QKDChannel(QKDCfg(mode="demo", eavesdropper=True, qber_threshold=1.0), seed=8)
    s = careless.open_session()
    assert careless.receive(s, careless.send(s, SMALL)) is None


# ---- protected exchange --------------------------------------------------------------------------
@pytest.mark.parametrize("cipher", ciphers.CIPHERS)
def test_exchange_is_lossless_and_rejects_tampering_and_replay(cipher):
    ch = QKDChannel(QKDCfg(cipher=cipher), seed=9)
    s = ch.open_session()
    down, up = ch.send(s, SMALL, "down"), ch.send(s, SMALL, "up")
    assert down["ct"] != up["ct"] and "key" not in up
    tampered = dict(up, ct=bytes([up["ct"][0] ^ 1]) + up["ct"][1:])
    assert ch.receive(s, tampered) is None
    for payload in (down, up):
        out = ch.receive(s, payload)
        assert all(torch.equal(out[k], SMALL[k]) for k in SMALL)
        assert ch.receive(s, payload) is None       # replay
    with pytest.raises(RuntimeError):
        ch.send(s, SMALL, "up")                      # a key protects one message per direction


def test_keystream_matches_sha256_counter_mode():
    import hashlib

    key = bytes(32)
    assert ciphers.keystream(key, 70) == b"".join(
        hashlib.sha256(key + i.to_bytes(8, "big")).digest() for i in range(3))[:70]
