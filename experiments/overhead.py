"""Measured cost of protecting the model exchange, compared with standard alternatives.

    overhead_message.csv     one model message: encryption, tag, verification and decryption times
    overhead_key.csv         agreement of one 256-bit key: simulated BB84, X25519, ML-KEM-768
    overhead_round.csv       one federated round: training, broadcast, upload, aggregation
    overhead_inference.csv   size of the detector and latency per flow

Times are medians on the machine that runs the script (its CPU is recorded) with one thread;
run it on an idle machine. The quantum transmission time is NOT measured: it is the number of
pulses divided by the assumed pulse rate of the configuration.

Run from the project root:
    python -m experiments.overhead
"""
from __future__ import annotations

import copy
import io
import os
import platform
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import hashlib
import hmac

import numpy as np
import pandas as pd
import torch

from experiments.study import configure
from src.config import load_config
from src.data.prepare import client_partition, prepare_data
from src.federated.client import local_train
from src.data.dataset import make_loader
from src.federated.server import fedavg
from src.federated.trainer import build_memory
from src.pipeline import build_model_fn
from src.security import ciphers
from src.security.qkd import QKDChannel

REPEATS = 15


def _median_ms(fn, repeats: int = REPEATS) -> float:
    fn()
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return 1e3 * float(np.median(times))


def cpu_name() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            return next(line.split(":", 1)[1].strip() for line in fh if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def message_costs(payload: bytes) -> pd.DataFrame:
    from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

    key, rows = os.urandom(32), []
    for name in ciphers.CIPHERS:
        ct, tag = ciphers.seal(name, key, payload, "up")
        row = {"protection": {"sha256-ctr": "SHA-256 keystream + HMAC-SHA256 (paper)",
                              "aes-256-gcm": "AES-256-GCM (standard)"}[name],
               "message_bytes": len(payload), "expansion_bytes": len(ct) + len(tag) - len(payload),
               "seal_ms": _median_ms(lambda: ciphers.seal(name, key, payload, "up")),
               "open_ms": _median_ms(lambda: ciphers.unseal(name, key, ct, tag, "up"))}
        if name == "sha256-ctr":
            row["encryption_only_ms"] = _median_ms(lambda: ciphers.xor(payload, key))
            row["tag_only_ms"] = _median_ms(lambda: hmac.new(key, ct, hashlib.sha256).digest())
        rows.append(row)
    aead, nonce = ChaCha20Poly1305(key), bytes(12)
    sealed = aead.encrypt(nonce, payload, None)
    rows.append({"protection": "ChaCha20-Poly1305 (standard)", "message_bytes": len(payload), "expansion_bytes": 16,
                 "seal_ms": _median_ms(lambda: aead.encrypt(nonce, payload, None)),
                 "open_ms": _median_ms(lambda: aead.decrypt(nonce, sealed, None))})
    return pd.DataFrame(rows)


def key_costs(qkd_cfg) -> pd.DataFrame:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    def kdf(secret: bytes) -> bytes:
        return HKDF(hashes.SHA256(), 32, None, b"fl-session").derive(secret)

    def x25519():
        a, b = X25519PrivateKey.generate(), X25519PrivateKey.generate()
        assert kdf(a.exchange(b.public_key())) == kdf(b.exchange(a.public_key()))

    ch = QKDChannel(qkd_cfg, 1, seed=0)
    bb84_ms = _median_ms(ch.open_session, 25)
    s = ch.summary()
    rows = [{"key_agreement": "BB84 with finite-key post-processing (simulated)", "computation_ms": bb84_ms,
             "quantum_transmission_ms_assumed": 1e3 * s["quantum_time_s_per_session"],
             "public_bytes": s["mean_public_bytes"], "preshared_secret_needed": True,
             "key_secrecy_rests_on": "quantum mechanics, ideal single-photon devices, authenticated channel"},
            {"key_agreement": "X25519 + HKDF", "computation_ms": _median_ms(x25519, 50),
             "quantum_transmission_ms_assumed": 0.0, "public_bytes": 64, "preshared_secret_needed": False,
             "key_secrecy_rests_on": "elliptic-curve Diffie-Hellman (broken by a large quantum computer)"}]
    try:
        from cryptography.hazmat.primitives.asymmetric.mlkem import MLKEM768PrivateKey

        sk = MLKEM768PrivateKey.generate()
        _, ct = sk.public_key().encapsulate()
        size = len(sk.public_key().public_bytes_raw()) + max(len(ct), len(_))

        def kem():
            k = MLKEM768PrivateKey.generate()
            x, y = k.public_key().encapsulate()
            secret, c = (x, y) if len(x) == 32 else (y, x)
            assert k.decapsulate(c) == secret

        rows.append({"key_agreement": "ML-KEM-768 (FIPS 203)", "computation_ms": _median_ms(kem, 50),
                     "quantum_transmission_ms_assumed": 0.0, "public_bytes": size, "preshared_secret_needed": False,
                     "key_secrecy_rests_on": "module lattices (believed to resist quantum computers)"})
    except Exception as exc:      # library without ML-KEM
        print(f"ML-KEM-768 not measured: {exc}")
    return pd.DataFrame(rows)


def main(config_path: str = os.path.join(_ROOT, "config.yaml"), out: str = None, protocol: str = "exact") -> None:
    torch.set_num_threads(1)
    out = out or os.path.join(_ROOT, "results_r1", "tables")
    os.makedirs(out, exist_ok=True)
    cfg = configure(load_config(config_path), protocol, "proposed", 42)
    cfg.qkd.enabled = True
    d = prepare_data(cfg)
    parts = client_partition(cfg, d)
    fn = build_model_fn(cfg, d.X_tr.shape[1], d.num_classes, d.num_aux)
    model = fn()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    buf = io.BytesIO()
    torch.save(state, buf)
    payload = buf.getvalue()

    msg = message_costs(payload)
    key = key_costs(cfg.qkd)
    n = cfg.federated.num_clients

    p = parts[0]
    loader = make_loader(d.X_tr[p], d.y_tr[p], cfg.federated.batch_size, y_aux=d.y_aux_tr[p])
    t = time.perf_counter()
    local_train(copy.deepcopy(model), loader, cfg.federated.local_epochs, cfg.federated.lr, "cpu",
                aux_weight=cfg.diffusion.aux_weight)
    train_ms = 1e3 * (time.perf_counter() - t)

    def serialise():
        torch.save(state, io.BytesIO())

    agg_ms = _median_ms(lambda: fedavg([state] * n, [len(q) for q in parts]))
    rows = []
    for protection in msg["protection"]:
        m = msg.set_index("protection").loc[protection]
        for kind in key["key_agreement"]:
            k = key.set_index("key_agreement").loc[kind]
            crypto = 2 * n * (m["seal_ms"] + m["open_ms"])
            agree = n * k["computation_ms"]
            rows.append({
                "key_agreement": kind, "protection": protection, "clients": n,
                "downlink_bytes": n * (len(payload) + int(m["expansion_bytes"])),
                "uplink_bytes": n * (len(payload) + int(m["expansion_bytes"])),
                "key_agreement_public_bytes": int(n * k["public_bytes"]),
                "local_training_ms_all_clients": n * train_ms, "serialisation_ms": 2 * n * _median_ms(serialise, 5),
                "encryption_and_authentication_ms": crypto, "key_agreement_computation_ms": agree,
                "key_agreement_quantum_ms_assumed": n * k["quantum_transmission_ms_assumed"],
                "aggregation_ms": agg_ms, "protection_vs_training_pct": 100.0 * (crypto + agree) / (n * train_ms)})
    rounds = pd.DataFrame(rows)

    model.eval()
    x1, xb = torch.tensor(d.X_te[:1]), torch.tensor(d.X_te[:1024])
    memory = build_memory(model, d.X_tr, d.y_tr, parts, d.real_mask_tr, "cpu")
    memory.lam = 0.3
    with torch.no_grad():
        inf = pd.DataFrame([
            {"detector": "classifier", "parameters": sum(q.numel() for q in model.parameters()),
             "stored_bytes": len(payload), "latency_one_flow_ms": _median_ms(lambda: model(x1), 200),
             "per_flow_in_batch_of_1024_ms": _median_ms(lambda: model(xb)) / 1024},
            {"detector": "classifier + local kNN memory", "parameters": sum(q.numel() for q in model.parameters()),
             "stored_bytes": len(payload) + sum(m.H.numel() * 4 + m.y.numel() * 8 for m in memory.memories) // n,
             "latency_one_flow_ms": _median_ms(lambda: memory.predict_proba(d.X_te[:1]), 50),
             "per_flow_in_batch_of_1024_ms": _median_ms(lambda: memory.predict_proba(d.X_te[:1024])) / 1024}])
    ex, x_raw = d.extractor, d.X_te[:1024, : d.raw_dim]
    inf["feature_extraction_per_flow_ms"] = _median_ms(lambda: ex.transform(x_raw)) / 1024

    for name, df in (("message", msg), ("key", key), ("round", rounds), ("inference", inf)):
        df["machine"] = f"{cpu_name()}, 1 thread"
        df.to_csv(os.path.join(out, f"overhead_{name}.csv"), index=False)
        print(f"\noverhead_{name}\n" + df.drop(columns="machine").T.to_string())


if __name__ == "__main__":
    main()
