"""QKD tables that need no model training (seconds):

    qkd_finite_key.csv     secret bits per session against the block size and the tolerated error rate
    qkd_minimum_block.csv  pulses needed for 512 secret bits, by distance and tolerated error rate
    qkd_detection.csv      simulated sessions under partial interception: old rule vs. finite-key session
    qkd_sessions.csv       simulated sessions at several distances: key rate, public traffic, store balance

512 bits = one 256-bit session key + the 256 bits spent on authenticating the session.

Run from the project root:
    python -m experiments.qkd_analysis
"""
from __future__ import annotations

import dataclasses
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import pandas as pd

from src.config import load_config
from src.security.finite_key import asymptotic_rate, expected_session, minimum_pulses
from src.security.postprocessing import ChannelAuthenticator
from src.security.qkd import QKDChannel

IDEAL = dict(distance_km=0.0, attenuation_db_km=0.0, detector_efficiency=1.0, dark_count=0.0, misalignment=0.0)
TARGET = 512
SESSIONS = 200


def main(config_path: str = os.path.join(_ROOT, "config.yaml"), out: str = None) -> None:
    q = load_config(config_path).qkd
    out = out or os.path.join(_ROOT, "results_r1", "tables")
    os.makedirs(out, exist_ok=True)
    sec = dict(key_basis_prob=q.key_basis_prob, ec_efficiency=q.ec_efficiency, eps_sec=q.eps_sec, eps_cor=q.eps_cor)

    # expected key length against the number of DETECTED pulses (lossless, error-free channel)
    rows = []
    for pulses in [1280, 2560, 5000, 10000, 20000, 30000, 50000, 100000, 300000, 1000000, 10000000]:
        for tol in (0.0, 0.01, 0.03, 0.05, 0.08, 0.11):
            s = expected_session(pulses, q_tol=tol, **sec, **IDEAL)
            rows.append({"detected_pulses": pulses, "qber_tolerance": tol, "key_basis_bits": s["key_basis_bits"],
                         "check_bits": s["check_bits"], "mu": s["mu"], "secret_bits": s["secret_bits"],
                         "secret_fraction": s["secret_bits"] / max(s["key_basis_bits"], 1),
                         "asymptotic_fraction": asymptotic_rate(tol)})
    pd.DataFrame(rows).to_csv(os.path.join(out, "qkd_finite_key.csv"), index=False)

    rows = []
    for km in (0, 10, 20, 50, 100):
        for tol in (0.02, 0.03, 0.05):
            link = dict(distance_km=float(km), attenuation_db_km=q.attenuation_db_km,
                        detector_efficiency=q.detector_efficiency, dark_count=q.dark_count, misalignment=q.misalignment)
            n = minimum_pulses(TARGET, q_tol=tol, **sec, **link)
            s = expected_session(n, q_tol=tol, **sec, **link)
            rows.append({"distance_km": km, "qber_tolerance": tol, "expected_qber": s["expected_qber"],
                         "detection_probability": s["detection_probability"], "pulses_for_512_bits": n,
                         "key_basis_bits": s["key_basis_bits"], "time_at_pulse_rate_s": n / q.pulse_rate_hz})
    pd.DataFrame(rows).to_csv(os.path.join(out, "qkd_minimum_block.csv"), index=False)

    rows = []
    for f in (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0):
        row = {"intercepted_fraction": f}
        for mode in ("demo", "finite_key"):
            cfg = dataclasses.replace(q, mode=mode, eavesdropper=f > 0, eve_fraction=f, preshared_bits=10 ** 6)
            ch = QKDChannel(cfg, 1, seed=1)
            if mode == "demo" and f > 0:        # the first version only knew full interception
                ch.links[0].eve_fraction = f
                _partial_demo(ch.links[0], f)
            accepted = [ch.open_session() for _ in range(SESSIONS)]
            keys = [s for s in accepted if s is not None]
            row[f"{mode}_mean_qber"] = ch.summary()["mean_qber"]
            row[f"{mode}_sessions_accepted_pct"] = 100.0 * len(keys) / SESSIONS
            row[f"{mode}_accepted_with_unequal_keys_pct"] = (
                100.0 * sum(s.client_key != s.server_key for s in keys) / SESSIONS)
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out, "qkd_detection.csv"), index=False)

    rows = []
    for km in (0, 10, 20, 50, 80):
        ch = QKDChannel(dataclasses.replace(q, distance_km=float(km), preshared_bits=10 ** 6), 1, seed=2)
        for _ in range(50):
            ch.open_session()
        s, e = ch.summary(), ch.links[0]
        rows.append({"distance_km": km, "pulses": q.pulses, "expected_qber": e.channel["expected_qber"],
                     "measured_qber": s["mean_qber"], "key_basis_bits": e.n, "check_bits": e.k,
                     "leakage_budget_bits": e.budget, "mean_leaked_bits": s["mean_leaked_bits"],
                     "secret_bits_per_session": e.length, "keys_agreed_of_50": s["keys_agreed"],
                     "net_bits_per_session": e.length - TARGET if s["keys_agreed"] else -256,
                     "secret_key_rate_bit_s": e.length / (q.pulses / q.pulse_rate_hz),
                     "public_bytes_per_session": s["mean_public_bytes"],
                     "processing_s_per_session": s["mean_processing_s"],
                     "tag_forgery_bound": ChannelAuthenticator.forgery_bound(int(s["mean_public_bytes"]))})
    pd.DataFrame(rows).to_csv(os.path.join(out, "qkd_sessions.csv"), index=False)
    for name in ("qkd_minimum_block", "qkd_detection", "qkd_sessions"):
        print(f"\n{name}\n" + pd.read_csv(os.path.join(out, name + ".csv")).to_string(index=False))


def _partial_demo(link, fraction: float) -> None:
    """The first version under interception of a fraction of the pulses: same sizes, same rule."""
    rng = link.rng

    def generate_key():
        import hashlib

        raw = int(link.key_length / 0.5 / (1 - link.sample_fraction)) + 256
        m = int(rng.binomial(raw, 0.5))
        a = rng.integers(0, 2, m)
        b = np.where((rng.random(m) < fraction) & (rng.random(m) < 0.5), rng.integers(0, 2, m), a)
        n = int(link.sample_fraction * m)
        digest = [hashlib.sha256("".join(map(str, v[n:].tolist())).encode()).digest() for v in (a, b)]
        return digest[0], digest[1], float(np.mean(a[:n] != b[:n]))

    link.generate_key = generate_key


if __name__ == "__main__":
    main()
