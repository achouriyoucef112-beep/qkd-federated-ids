"""Finite-key length of BB84 (single-photon source).

Tomamichel, Lim, Gisin & Renner, "Tight finite-key analysis for quantum
cryptography", Nature Communications 3, 634 (2012), arXiv:1103.4130:

    l <= n (q - h(Q_tol + mu)) - leak_EC - log2( 2 / (eps_sec^2 eps_cor) )
    mu = sqrt( (n + k)/(n k) * (k + 1)/k * ln(4 / eps_sec) )

n raw key bits (key basis), k disclosed bits (check basis), q = 1 for ideal BB84
states, Q_tol the error rate above which the session aborts. Everything is fixed
BEFORE the session: the observed error rate only decides between "key of length l"
and "abort".

What this does not cover: multi-photon pulses (a laser source needs decoy states),
detector side channels, and any hardware. The numbers describe the simulated protocol.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

VERIFY_BITS = 61        # length of the key-verification tag (see postprocessing.verification_tag)


def h2(p: float) -> float:
    """Binary entropy, equal to 1 above 1/2 (more errors never give more key)."""
    if p <= 0.0:
        return 0.0
    if p >= 0.5:
        return 1.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


def statistical_deviation(n: int, k: int, eps_sec: float) -> float:
    return math.sqrt((n + k) / (n * k) * (k + 1) / k * math.log(4.0 / eps_sec))


def secret_key_length(n: int, k: int, q_tol: float, leak_ec: float, eps_sec: float = 1e-10,
                      eps_cor: float = 1e-15) -> int:
    """Secret bits that can be extracted from one session (0 = nothing can be proved secret)."""
    if n <= 0 or k <= 0:
        return 0
    mu = statistical_deviation(n, k, eps_sec)
    length = n * (1.0 - h2(q_tol + mu)) - leak_ec - math.log2(2.0 / (eps_sec ** 2 * eps_cor))
    return max(0, int(math.floor(length)))


def leakage_budget(n: int, q_tol: float, efficiency: float) -> int:
    """Bits reserved for reconciliation (efficiency * n * h(Q_tol)) and for the verification tag."""
    return int(math.ceil(efficiency * n * h2(q_tol))) + VERIFY_BITS


def asymptotic_rate(qber: float) -> float:
    """Secret fraction for infinitely long keys, 1 - 2 h(Q): zero at Q = 11.0 %."""
    return max(0.0, 1.0 - 2.0 * h2(qber))


def channel_model(distance_km: float, attenuation_db_km: float, detector_efficiency: float, dark_count: float,
                  misalignment: float, eve_fraction: float = 0.0) -> Dict[str, float]:
    """Expected detection probability per pulse and error rate of the sifted bits.

    Intercept-resend on a fraction f of the pulses adds an error rate of f / 4.
    """
    eta = 10.0 ** (-attenuation_db_km * distance_km / 10.0) * detector_efficiency
    gain = eta + (1.0 - eta) * dark_count
    e_signal = misalignment * (1.0 - eve_fraction / 2.0) + eve_fraction / 4.0
    qber = (eta * e_signal + (1.0 - eta) * dark_count * 0.5) / gain
    return {"transmittance": eta, "detection_probability": gain, "expected_qber": qber}


def expected_session(pulses: int, key_basis_prob: float, q_tol: float, ec_efficiency: float, eps_sec: float,
                     eps_cor: float, **channel) -> Dict[str, float]:
    """Expected block sizes and key length of a session, without simulating it."""
    ch = channel_model(**channel)
    n = int(pulses * ch["detection_probability"] * key_basis_prob ** 2)
    k = int(pulses * ch["detection_probability"] * (1.0 - key_basis_prob) ** 2)
    leak = leakage_budget(n, q_tol, ec_efficiency) if n else 0
    return {**ch, "key_basis_bits": n, "check_bits": k,
            "mu": statistical_deviation(n, k, eps_sec) if n and k else float("inf"), "leakage_budget": leak,
            "secret_bits": secret_key_length(n, k, q_tol, leak, eps_sec, eps_cor)}


def minimum_pulses(target_bits: int, key_basis_prob: float, q_tol: float, ec_efficiency: float, eps_sec: float,
                   eps_cor: float, limit: float = 1e13, **channel) -> Optional[int]:
    """Smallest number of pulses whose expected session yields ``target_bits`` (None = impossible)."""
    def enough(p: float) -> bool:
        return expected_session(int(p), key_basis_prob, q_tol, ec_efficiency, eps_sec, eps_cor,
                                **channel)["secret_bits"] >= target_bits
    hi = 1024.0
    while not enough(hi):
        hi *= 2.0
        if hi > limit:
            return None
    lo = hi / 2.0
    while hi - lo > max(1.0, 1e-4 * hi):
        mid = (lo + hi) / 2.0
        lo, hi = (lo, mid) if enough(mid) else (mid, hi)
    return int(math.ceil(hi))
