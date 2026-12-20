"""Key agreement and protection of the model exchange between the clients and the server.

``mode: finite_key`` (default) simulates a complete BB84 session per client and round:

  1. quantum phase over a lossy, noisy fibre (loss, dark counts, misalignment, and an
     optional intercept-resend attack on a fraction of the pulses);
  2. sifting down to fixed quotas: n key-basis bits, k check-basis bits (all disclosed);
  3. parameter estimation: abort if the error rate of the check bits exceeds Q_tol;
  4. reconciliation with Cascade, abort if it leaks more than the reserved budget;
  5. key verification with a 61-bit universal hash;
  6. privacy amplification (Toeplitz hashing) down to the finite-key length;
  7. authentication of both public transcripts with Wegman-Carter tags, paid from the
     secret bits the two parties already share.

The secret bits feed a key store, which pays 256 bits for the session key and 256 bits for the
tags of the session. ``mode: demo`` is the first version (see ``BB84``).

The session key then protects the global model sent to the client and the update sent back
(``ciphers.py``). What this gives, and what it does not:

  * The finite-key bound concerns the secrecy of the KEY against an eavesdropper on the
    channel. The protection of the updates is that of the cipher: computational.
  * The channel protects the model in transit only. A client with a valid key can still
    send a poisoned update, and the server sees every update in clear.
  * An attacker who can disturb the quantum channel can always block the key
    agreement: QKD detects eavesdropping, it does not guarantee availability.
  * Everything here is a simulation with an ideal single-photon source.
"""
from __future__ import annotations

import hashlib
import io
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.security import ciphers
from src.security.finite_key import VERIFY_BITS, channel_model, leakage_budget, secret_key_length
from src.security.postprocessing import (
    P61,
    ChannelAuthenticator,
    KeyStore,
    cascade,
    toeplitz_hash,
    verification_tag,
)

SESSION_KEY_BITS = 256


class BB84:
    """First version of the simulation (``mode: demo``): about 1,280 noiseless pulses, no loss, no
    reconciliation, and SHA-256 of the undisclosed bits as the key.

    Expected sizes: 1,280 pulses -> 640 sifted -> 320 disclosed + 320 undisclosed bits. Hashing
    320 bits to 256 is not privacy amplification with a security proof: for this block size the
    finite-key bound gives 0 secret bits (experiments/qkd_analysis.py). This mode only
    demonstrates how updates are rejected.
    """

    def __init__(
        self,
        key_length: int = 256,
        qber_threshold: float = 0.11,
        eavesdropper: bool = False,
        sample_fraction: float = 0.5,
        seed: Optional[int] = None,
    ) -> None:
        self.key_length = key_length
        self.qber_threshold = qber_threshold
        self.eavesdropper = eavesdropper
        self.sample_fraction = sample_fraction
        self.rng = np.random.default_rng(seed)

    def generate_key(self) -> Tuple[Optional[bytes], Optional[bytes], float]:
        """Run one BB84 exchange. Returns (Alice's key, Bob's key, estimated QBER).

        Keys are 32 bytes, or None when too few bits survive sifting. They are
        equal unless the channel flipped a kept bit (Eve): nothing reconciles them.
        """
        rng = self.rng
        # Oversample raw qubits so the sifted-and-sampled key has enough bits.
        raw = int(self.key_length / 0.5 / max(1e-6, (1 - self.sample_fraction))) + 256

        alice_bits = rng.integers(0, 2, raw)
        alice_bases = rng.integers(0, 2, raw)
        bob_bases = rng.integers(0, 2, raw)

        if self.eavesdropper:
            # Intercept-resend attack: Eve measures in random bases and resends.
            eve_bases = rng.integers(0, 2, raw)
            intercepted = np.where(eve_bases == alice_bases, alice_bits, rng.integers(0, 2, raw))
            bob_bits = np.where(bob_bases == eve_bases, intercepted, rng.integers(0, 2, raw))
        else:
            bob_bits = np.where(bob_bases == alice_bases, alice_bits, rng.integers(0, 2, raw))

        # Sifting: keep positions where bases match.
        match = alice_bases == bob_bases
        sifted_a = alice_bits[match]
        sifted_b = bob_bits[match]
        m = int(len(sifted_a))
        if m < 16:
            return None, None, 1.0

        # QBER estimation on a disclosed random sample; the rest becomes the key.
        n_sample = max(1, int(self.sample_fraction * m))
        perm = rng.permutation(m)
        s_idx, k_idx = perm[:n_sample], perm[n_sample:]
        qber = float(np.mean(sifted_a[s_idx] != sifted_b[s_idx])) if len(s_idx) else 0.0
        if len(k_idx) == 0:
            return None, None, qber

        # When no eavesdropper is present, sifted_a == sifted_b on key positions,
        # so both parties derive an identical key.
        def derive(bits: np.ndarray) -> bytes:
            bitstring = "".join(map(str, bits.tolist()))
            return hashlib.sha256(bitstring.encode("ascii")).digest()  # 32-byte symmetric key

        return derive(sifted_a[k_idx]), derive(sifted_b[k_idx]), qber


@dataclass
class Session:
    """One agreed key per client and round. Each direction can be used once."""
    link: int
    client_key: bytes
    server_key: bytes
    used: set = field(default_factory=set)


class FiniteKeyBB84:
    """Simulated BB84 sessions of one link, with its key store."""

    def __init__(self, cfg, seed: int, attacked: bool) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.eve_fraction = cfg.eve_fraction if attacked else 0.0
        self.channel = channel_model(cfg.distance_km, cfg.attenuation_db_km, cfg.detector_efficiency,
                                     cfg.dark_count, cfg.misalignment, self.eve_fraction)
        # The quotas and the key length are fixed before any session, from the honest channel.
        honest = channel_model(cfg.distance_km, cfg.attenuation_db_km, cfg.detector_efficiency, cfg.dark_count,
                               cfg.misalignment)["detection_probability"] * cfg.pulses
        self.n = self._quota(honest * cfg.key_basis_prob ** 2)
        self.k = self._quota(honest * (1.0 - cfg.key_basis_prob) ** 2)
        self.budget = leakage_budget(self.n, cfg.qber_tolerance, cfg.ec_efficiency) if self.n else 0
        self.length = secret_key_length(self.n, self.k, cfg.qber_tolerance, self.budget, cfg.eps_sec, cfg.eps_cor)
        if self.n and (self.n / 56 + 2) / P61 > cfg.eps_cor:
            raise ValueError("The verification tag is too short for this block size and eps_cor")
        self.store = KeyStore(cfg.preshared_bits, self.rng)
        r = self.store.take(128, "authentication") if cfg.preshared_bits >= 128 else bytes(16)
        self.auth = ChannelAuthenticator(r)

    @staticmethod
    def _quota(mean: float) -> int:
        return max(0, int(mean - 5.0 * np.sqrt(mean)))      # missed with negligible probability

    def _sifted(self, count: int) -> Tuple[np.ndarray, np.ndarray]:
        """``count`` positions where the bases match: Alice's and Bob's bits."""
        rng, ch, f = self.rng, self.channel, self.eve_fraction
        alice = rng.integers(0, 2, count, dtype=np.int8)
        eta = ch["transmittance"]
        dark = rng.random(count) < (1.0 - eta) * self.cfg.dark_count / ch["detection_probability"]
        wrong_basis = (rng.random(count) < f) & (rng.random(count) < 0.5)
        p_flip = np.where(dark | wrong_basis, 0.5, self.cfg.misalignment)
        return alice, alice ^ (rng.random(count) < p_flip).astype(np.int8)

    def run(self) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """Returns (secret bits or None, record of the session)."""
        cfg, rng = self.cfg, self.rng
        t0 = time.perf_counter()
        rec: Dict[str, Any] = {"qber": None, "reason": "", "leaked_bits": 0, "public_bytes": 0, "secret_bits": 0,
                               "pulses": cfg.pulses}

        def done(reason: str, bits: Optional[np.ndarray] = None):
            rec["reason"] = reason
            rec["secret_bits"] = 0 if bits is None else len(bits)
            rec["processing_s"] = time.perf_counter() - t0
            return bits, rec

        try:    # the tags are owed even when the session aborts
            masks = [self.store.take(ChannelAuthenticator.BITS_PER_TAG, "authentication") for _ in range(2)]
        except KeyError:
            rec["pulses"] = 0
            return done("authentication_key_exhausted")

        detected = int(rng.binomial(cfg.pulses, self.channel["detection_probability"]))
        p = cfg.key_basis_prob
        n_key, n_check, _ = rng.multinomial(detected, [p * p, (1 - p) ** 2, 2 * p * (1 - p)])
        # public discussion: Bob's detected positions and bases, Alice's bases
        bob_says = [rng.integers(0, 2 ** 32, detected, dtype=np.uint32).tobytes(), rng.bytes(-(-detected // 8))]
        alice_says = [rng.bytes(-(-detected // 8))]

        def authenticated(reason: str, bits: Optional[np.ndarray] = None):
            a, b = b"".join(alice_says), b"".join(bob_says)
            rec["public_bytes"] = len(a) + len(b) + 32
            ok = all(self.auth.verify(t, m, self.auth.tag(t, m)) for t, m in ((a, masks[0]), (b, masks[1])))
            return done(reason if ok else "authentication_failed", bits if ok else None)

        if self.length <= 0:
            return authenticated("no_secret_key_at_this_block_size")
        if n_key < self.n or n_check < self.k:
            return authenticated("too_few_detections")
        check_a, check_b = self._sifted(self.k)
        qber = float(np.mean(check_a != check_b))
        rec["qber"] = qber
        bob_says.append(np.packbits(check_b).tobytes())
        if qber > cfg.qber_tolerance:
            return authenticated("qber_above_tolerance")

        key_a, key_b = self._sifted(self.n)
        rec["key_basis_qber"] = float(np.mean(key_a != key_b))      # known to the simulation only
        fixed, leaked, messages = cascade(key_a, key_b, max(qber, 1e-3), rng)
        rec["leaked_bits"], rec["cascade_messages"] = leaked + VERIFY_BITS, messages
        alice_says.append(bytes(-(-leaked // 8)))
        bob_says.append(bytes(-(-leaked // 8)))
        if leaked + VERIFY_BITS > self.budget:
            return authenticated("leakage_above_budget")
        tag_key = int(rng.integers(1, P61))
        alice_says.append(tag_key.to_bytes(8, "big") + verification_tag(key_a, tag_key).to_bytes(8, "big"))
        if verification_tag(key_a, tag_key) != verification_tag(fixed, tag_key):
            return authenticated("verification_failed")
        seed = rng.integers(0, 2, self.n + self.length - 1, dtype=np.uint8)
        alice_says.append(np.packbits(seed).tobytes())
        secret_a, secret_b = toeplitz_hash(key_a, self.length, seed), toeplitz_hash(fixed, self.length, seed)
        if not np.array_equal(secret_a, secret_b):      # probability <= eps_cor
            return authenticated("undetected_error")
        return authenticated("key", secret_a)


class QKDChannel:
    """Key agreement and protected exchange for every client link of one federation."""

    def __init__(self, cfg, num_links: int = 1, seed: Optional[int] = None) -> None:
        if cfg.mode not in ("finite_key", "demo"):
            raise ValueError(f"Unknown qkd.mode: {cfg.mode!r} (finite_key | demo)")
        if cfg.cipher not in ciphers.CIPHERS:
            raise ValueError(f"Unknown qkd.cipher: {cfg.cipher!r} {ciphers.CIPHERS}")
        self.cfg = cfg
        self.rng = np.random.default_rng(None if seed is None else [seed, 1])
        attacked = num_links if cfg.eve_links < 0 else cfg.eve_links
        self.links: List[Any] = []
        for i in range(num_links):
            eve = bool(cfg.eavesdropper) and i < attacked
            link_seed = None if seed is None else int(np.random.SeedSequence([seed, 2, i]).generate_state(1)[0])
            self.links.append(
                FiniteKeyBB84(cfg, link_seed, eve) if cfg.mode == "finite_key"
                else BB84(cfg.key_length, cfg.qber_threshold, eve, seed=link_seed))
        self.records: List[Dict[str, Any]] = []
        self.traffic: Counter = Counter()

    # --- key agreement ------------------------------------------------------------
    def open_session(self, link: int = 0) -> Optional[Session]:
        """Agree on one 256-bit key, or return None when the link gives no usable key."""
        for attempt in range(1, max(1, self.cfg.max_attempts) + 1):
            session, rec = self._attempt(link)
            self.records.append({"link": link, "attempt": attempt, **rec})
            if session is not None:
                return session
        return None

    def _attempt(self, link: int) -> Tuple[Optional[Session], Dict[str, Any]]:
        if self.cfg.key_outage > 0 and self.rng.random() < self.cfg.key_outage:
            return None, {"qber": None, "reason": "key_outage", "secret_bits": 0, "pulses": 0}
        if self.cfg.mode == "demo":
            a, b, qber = self.links[link].generate_key()
            ok = a is not None and qber <= self.cfg.qber_threshold
            return (Session(link, a, b) if ok else None), {
                "qber": qber, "reason": "key" if ok else "qber_above_threshold", "secret_bits": 0}
        engine = self.links[link]
        bits, rec = engine.run()
        if bits is None:
            return None, rec
        engine.store.add(bits)
        try:
            key = engine.store.take(SESSION_KEY_BITS, "encryption")
        except KeyError:
            return None, {**rec, "reason": "key_store_exhausted"}
        return Session(link, key, key), rec

    # --- protected exchange -----------------------------------------------------------
    def send(self, session: Session, state_dict: Dict[str, Any], direction: str = "up") -> Dict[str, Any]:
        """Encrypt and authenticate a model. ``up`` = client to server, ``down`` = server to client."""
        import torch

        if direction not in ("up", "down"):
            raise ValueError(direction)
        if ("send", direction) in session.used:
            raise RuntimeError("A session key protects one message per direction")
        session.used.add(("send", direction))
        buffer = io.BytesIO()
        torch.save(state_dict, buffer)
        key = session.client_key if direction == "up" else session.server_key
        ct, tag = ciphers.seal(self.cfg.cipher, key, buffer.getvalue(), direction)
        self.traffic[direction + "_bytes"] += len(ct) + len(tag)
        self.traffic[direction + "_messages"] += 1
        return {"ct": ct, "tag": tag, "direction": direction, "bytes": len(ct)}

    def receive(self, session: Session, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """The model, or None when the tag is wrong or the session was already used."""
        import torch

        direction = payload["direction"]
        if ("receive", direction) in session.used:      # replay
            return None
        key = session.server_key if direction == "up" else session.client_key
        data = ciphers.unseal(self.cfg.cipher, key, payload["ct"], payload["tag"], direction)
        if data is None:
            return None
        session.used.add(("receive", direction))
        return torch.load(io.BytesIO(data), weights_only=True)

    # --- reporting ------------------------------------------------------------------------
    def summary(self) -> Dict[str, Any]:
        """Totals over all links. Error rates are None (not 0) when nothing was measured."""
        qbers = [r["qber"] for r in self.records if r["qber"] is not None]
        out: Dict[str, Any] = {
            "mode": self.cfg.mode, "cipher": self.cfg.cipher, "exchanges": len(self.records),
            "keys_agreed": sum(r["reason"] == "key" for r in self.records),
            "outcomes": dict(Counter(r["reason"] for r in self.records)),
            "mean_qber": float(np.mean(qbers)) if qbers else None,
            "max_qber": float(np.max(qbers)) if qbers else None,
            "traffic": dict(self.traffic),
        }
        if self.cfg.mode == "finite_key":
            runs = [r for r in self.records if r.get("pulses")]
            ledger = Counter()
            for engine in self.links:
                ledger.update(engine.store.ledger)
            out.update({
                "key_bits_n": self.links[0].n, "check_bits_k": self.links[0].k,
                "secret_bits_per_session": self.links[0].length,
                "leakage_budget_bits": self.links[0].budget,
                "mean_leaked_bits": float(np.mean([r["leaked_bits"] for r in runs])) if runs else None,
                "mean_public_bytes": float(np.mean([r["public_bytes"] for r in runs])) if runs else None,
                "mean_processing_s": float(np.mean([r["processing_s"] for r in runs])) if runs else None,
                "quantum_time_s_per_session": self.cfg.pulses / self.cfg.pulse_rate_hz,
                "key_ledger_bits": dict(ledger),
                "bits_left_per_link": [e.store.available for e in self.links],
                "eps_total": len(runs) * (self.cfg.eps_sec + self.cfg.eps_cor),
            })
        return out
