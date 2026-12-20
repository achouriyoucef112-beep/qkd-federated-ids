"""Classical post-processing of BB84: reconciliation, verification, privacy
amplification and authentication of the public channel."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

P61 = (1 << 61) - 1


def cascade(alice: np.ndarray, bob: np.ndarray, qber: float, rng: np.random.Generator,
            passes: int = 4) -> Tuple[np.ndarray, int, int]:
    """Cascade (Brassard & Salvail, EUROCRYPT 1993).

    Bob corrects his string from parities of Alice's string. Returns (Bob's corrected
    bits, number of parities Alice disclosed, number of messages exchanged).
    """
    n = len(alice)
    bob = bob.astype(np.int8).copy()
    alice = alice.astype(np.int8)
    size = int(max(4, min(n, round(0.73 / max(qber, 1e-3)))))
    leaked = messages = 0
    blocks_of: List[List[np.ndarray]] = []       # per pass: the blocks (arrays of positions)
    where: List[np.ndarray] = []                 # per pass: block number of every position
    odd: List[np.ndarray] = []                   # per pass: True = parities differ

    def bisect(pos: np.ndarray) -> int:
        """Binary search of one error inside a block of odd relative parity."""
        nonlocal leaked, messages
        while len(pos) > 1:
            half = pos[: (len(pos) + 1) // 2]
            leaked += 1
            messages += 2
            pos = half if (int(alice[half].sum()) ^ int(bob[half].sum())) & 1 else pos[len(half):]
        return int(pos[0])

    for p in range(passes):
        order = np.arange(n) if p == 0 else rng.permutation(n)
        blocks = [order[i: i + size] for i in range(0, n, size)]
        w = np.empty(n, dtype=np.int64)
        for b, pos in enumerate(blocks):
            w[pos] = b
        diff = (alice ^ bob)
        blocks_of.append(blocks)
        where.append(w)
        odd.append(np.array([bool(diff[pos].sum() & 1) for pos in blocks]))
        leaked += len(blocks)
        messages += 2
        while True:     # a correction can expose new errors in the blocks of the earlier passes
            todo = [(len(blocks_of[q][b]), q, b) for q in range(p + 1) for b in np.nonzero(odd[q])[0]]
            if not todo:
                break
            _, q, b = min(todo)
            i = bisect(blocks_of[q][b])
            bob[i] ^= 1
            for r in range(p + 1):
                odd[r][where[r][i]] ^= True
        size = min(n, 2 * size)
    return bob, leaked, messages


def verification_tag(bits: np.ndarray, key: int) -> int:
    """Polynomial hash over GF(2^61 - 1). For a uniform ``key``, two different strings of m
    56-bit words get the same 61-bit tag with probability at most (m + 1) / (2^61 - 1)."""
    data = np.packbits(bits.astype(np.uint8)).tobytes()
    acc = 0
    for i in range(0, len(data), 7):             # 56-bit words, always below the modulus
        acc = (acc * key + int.from_bytes(data[i: i + 7], "big")) % P61
    return (acc * key + len(bits)) % P61 * key % P61


def toeplitz_hash(bits: np.ndarray, length: int, seed_bits: np.ndarray) -> np.ndarray:
    """Privacy amplification with a random Toeplitz matrix (a two-universal family).

    Row i, column j of the length x n matrix is ``seed_bits[i - j + n - 1]``; the product over
    GF(2) is a slice of an integer convolution.
    """
    n = len(bits)
    if len(seed_bits) != n + length - 1:
        raise ValueError("The Toeplitz seed needs n + length - 1 bits")
    if length == 0:
        return np.zeros(0, dtype=np.uint8)
    size = 1 << int(np.ceil(np.log2(2 * n + length)))
    prod = np.fft.irfft(np.fft.rfft(seed_bits.astype(np.float64), size)
                        * np.fft.rfft(bits.astype(np.float64), size), size)
    return (np.rint(prod[n - 1: n - 1 + length]).astype(np.int64) & 1).astype(np.uint8)


class ChannelAuthenticator:
    """Wegman-Carter authentication of the public channel with Poly1305.

    The hash key r comes from the pre-shared secret and is kept; every tag is masked with
    128 fresh secret bits, which are consumed. Both sides authenticate their whole
    transcript once per session: 2 tags = 256 secret bits per session, also when it aborts.
    """
    BITS_PER_TAG = 128
    TAGS_PER_SESSION = 2

    def __init__(self, r: bytes) -> None:
        self.r = r

    def tag(self, transcript: bytes, mask: bytes) -> bytes:
        from cryptography.hazmat.primitives.poly1305 import Poly1305

        return Poly1305.generate_tag(self.r + mask, transcript)

    def verify(self, transcript: bytes, mask: bytes, tag: bytes) -> bool:
        import hmac

        return hmac.compare_digest(self.tag(transcript, mask), tag)

    @staticmethod
    def forgery_bound(transcript_bytes: int) -> float:
        """Success probability of one forgery attempt (Bernstein, 2005): 8 ceil(L/16) / 2^106."""
        return 8.0 * -(-transcript_bytes // 16) / 2.0 ** 106


class KeyStore:
    """Secret bits shared by one client and the server: what is produced, used and left."""

    def __init__(self, preshared_bits: int, rng: np.random.Generator) -> None:
        self._bits = rng.integers(0, 2, preshared_bits, dtype=np.uint8)
        self.ledger: Dict[str, int] = {"preshared": preshared_bits, "produced": 0, "authentication": 0,
                                       "encryption": 0}

    @property
    def available(self) -> int:
        return len(self._bits)

    def add(self, bits: np.ndarray) -> None:
        self._bits = np.concatenate([self._bits, bits.astype(np.uint8)])
        self.ledger["produced"] += len(bits)

    def take(self, n_bits: int, purpose: str) -> bytes:
        """Bits are used once and removed. Raises KeyError when the store runs dry."""
        if n_bits > len(self._bits):
            raise KeyError(f"key store exhausted: {len(self._bits)} bits left, {n_bits} needed for {purpose}")
        out, self._bits = self._bits[:n_bits], self._bits[n_bits:]
        self.ledger[purpose] += n_bits
        return np.packbits(out).tobytes()
