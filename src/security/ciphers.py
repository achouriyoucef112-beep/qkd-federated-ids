"""Symmetric protection of a model update with a 256-bit session key.

sha256-ctr   the construction of the paper: SHA-256 in counter mode as a keystream, XORed
             with the update, and an HMAC-SHA256 tag (encrypt-then-MAC, separate sub-keys).
             This is NOT a one-time pad: a 256-bit key protects megabytes, so
             confidentiality rests on SHA-256 behaving as a pseudo-random function.
aes-256-gcm  the standard authenticated encryption (NIST SP 800-38D).

Both are computationally secure. QKD changes how the 256-bit key is agreed, not the
nature of the encryption.
"""
from __future__ import annotations

import hashlib
import hmac
from typing import Optional, Tuple

import numpy as np

CIPHERS = ("sha256-ctr", "aes-256-gcm")


def subkey(key: bytes, purpose: str) -> bytes:
    """Independent 256-bit sub-key per purpose and direction."""
    return hmac.new(key, purpose.encode("ascii"), hashlib.sha256).digest()


def keystream(key: bytes, n: int) -> bytes:
    sha = hashlib.sha256
    blocks = -(-n // 32)
    return b"".join([sha(key + i.to_bytes(8, "big")).digest() for i in range(blocks)])[:n]


def xor(data: bytes, key: bytes) -> bytes:
    ks = np.frombuffer(keystream(key, len(data)), dtype=np.uint8)
    return np.bitwise_xor(np.frombuffer(data, dtype=np.uint8), ks).tobytes()


def seal(cipher: str, key: bytes, data: bytes, direction: str) -> Tuple[bytes, bytes]:
    """Returns (ciphertext, tag). ``key`` and ``direction`` must be used for one message only."""
    if cipher == "sha256-ctr":
        ct = xor(data, subkey(key, "encrypt/" + direction))
        return ct, hmac.new(subkey(key, "authenticate/" + direction), ct, hashlib.sha256).digest()
    if cipher == "aes-256-gcm":
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        out = AESGCM(subkey(key, "aead/" + direction)).encrypt(b"\x00" * 12, data, None)  # single-use key
        return out[:-16], out[-16:]
    raise ValueError(f"Unknown cipher: {cipher!r} {CIPHERS}")


def unseal(cipher: str, key: bytes, ct: bytes, tag: bytes, direction: str) -> Optional[bytes]:
    """Plaintext, or None when the tag is wrong."""
    if cipher == "sha256-ctr":
        expected = hmac.new(subkey(key, "authenticate/" + direction), ct, hashlib.sha256).digest()
        return xor(ct, subkey(key, "encrypt/" + direction)) if hmac.compare_digest(expected, tag) else None
    if cipher == "aes-256-gcm":
        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        try:
            return AESGCM(subkey(key, "aead/" + direction)).decrypt(b"\x00" * 12, ct + tag, None)
        except InvalidTag:
            return None
    raise ValueError(f"Unknown cipher: {cipher!r} {CIPHERS}")
