#!/usr/bin/env python3
"""
Ed25519 compatibility helpers (Phase 6.8)

Repo-standard Ed25519 backend built on ``cryptography`` instead of the optional
``pynacl`` package. Keeps the historical key encodings working:

  - 32-byte raw Ed25519 private seed
  - 64-byte NaCl-style ``(32-byte seed || 32-byte public key)``

Signatures are 64 raw bytes; public keys are 32 raw bytes.
"""

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

__all__ = [
    "InvalidSignature",
    "Ed25519PrivateKey",
    "Ed25519PublicKey",
    "load_private_key",
    "load_public_key",
    "generate_private_key",
]


def load_private_key(signing_key: bytes, error_cls=ValueError) -> "Ed25519PrivateKey":
    """Build an Ed25519PrivateKey from 32-byte seed or 64-byte seed||pub bytes.

    The 64-byte NaCl layout carries a public component that NaCl ignored when
    constructing a SigningKey; the seed (first 32 bytes) is authoritative here
    too, so existing 64-byte fixtures keep signing identically.
    """
    if not isinstance(signing_key, (bytes, bytearray)):
        raise error_cls("signing_key must be bytes")

    key = bytes(signing_key)
    if len(key) == 64:
        key = key[:32]
    elif len(key) != 32:
        raise error_cls("signing_key must be 32 or 64 bytes")

    try:
        return Ed25519PrivateKey.from_private_bytes(key)
    except ValueError as e:  # pragma: no cover - defensive
        raise error_cls(f"invalid signing_key: {e}")


def load_public_key(public_key: bytes, error_cls=ValueError) -> "Ed25519PublicKey":
    """Build an Ed25519PublicKey from 32 raw public bytes."""
    if not isinstance(public_key, (bytes, bytearray)):
        raise error_cls("public_key must be bytes")

    key = bytes(public_key)
    if len(key) != 32:
        raise error_cls("invalid public_key length")

    try:
        return Ed25519PublicKey.from_public_bytes(key)
    except ValueError as e:  # pragma: no cover - defensive
        raise error_cls(f"invalid public_key: {e}")


def generate_private_key() -> "Ed25519PrivateKey":
    """Generate a fresh Ed25519 private key (test/utility helper)."""
    return Ed25519PrivateKey.generate()
