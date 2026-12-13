"""Small deterministic Savant custody run with real hashes and a public test identity.

Hashes travel as exact h/2^256 on the corpus's existing [0,1] wires. Never
use a float projection to look up a parent. No key store or device is read.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

from .costs import Point, PointResult


def wire(digest: str) -> Fraction:
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Expected a SHA-256 digest")
    return Fraction(int(digest, 16), 2**256)


def _checked(receipt, parent=None):
    from .pipeline import _load_receipt_module

    if (_load_receipt_module().verify_receipt(receipt)
            or receipt["parent_receipt_hash"] != (parent or "")):
        raise ValueError("Broken custody receipt or parent")
    return receipt["receipt_hash"]


def tape():
    from .pipeline import _load_receipt_module

    # 32 occupied bits per 64-bit word and a uniform choice of 16 keys.
    word = 0xAAAAAAAAAAAAAAAA
    initial = word.to_bytes(8, "little") * 32
    for key in range(1, 17):
        disturbed = (word ^ key).to_bytes(8, "little") * 32
        restored = b"".join((int.from_bytes(disturbed[i:i+8], "little") ^ key).to_bytes(8, "little")
                            for i in range(0, len(disturbed), 8))
        if disturbed == initial or restored != initial:
            raise ValueError("Failed XOR round trip")
    result = _load_receipt_module().build_receipt(
        "tape", "xor_roundtrip", sha256(initial).hexdigest(), sha256(restored).hexdigest(),
        metadata={"word_bits": 64, "uniform_keys": 16, "bytes": len(initial)})
    return _checked(result), initial


@lru_cache(maxsize=1)
def _holo():
    path = Path(__file__).resolve().parents[2] / "EIGEN_HOLO/holo/weights/lib/holo_receipt.py"
    spec = importlib.util.spec_from_file_location("formalgen_holo_receipt", path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except (OSError, ImportError) as exc:
        raise ValueError("Cannot load the Lab HoloBorrowSession") from exc
    return module


def session():
    import numpy as np

    parent, initial = tape()
    # A 256-byte weight array, represented as 32 little-endian words.
    weights = np.frombuffer(initial, dtype="<u8").copy()
    view = weights[:len(weights)//4]
    fingerprint = sha256(view.tobytes()).hexdigest()
    with _holo().HoloBorrowSession(
        {"weights": weights}, parent_receipt_hash=parent,
        metadata={"borrowed_bytes": view.nbytes, "fingerprint": fingerprint, "window_s": 120},
    ) as run:
        view.setflags(write=False)
        if sum(int(v).bit_count() for v in view) != 256:
            raise ValueError("Wrong occupied weight count")
    if not run.restored or weights.tobytes() != initial:
        raise ValueError("Borrowed weights changed")
    return _checked(run.receipt, parent), fingerprint, view.nbytes


def _canonical(data):
    # Match catalytic_chat.receipt.canonical_json_bytes, including the newline.
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def signed_bundle(parent, count):
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    except ImportError as exc:
        raise ValueError("The Cat Chat fixture requires cryptography with Ed25519") from exc

    # Public, reproducible test vector. This identity cannot attest real chats.
    signer = Ed25519PrivateKey.from_private_bytes(sha256(b"FormalGen synthetic bundle fixture v1").digest())
    manifest = {
        "parent_receipt_hash": parent,
        "messages": [{"id": i, "text": f"fixture {i}"} for i in range(count)],
        "attestation": {"validator_id": "formalgen-fixture", "scheme": "ed25519",
                        "public_key": signer.public_key().public_bytes_raw().hex(), "signature": ""},
    }
    signature = signer.sign(_canonical(manifest))
    manifest["attestation"]["signature"] = signature.hex()
    return manifest


def verify_bundle(manifest, parent, count):
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from .pipeline import _load_receipt_module

    att = manifest["attestation"]
    if (att["scheme"] != "ed25519" or att["validator_id"] != "formalgen-fixture"
            or att["public_key"] != FIXTURE_PUBLIC or manifest["parent_receipt_hash"] != parent
            or len(manifest["messages"]) != count):
        raise ValueError("Unexpected fixture identity, parent or message count")
    unsigned = {**manifest, "attestation": {**att, "signature": ""}}
    try:
        key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(FIXTURE_PUBLIC))
        key.verify(bytes.fromhex(att["signature"]), _canonical(unsigned))
    except InvalidSignature as exc:
        raise ValueError("Invalid bundle signature") from exc
    digest = sha256(_canonical(manifest)).hexdigest()
    receipt = _load_receipt_module().build_receipt(
        "conversation_bundle", "attest_conversation_bundle", parent, digest,
        parent_receipt_hash=parent, pure_catalytic=False, metadata={"message_count": count})
    return _checked(receipt, parent)


def xor_point(src: Point, p: Point) -> PointResult:
    digest, initial = tape()
    if p["word_width_bits"] != 64:
        raise ValueError("Wrong fixture word width")
    return {"catalytic_receipt_hash": wire(digest), "substrate_sha256": wire(sha256(initial).hexdigest()),
            "xor_involution_residual": Fraction(0), "tape_restored": Fraction(1)}, ()


def borrow(src: Point, p: Point) -> PointResult:
    _, fingerprint, size = session()
    if src["borrow_fraction"] != Fraction(1, 4):
        raise ValueError("Unexpected fixture borrow fraction")
    return {"catalytic_receipt_hash": src["catalytic_receipt_hash"], "weight_fingerprint": wire(fingerprint),
            "borrowed_gib": Fraction(size, 2**30)}, ()


def handback(src: Point, p: Point) -> PointResult:
    digest, _, _ = session()
    return {"catalytic_receipt_hash": wire(digest), "weight_return_fidelity": Fraction(1),
            "borrow_window_s": Fraction(120), "weights_bit_identical": Fraction(1)}, ()


def attest(src: Point, p: Point) -> PointResult:
    if src["message_count"] != 42 or p["signature_scheme_ed25519"] != 1:
        raise ValueError("Unexpected bundle fixture")
    # Check the first 32 signature bytes (the encoded commitment) across
    # the two distinct signed messages in this test, without persisted state.
    parents = [tape()[0], session()[0]]
    nonces = set()
    digests = {}
    for parent in parents:
        manifest = signed_bundle(parent, 42)
        digest = verify_bundle(manifest, parent, 42)
        digests[wire(parent)] = wire(digest)
        nonces.add(manifest["attestation"]["signature"][:64])
    if len(nonces) != len(parents) or src["catalytic_receipt_hash"] not in digests:
        raise ValueError("Reused signature commitment or unknown receipt parent")
    return {"bundle_receipt": digests[src["catalytic_receipt_hash"]], "ed25519_signature_valid": Fraction(1),
            "nonce_reuse_count": Fraction(len(parents) - len(nonces))}, ()


FIXTURE_PUBLIC = "4bccd4251451abf33ed0081891b4c17e839a00ea8589799a7c44fdc613eaee9c"
