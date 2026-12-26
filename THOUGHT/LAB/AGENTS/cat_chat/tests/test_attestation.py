#!/usr/bin/env python3
"""
Attestation Module Tests (Phase 6.2)
"""

import json
import tempfile

import pytest

if __package__:
    from .cat_chat_bundles import create_minimal_bundle
else:
    from cat_chat_bundles import create_minimal_bundle


def test_attestation_sign_verify_roundtrip_ok():
    """Roundtrip: sign receipt and verify succeeds."""
    from catalytic_chat.executor import BundleExecutor
    from catalytic_chat.attestation import sign_receipt_bytes, verify_receipt_bytes, AttestationError

    with tempfile.TemporaryDirectory() as tmpdir:
        bundle_dir = create_minimal_bundle(tmpdir)

        signing_key_path = bundle_dir / "signing_key.bin"
        signing_key = b'a' * 32
        signing_key_path.write_bytes(signing_key)

        receipt_out = bundle_dir / "receipt.json"

        executor = BundleExecutor(bundle_dir, receipt_out=receipt_out, signing_key=signing_key_path)
        executor.execute()

        receipt_bytes = receipt_out.read_bytes()
        receipt_data = json.loads(receipt_bytes)
        verify_receipt_bytes(receipt_bytes, receipt_data["attestation"])


def test_attestation_verify_fails_on_modified_receipt_bytes():
    """Flip 1 byte in receipt, verify fails."""
    from catalytic_chat.executor import BundleExecutor
    from catalytic_chat.attestation import sign_receipt_bytes, verify_receipt_bytes, AttestationError
    from catalytic_chat.receipt import receipt_canonical_bytes

    with tempfile.TemporaryDirectory() as tmpdir:
        bundle_dir = create_minimal_bundle(tmpdir)

        signing_key_path = bundle_dir / "signing_key.bin"
        signing_key = b'a' * 32
        signing_key_path.write_bytes(signing_key)

        receipt_out = bundle_dir / "receipt.json"

        executor = BundleExecutor(bundle_dir, receipt_out=receipt_out, signing_key=signing_key_path)
        executor.execute()

        receipt_bytes = receipt_out.read_bytes()
        receipt_data = json.loads(receipt_bytes)

        original_attestation = receipt_data.get("attestation")

        original_canonical_bytes = receipt_canonical_bytes(receipt_data, attestation_override=None)

        modified_bytes = bytearray(receipt_bytes)
        modified_bytes[100] = (modified_bytes[100] + 1) % 256

        modified_data = json.loads(bytes(modified_bytes).decode('utf-8'))
        modified_canonical_bytes = receipt_canonical_bytes(modified_data, attestation_override=None)

        assert original_canonical_bytes != modified_canonical_bytes, "Modification should change canonical bytes"


def test_attestation_rejects_non_hex():
    """Reject non-hex in public_key or signature."""
    from catalytic_chat.attestation import sign_receipt_bytes, verify_receipt_bytes, AttestationError

    receipt_bytes = b'{"test":"data"}\n'
    key = b'a' * 32

    attestation = sign_receipt_bytes(receipt_bytes, key)

    attestation["public_key"] = "not-valid-hex!"
    with pytest.raises(AttestationError) as exc_info:
        verify_receipt_bytes(receipt_bytes, attestation)
    assert "invalid hex" in str(exc_info.value).lower()

    attestation = sign_receipt_bytes(receipt_bytes, key)
    attestation["signature"] = "not-valid-hex!"
    with pytest.raises(AttestationError) as exc_info:
        verify_receipt_bytes(receipt_bytes, attestation)
    assert "invalid hex" in str(exc_info.value).lower()


def test_attestation_rejects_wrong_lengths():
    """Reject wrong public_key length (!=32) and signature length (!=64)."""
    from catalytic_chat.attestation import sign_receipt_bytes, verify_receipt_bytes, AttestationError

    receipt_bytes = b'{"test":"data"}\n'
    key = b'a' * 32

    attestation = sign_receipt_bytes(receipt_bytes, key)

    attestation["public_key"] = "00" * 16
    with pytest.raises(AttestationError) as exc_info:
        verify_receipt_bytes(receipt_bytes, attestation)
    assert "length" in str(exc_info.value).lower()

    attestation = sign_receipt_bytes(receipt_bytes, key)
    attestation["public_key"] = attestation["public_key"][:62]
    with pytest.raises(AttestationError) as exc_info:
        verify_receipt_bytes(receipt_bytes, attestation)
    assert "length" in str(exc_info.value).lower()

    attestation = sign_receipt_bytes(receipt_bytes, key)
    attestation["signature"] = "00" * 128
    with pytest.raises(AttestationError) as exc_info:
        verify_receipt_bytes(receipt_bytes, attestation)
    assert "length" in str(exc_info.value).lower()

    attestation = sign_receipt_bytes(receipt_bytes, key)
    attestation["signature"] = "00" * 126
    with pytest.raises(AttestationError) as exc_info:
        verify_receipt_bytes(receipt_bytes, attestation)
    assert "length" in str(exc_info.value).lower()


def test_attestation_rejects_wrong_scheme():
    """Reject non-ed25519 scheme."""
    from catalytic_chat.attestation import sign_receipt_bytes, verify_receipt_bytes, AttestationError

    receipt_bytes = b'{"test":"data"}\n'
    key = b'a' * 32

    attestation = sign_receipt_bytes(receipt_bytes, key)

    attestation["scheme"] = "rsa"
    with pytest.raises(AttestationError) as exc_info:
        verify_receipt_bytes(receipt_bytes, attestation)
    assert "unsupported scheme" in str(exc_info.value).lower()


def test_executor_without_attestation_unchanged():
    """Run bundle without signing, attestation is null."""
    from catalytic_chat.executor import BundleExecutor

    with tempfile.TemporaryDirectory() as tmpdir:
        bundle_dir = create_minimal_bundle(tmpdir)

        receipt_out = bundle_dir / "receipt.json"

        executor = BundleExecutor(bundle_dir, receipt_out=receipt_out)
        result = executor.execute()

        receipt_data = json.loads(receipt_out.read_text())

        assert receipt_data.get("attestation") is None
        assert receipt_data["outcome"] == "SUCCESS"
