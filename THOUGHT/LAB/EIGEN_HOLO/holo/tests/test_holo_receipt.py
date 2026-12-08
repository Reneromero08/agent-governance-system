"""Deterministic pure-NumPy tests for holo_weights catalytic receipts.

Torch is never required: the receipt helpers hash NumPy arrays directly and
the loader/pipeline modules are checked to import cleanly while ``torch`` is
forced unavailable.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

HOLO_DIR = Path(__file__).resolve().parents[1]
LIB_DIR = HOLO_DIR / "weights" / "lib"
PIPELINE_DIR = HOLO_DIR / "pipeline" / "04_calibrate"

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

import holo_receipt  # noqa: E402  (path injected above)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sample_weights():
    return {
        "blk.0.U": np.arange(24, dtype=np.int32).reshape(4, 6),
        "blk.0.SVh": np.arange(18, dtype=np.uint8).reshape(6, 3),
        "blk.0.scale": np.array(0.125, dtype=np.float32),
        "_format": "reconstructed",
        "_k": 6,
    }


# ---------------------------------------------------------------------------
# a) reversible borrow restores the exact substrate hash
# ---------------------------------------------------------------------------
def test_reversible_session_restores_exact_hash():
    weights = _sample_weights()
    expected = holo_receipt.hash_weight_dict(weights)

    session = holo_receipt.HoloBorrowSession(weights, operation="borrow_compute_return")
    with session:
        weights["blk.0.U"] += 7
        weights["blk.0.SVh"] ^= np.uint8(0x5A)
        weights["blk.0.U"] -= 7
        weights["blk.0.SVh"] ^= np.uint8(0x5A)

    assert session.pre_sha256 == expected
    assert session.pre_sha256 == session.post_sha256
    assert session.restored is True
    assert session.receipt is not None
    assert session.receipt["layer"] == "holo_weights"
    assert session.receipt["operation"] == "borrow_compute_return"
    assert session.receipt["pure_catalytic"] is True
    assert session.receipt["restored"] is True
    assert holo_receipt.verify_holo_receipt(session.receipt) == []


def test_hash_ignores_private_meta_by_default_only():
    weights = _sample_weights()
    baseline = holo_receipt.hash_weight_dict(weights)

    extra_meta = dict(weights)
    extra_meta["_scratch"] = np.arange(3, dtype=np.float64)
    assert holo_receipt.hash_weight_dict(extra_meta) == baseline
    assert holo_receipt.hash_weight_dict(extra_meta, skip_meta=False) != baseline


def test_hash_is_deterministic_and_order_independent():
    left = {"a": np.arange(6, dtype=np.float32).reshape(2, 3), "b": np.ones((2,), dtype=np.float16)}
    right = {"b": np.ones((2,), dtype=np.float16), "a": np.arange(6, dtype=np.float32).reshape(2, 3)}
    assert holo_receipt.hash_weight_dict(left) == holo_receipt.hash_weight_dict(right)
    assert holo_receipt.hash_weight_dict(left) == holo_receipt.hash_weight_dict(left)


# ---------------------------------------------------------------------------
# b) unreversed corruption fails verification / raises on exit
# ---------------------------------------------------------------------------
def test_corrupted_session_raises_runtime_error():
    weights = _sample_weights()
    session = holo_receipt.HoloBorrowSession(weights)

    with pytest.raises(RuntimeError, match="HOLO receipt verification failed"):
        with session:
            weights["blk.0.U"][0, 0] += 1

    assert session.pre_sha256 != session.post_sha256
    assert any(err.startswith("R3:") for err in session.errors)
    assert session.receipt is not None
    assert session.receipt["restored"] is False


def test_corrupted_session_returns_r3_when_verification_disabled():
    weights = _sample_weights()
    session = holo_receipt.HoloBorrowSession(weights, verify_on_exit=False)

    with session:
        weights["blk.0.SVh"] ^= np.uint8(0xFF)

    assert session.receipt is not None
    errors = holo_receipt.verify_holo_receipt(session.receipt)
    assert any(err.startswith("R3:") for err in errors)
    assert len(errors) == 1  # receipt body itself is intact: only R3


# ---------------------------------------------------------------------------
# c) parent receipt chaining keeps receipt_hash integrity (R2 on tamper)
# ---------------------------------------------------------------------------
def test_parent_receipt_hash_chaining():
    student = _sample_weights()
    tape = {
        "blk.0.L0": {
            "u": np.arange(4, dtype=np.float16),
            "v": np.arange(3, dtype=np.float16),
            "s": np.float32(2.5),
        }
    }
    parent = holo_receipt.build_holo_receipt(
        operation="build_correction_tape",
        pre_sha256=holo_receipt.hash_weight_dict(student),
        post_sha256=holo_receipt.hash_weight_dict(tape),
        pure_catalytic=False,
    )
    assert holo_receipt.verify_holo_receipt(parent) == []
    assert parent["restored"] is False

    weights = _sample_weights()
    session = holo_receipt.HoloBorrowSession(weights, parent_receipt_hash=parent["receipt_hash"])
    with session:
        weights["blk.0.U"] += 3
        weights["blk.0.U"] -= 3

    assert session.receipt["parent_receipt_hash"] == parent["receipt_hash"]
    assert holo_receipt.verify_holo_receipt(session.receipt) == []

    tampered = dict(session.receipt)
    tampered["parent_receipt_hash"] = "f" * 64
    errors = holo_receipt.verify_holo_receipt(tampered)
    assert any(err.startswith("R2:") for err in errors)

    tampered_hash = dict(session.receipt)
    tampered_hash["receipt_hash"] = "0" * 64
    assert any(err.startswith("R2:") for err in holo_receipt.verify_holo_receipt(tampered_hash))


# ---------------------------------------------------------------------------
# d) loader/pipeline import cleanly without torch; receipt wrappers work
# ---------------------------------------------------------------------------
def test_modules_import_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # force ImportError on `import torch`

    loader = _load_module("load_holo_v2_no_torch", LIB_DIR / "load_holo_v2.py")
    assert callable(loader.load_holo_v2)
    assert callable(loader.load_holo_v2_with_receipt)

    tape_mod = _load_module(
        "correction_tape_no_torch", PIPELINE_DIR / "correction_tape.py"
    )
    assert callable(tape_mod.build_correction_tape)
    assert tape_mod.resolve_holo_dir().name == "_models"
    assert tape_mod.resolve_holo_dir().parent.name == "holo"

    monkeypatch.setenv("HOLO_MODELS_DIR", "/tmp/holo-override")
    assert str(tape_mod.resolve_holo_dir()) == "/tmp/holo-override"
    assert str(tape_mod.resolve_holo_dir("/tmp/explicit")) == "/tmp/explicit"

    # Lazy torch means the failure happens on call, not on import.
    with pytest.raises(ImportError):
        loader.load_holo_v2("does_not_exist.holo")
    with pytest.raises(ImportError):
        tape_mod.build_correction_tape()


def test_load_with_receipt_wraps_loader(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    loader = _load_module("load_holo_v2_receipt", LIB_DIR / "load_holo_v2.py")

    fake_weights = {
        "blk.0.U": np.zeros((2, 3), dtype=np.float32),
        "blk.0.SVh": np.ones((3, 4), dtype=np.float32),
        "_k": 3,
        "_format": "reconstructed",
    }
    monkeypatch.setattr(
        loader, "load_holo_v2", lambda path, map_location="cpu": dict(fake_weights)
    )

    weights, receipt = loader.load_holo_v2_with_receipt(
        "/models/fake_model.holo", parent_receipt_hash=None
    )

    assert set(weights) == set(fake_weights)
    assert receipt["layer"] == "holo_weights"
    assert receipt["operation"] == "load_reconstruct"
    assert receipt["pure_catalytic"] is True
    assert receipt["restored"] is True
    assert receipt["parent_receipt_hash"] == ""
    assert receipt["metadata"]["path"] == "fake_model.holo"
    assert receipt["metadata"]["k"] == 3
    assert receipt["metadata"]["u_count"] == 1
    assert receipt["metadata"]["svh_count"] == 1
    assert receipt["metadata"]["tensor_count"] == 2
    assert receipt["pre_sha256"] == holo_receipt.hash_weight_dict(fake_weights)
    assert holo_receipt.verify_holo_receipt(receipt) == []


def test_nested_tape_receipt_semantics():
    tape = {
        "blk.0.L0": {
            "u": np.arange(4, dtype=np.float16),
            "v": np.arange(3, dtype=np.float16),
            "s": np.float32(2.5),
        }
    }
    student = {"blk.0.U": np.zeros((2, 2), dtype=np.float32)}

    tape_sha = holo_receipt.hash_weight_dict(tape)
    assert holo_receipt.hash_weight_dict(tape) == tape_sha  # deterministic

    receipt = holo_receipt.build_holo_receipt(
        operation="build_correction_tape",
        pre_sha256=holo_receipt.hash_weight_dict(student),
        post_sha256=tape_sha,
        pure_catalytic=False,
        metadata={"entries": 1},
    )
    assert receipt["restored"] is False
    assert holo_receipt.verify_holo_receipt(receipt) == []
