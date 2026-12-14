#!/usr/bin/env python3
"""THOUGHT/LAB/_lib/receipt.py - Unified cross-lab catalytic restoration receipt shim (Savant Bridge 3).

Bridges CAT_CAS/_lib/evidence_custody.py, HOLO borrow/return sessions, FORMULA
evidence manifests, and AGENTS/cat_chat deterministic receipts under one
canonical JSON receipt structure.

Usage:
  python3 THOUGHT/LAB/_lib/receipt.py --self-test
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

LAB_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_ID = "thought.catalytic_receipt.v1"
VALID_LAYERS = ("tape", "holo_weights", "formula_evidence", "conversation_bundle")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _receipt_hash(body: Dict[str, Any]) -> str:
    """Seal the v1 payload without the outer receipt_hash field."""
    payload = {k: v for k, v in body.items() if k != "receipt_hash"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256_bytes(canonical.encode("utf-8"))


def build_receipt(
    layer: str,
    operation: str,
    pre_sha256: str,
    post_sha256: str,
    parent_receipt_hash: Optional[str] = None,
    pure_catalytic: bool = True,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if layer not in VALID_LAYERS:
        raise ValueError(f"Unsupported receipt layer: {layer!r}")
    body = {
        "schema": SCHEMA_ID,
        "layer": layer,
        "operation": operation,
        "pre_sha256": pre_sha256,
        "post_sha256": post_sha256,
        "pure_catalytic": bool(pure_catalytic),
        "restored": (pre_sha256 == post_sha256),
        "parent_receipt_hash": parent_receipt_hash or "",
        "metadata": metadata or {},
    }
    body["receipt_hash"] = _receipt_hash(body)
    return body


def verify_receipt(receipt: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    if receipt.get("schema") != SCHEMA_ID:
        errs.append(f"R0: unexpected schema {receipt.get('schema')!r}")
    if receipt.get("layer") not in VALID_LAYERS:
        errs.append(f"R1: invalid layer {receipt.get('layer')!r}")
    pre = receipt.get("pre_sha256")
    post = receipt.get("post_sha256")
    if not isinstance(pre, str) or not _SHA256_RE.match(pre):
        errs.append(f"R4: invalid pre_sha256 format {pre!r}")
    if not isinstance(post, str) or not _SHA256_RE.match(post):
        errs.append(f"R5: invalid post_sha256 format {post!r}")
    if isinstance(pre, str) and isinstance(post, str):
        if receipt.get("restored") != (pre == post):
            errs.append("R6: restored flag inconsistent with pre_sha256 == post_sha256")
    stored = receipt.get("receipt_hash", "")
    if stored != _receipt_hash(receipt):
        errs.append("R2: receipt_hash mismatch")
    if receipt.get("pure_catalytic") and pre != post:
        errs.append("R3: pure_catalytic receipt failed restoration (pre_sha256 != post_sha256)")
    return errs


def _custody_module():
    """Direct scripts and file-loaded callers may lack the Lab import root."""
    root = str(LAB_ROOT)
    added = root not in sys.path
    if added:
        sys.path.insert(0, root)
    try:
        from CAT_CAS._lib import evidence_custody
    finally:
        if added:
            sys.path.remove(root)
    if Path(evidence_custody.__file__).resolve() != LAB_ROOT / "CAT_CAS/_lib/evidence_custody.py":
        raise ImportError("Custody verifier is outside this Lab checkout")
    return evidence_custody


def verify_custody_manifest(packet_root: Path, manifest: Dict[str, Any]) -> List[str]:
    """Delegate packet manifest verification directly to CAT_CAS/_lib/evidence_custody.py."""
    return _custody_module().verify_manifest(packet_root, manifest)


def self_test() -> int:
    h0 = sha256_bytes(b"initial-substrate-state")
    h1 = sha256_bytes(b"corrupted-substrate-state")

    r_tape = build_receipt("tape", "xor_roundtrip", h0, h0)
    r_holo = build_receipt("holo_weights", "borrow_compute_return", h0, h0, parent_receipt_hash=r_tape["receipt_hash"])
    r_chat = build_receipt("conversation_bundle", "append_turn", h0, h1, parent_receipt_hash=r_holo["receipt_hash"], pure_catalytic=False)
    r_bad = build_receipt("tape", "corrupted_restore", h0, h1, pure_catalytic=True)

    assert verify_receipt(r_tape) == []
    assert verify_receipt(r_holo) == []
    assert verify_receipt(r_chat) == []
    assert any("R3:" in e for e in verify_receipt(r_bad))

    # Verify CAT_CAS custody shim works end-to-end
    with tempfile.TemporaryDirectory(prefix="thought_receipt_") as td:
        root = Path(td)
        (root / "m.json").write_text("{}\n", encoding="utf-8")
        m = _custody_module().build_manifest(root, [("manifest", "m.json")], require_quorum=False)
        assert verify_custody_manifest(root, m) == []

    print("RECEIPT_SELF_TEST_PASS")
    return 0


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        raise SystemExit(self_test())
    print("Run with --self-test to verify unified cross-lab receipt shim.")
