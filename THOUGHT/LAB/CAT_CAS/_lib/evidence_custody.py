#!/usr/bin/env python3
"""_lib/evidence_custody.py - Unified fail-closed evidence custody & quorum verifier (Pass L1-05).

Pure Python stdlib. Verifies SHA-256 evidence manifests, rejects path traversal,
rejects duplicate manifest paths, unconditionally rejects runtime-only/minimal
overlays, and checks deterministic quorum replay receipts.

Usage:
  python3 THOUGHT/LAB/CAT_CAS/_lib/evidence_custody.py --self-test
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Sequence

REQUIRED_QUORUM_ROLES = ("manifest", "target_bundle", "replay_receipt")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(packet_root: Path, manifest: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    root_resolved = packet_root.resolve()
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        return ["E_MANIFEST_EMPTY: manifest.files must be a non-empty list"]

    if manifest.get("runtime_only_overlay", False):
        errs.append("E_RUNTIME_OVERLAY_REJECTED: runtime-only overlays are never valid custody manifests")

    seen_roles = set()
    seen_paths = set()
    for i, item in enumerate(entries):
        if not isinstance(item, dict):
            errs.append(f"E_ENTRY_{i}: entry must be an object")
            continue
        rel = item.get("path", "")
        expected = item.get("sha256", "")
        role = item.get("role", "")
        if role:
            seen_roles.add(role)
        if not rel or rel.startswith("/") or ".." in Path(rel).parts:
            errs.append(f"E_PATH_ESCAPE: unsafe path {rel!r}")
            continue
        norm_rel = Path(rel).as_posix()
        if norm_rel in seen_paths:
            errs.append(f"E_DUPLICATE_PATH: duplicate manifest entry for {norm_rel!r}")
            continue
        seen_paths.add(norm_rel)

        target = (root_resolved / rel).resolve()
        try:
            target.relative_to(root_resolved)
        except ValueError:
            errs.append(f"E_PATH_ESCAPE: resolved path leaves packet root ({rel!r})")
            continue
        if not target.is_file():
            errs.append(f"E_MISSING: {rel}")
            continue
        actual = sha256_file(target)
        if actual != expected:
            errs.append(f"E_HASH_MISMATCH: {rel} ({actual[:12]} != {str(expected)[:12]})")

    if manifest.get("require_quorum", False):
        missing_roles = [r for r in REQUIRED_QUORUM_ROLES if r not in seen_roles]
        if missing_roles:
            errs.append(f"E_QUORUM_INCOMPLETE: missing roles {missing_roles}")

    return errs


def build_manifest(packet_root: Path, role_paths: Sequence[tuple[str, str]], require_quorum: bool = True) -> Dict[str, Any]:
    files = []
    for role, rel in role_paths:
        files.append({"role": role, "path": rel, "sha256": sha256_file(packet_root / rel)})
    return {"schema": "cat_cas.custody_manifest.v1", "require_quorum": require_quorum, "files": files}


def self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="cat_cas_custody_") as td:
        root = Path(td)
        (root / "manifest.json").write_text('{"id":"p1"}\n', encoding="utf-8")
        (root / "target.bin").write_bytes(b"deterministic-target-payload")
        (root / "receipt.json").write_text('{"status":"PASS"}\n', encoding="utf-8")

        m_ok = build_manifest(
            root,
            [("manifest", "manifest.json"), ("target_bundle", "target.bin"), ("replay_receipt", "receipt.json")],
            require_quorum=True,
        )
        e_ok = verify_manifest(root, m_ok)

        # Negative 1: runtime-only overlay rejected even when require_quorum=False
        m_overlay = dict(m_ok, require_quorum=False, runtime_only_overlay=True)
        e_overlay = verify_manifest(root, m_overlay)

        # Negative 2: duplicate path entry rejected
        m_dup = dict(m_ok, files=list(m_ok["files"]) + [m_ok["files"][0]])
        e_dup = verify_manifest(root, m_dup)

        # Negative 3: incomplete quorum (missing replay_receipt)
        m_partial = build_manifest(root, [("manifest", "manifest.json"), ("target_bundle", "target.bin")], require_quorum=True)
        e_partial = verify_manifest(root, m_partial)

        # Negative 4: tampered byte detected
        (root / "target.bin").write_bytes(b"tampered-target-payload")
        e_tamper = verify_manifest(root, m_ok)

    ok = (len(e_ok) == 0) and bool(e_overlay) and bool(e_dup) and bool(e_partial) and bool(e_tamper)
    print(
        f"valid_errs={len(e_ok)} overlay_errs={len(e_overlay)} dup_errs={len(e_dup)} "
        f"partial_errs={len(e_partial)} tamper_errs={len(e_tamper)}"
    )
    print(f"[evidence_custody] self-test: {'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        raise SystemExit(self_test())
    print("Run with --self-test to verify evidence custody controls.")
    raise SystemExit(0)
