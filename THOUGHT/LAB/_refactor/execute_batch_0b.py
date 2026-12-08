#!/usr/bin/env python3
"""execute_batch_0b.py - 100% SHA-256 verified absorption of ALL 8 THOUGHT/DEPRECATED/ projects into THOUGHT/LAB/.

Copies EVERY file from THOUGHT/DEPRECATED/ into its exact Savant+Architect target
home under THOUGHT/LAB/, verifies 100% SHA-256 byte equality on every single file
(fail-closed: asserts zero unmapped files!), records all mappings in
THOUGHT/LAB/_refactor/ABSORPTION_LEDGER.json and path_aliases.json, and leaves
THOUGHT/DEPRECATED/ ready for clean removal (`git rm -r THOUGHT/DEPRECATED`) in
the paired MAIN commit.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

REFACTOR_DIR = Path(__file__).resolve().parent
LAB = REFACTOR_DIR.parent
THOUGHT = LAB.parent
REPO = THOUGHT.parent
DEP = THOUGHT / "DEPRECATED"

IGNORE_DIRS = {".git", "__pycache__", ".pytest_cache"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def map_deprecated_file(rel_from_dep: Path) -> Path:
    """Map every file under THOUGHT/DEPRECATED/<proj>/... to its exact THOUGHT/LAB/... destination."""
    parts = rel_from_dep.parts
    proj = parts[0]
    rest = Path(*parts[1:]) if len(parts) > 1 else Path()

    if proj == "EIGEN_ALIGNMENT":
        sub = parts[1] if len(parts) > 1 else ""
        tail = Path(*parts[2:]) if len(parts) > 2 else Path()
        if sub == "qgt_lib":
            return LAB / "_lib/qgt_lib" / tail
        if sub == "lib":
            return LAB / "EIGEN_HOLO/eigen_buddy/_lib/alignment" / tail
        if sub == "vector-communication":
            return LAB / "EIGEN_HOLO/eigen_buddy/vector_communication" / tail
        if sub in ("cli", "benchmarks", "tests", "receipts", "experiments"):
            return LAB / "EIGEN_HOLO/eigen_buddy/alignment" / sub / tail
        if len(parts) == 2:
            renames = {"README.md": "ALIGNMENT_README.md", "CHANGELOG.md": "ALIGNMENT_CHANGELOG.md"}
            return LAB / "EIGEN_HOLO/eigen_buddy/docs" / renames.get(sub, sub)
        return LAB / "EIGEN_HOLO/eigen_buddy/alignment" / rest

    if proj == "VECTOR_ELO":
        if rest.as_posix() == "experiments/invariant_search.py":
            return LAB / "EIGEN_HOLO/eigen_buddy/_lib/invariant_search.py"
        return LAB / "EIGEN_HOLO/eigen_buddy/docs/vector_elo" / rest

    if proj == "TINY_COMPRESS":
        sub = parts[1] if len(parts) > 1 else ""
        tail = Path(*parts[2:]) if len(parts) > 2 else Path()
        if sub == "canon-symbol":
            return LAB / "FORMULA/_lib/spc/canon_symbol" / tail
        if sub == "holographic-image":
            return LAB / "EIGEN_HOLO/holo/compression/image" / tail
        if sub == "llm-spectral":
            return LAB / "EIGEN_HOLO/holo/compression/llm_spectral" / tail
        if sub in ("extensions", "roadmaps"):
            return LAB / "EIGEN_HOLO/holo/compression" / sub / tail
        if len(parts) == 2 and sub.endswith(".md"):
            return LAB / "EIGEN_HOLO/holo/compression/docs" / sub
        return LAB / "EIGEN_HOLO/holo/compression" / rest

    if proj == "COMPRESSION":
        return LAB / "FORMULA/baselines/compression_phase5" / rest

    if proj == "CAT_CHAT":
        sub = parts[1] if len(parts) > 1 else ""
        tail = Path(*parts[2:]) if len(parts) > 2 else Path()
        if sub == "compass_agi":
            return LAB / "AGENTS/market_bot/compass_agi" / tail
        return LAB / "AGENTS/cat_chat" / rest

    if proj == "FERAL_RESIDENT":
        return LAB / "AGENTS/feral_resident" / rest

    if proj == "LIL_Q":
        return LAB / "AGENTS/commonsense/evidence/lil_q" / rest

    if proj == "MCP_EXPERIMENTAL":
        return LAB / "_archive/mcp_experimental" / rest

    raise ValueError(f"Unmapped THOUGHT/DEPRECATED project: {proj} ({rel_from_dep})")


def main() -> int:
    if not DEP.exists():
        print("[Batch 0B] THOUGHT/DEPRECATED already absent.")
        return 0

    src_files: List[Path] = []
    for dp, dn, fn in os.walk(DEP):
        dn[:] = sorted(d for d in dn if d not in IGNORE_DIRS)
        for f in sorted(fn):
            if f.endswith(".pyc"):
                continue
            src_files.append(Path(dp) / f)

    by_proj_counts: Dict[str, int] = collections.Counter()
    by_proj_bytes: Dict[str, int] = collections.Counter()
    file_records: List[Dict[str, object]] = []
    collisions: List[str] = []

    for src in src_files:
        rel_dep = src.relative_to(DEP)
        dst = map_deprecated_file(rel_dep)
        h_src = sha256_file(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            h_dst = sha256_file(dst)
            if h_dst != h_src:
                collisions.append(f"{src.relative_to(REPO)} -> {dst.relative_to(REPO)}")
                continue
        else:
            shutil.copy2(src, dst)
        h_verify = sha256_file(dst)
        assert h_verify == h_src, f"SHA-256 verification failed: {src} -> {dst}"

        proj = rel_dep.parts[0]
        sz = src.stat().st_size
        by_proj_counts[proj] += 1
        by_proj_bytes[proj] += sz
        file_records.append({
            "src": src.relative_to(REPO).as_posix(),
            "dst": dst.relative_to(REPO).as_posix(),
            "bytes": sz,
            "sha256": h_src,
        })

    if collisions:
        raise RuntimeError(f"Destination collisions detected ({len(collisions)}): {collisions[:5]}")
    assert len(file_records) == len(src_files), f"Missed files: {len(file_records)} != {len(src_files)}"

    # Update path_aliases.json with directory-level DEPRECATED -> LAB mappings
    alias_path = REFACTOR_DIR / "path_aliases.json"
    aliases = json.loads(alias_path.read_text(encoding="utf-8")) if alias_path.is_file() else {}
    dir_aliases = {
        "THOUGHT/DEPRECATED/EIGEN_ALIGNMENT/qgt_lib": "THOUGHT/LAB/_lib/qgt_lib",
        "THOUGHT/DEPRECATED/EIGEN_ALIGNMENT/lib": "THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/_lib/alignment",
        "THOUGHT/DEPRECATED/EIGEN_ALIGNMENT/vector-communication": "THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/vector_communication",
        "THOUGHT/DEPRECATED/EIGEN_ALIGNMENT": "THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/alignment",
        "THOUGHT/DEPRECATED/VECTOR_ELO/experiments/invariant_search.py": "THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/_lib/invariant_search.py",
        "THOUGHT/DEPRECATED/VECTOR_ELO": "THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/docs/vector_elo",
        "THOUGHT/DEPRECATED/TINY_COMPRESS/canon-symbol": "THOUGHT/LAB/FORMULA/_lib/spc/canon_symbol",
        "THOUGHT/DEPRECATED/TINY_COMPRESS/holographic-image": "THOUGHT/LAB/EIGEN_HOLO/holo/compression/image",
        "THOUGHT/DEPRECATED/TINY_COMPRESS/llm-spectral": "THOUGHT/LAB/EIGEN_HOLO/holo/compression/llm_spectral",
        "THOUGHT/DEPRECATED/TINY_COMPRESS": "THOUGHT/LAB/EIGEN_HOLO/holo/compression",
        "THOUGHT/DEPRECATED/COMPRESSION": "THOUGHT/LAB/FORMULA/baselines/compression_phase5",
        "THOUGHT/DEPRECATED/CAT_CHAT/compass_agi": "THOUGHT/LAB/AGENTS/market_bot/compass_agi",
        "THOUGHT/DEPRECATED/CAT_CHAT": "THOUGHT/LAB/AGENTS/cat_chat",
        "THOUGHT/DEPRECATED/FERAL_RESIDENT": "THOUGHT/LAB/AGENTS/feral_resident",
        "THOUGHT/DEPRECATED/LIL_Q": "THOUGHT/LAB/AGENTS/commonsense/evidence/lil_q",
        "THOUGHT/DEPRECATED/MCP_EXPERIMENTAL": "THOUGHT/LAB/_archive/mcp_experimental",
    }
    aliases.update(dir_aliases)
    atomic_write(alias_path, json.dumps(dict(sorted(aliases.items())), indent=2) + "\n")

    # Record in ABSORPTION_LEDGER.json
    ledger_path = REFACTOR_DIR / "ABSORPTION_LEDGER.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.is_file() else {
        "schema": "thought.absorption.v1",
        "batches": [],
    }
    ledger["batches"] = [b for b in ledger.get("batches", []) if b.get("id") != "0B"]
    ledger["batches"].append({
        "id": "0B",
        "description": "100% SHA-256 verified absorption of all 8 THOUGHT/DEPRECATED/ projects into THOUGHT/LAB/ (ready for complete git rm -r THOUGHT/DEPRECATED in paired MAIN commit)",
        "total_files_verified": len(file_records),
        "total_mb": round(sum(by_proj_bytes.values()) / 1e6, 2),
        "by_project": {p: {"files": by_proj_counts[p], "mb": round(by_proj_bytes[p] / 1e6, 2)} for p in sorted(by_proj_counts)},
        "moves": [{"src": k, "dst": v} for k, v in sorted(dir_aliases.items())],
    })
    atomic_write(ledger_path, json.dumps(ledger, indent=2) + "\n")

    print(f"[Batch 0B] COMPLETE: {len(file_records)}/{len(src_files)} files SHA-256 verified across 8 projects ({sum(by_proj_bytes.values())/1e6:.2f} MB).")
    for p in sorted(by_proj_counts):
        print(f"  {p:20s}: {by_proj_counts[p]:4d} files ({by_proj_bytes[p]/1e6:5.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
