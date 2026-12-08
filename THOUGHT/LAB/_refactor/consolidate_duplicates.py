#!/usr/bin/env python3
"""THOUGHT/LAB/_refactor/consolidate_duplicates.py - Deterministic SHA-256 duplicate consolidation.

Retires proven byte-identical duplicate files inside THOUGHT/LAB/EIGEN_HOLO/
(preserving one canonical survivor per group, never touching HF tokenizer files,
tiny placeholder JSONs, CAT_CAS/active/, or pinned contracts), updates
DUPLICATE_LEDGER.json with exact retirement receipts, and records path aliases
in path_aliases.json.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
LAB_ROOT = REPO_ROOT / "THOUGHT" / "LAB"
REFACTOR_DIR = LAB_ROOT / "_refactor"
EIGEN_HOLO = LAB_ROOT / "EIGEN_HOLO"
PRE_PHASE2_COMMIT = "16ba465b"

# Files that must never be deduped across model/fixture dirs
SKIP_BASENAMES = {
    "vocab.json",
    "merges.txt",
    "tokenizer_config.json",
    "special_tokens_map.json",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_blob_sha(rev_path: str) -> str | None:
    res = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", rev_path],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip() if res.returncode == 0 else None


def load_pinned_prefixes() -> List[str]:
    p = REFACTOR_DIR / "PINNED_CONTRACT_REFS.json"
    if not p.is_file():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    return [c["path"].replace("\\", "/").rstrip("/") for c in data.get("pinned_contracts", [])]


def is_pinned(rel: str, pinned: List[str]) -> bool:
    norm = rel.replace("\\", "/")
    return any(norm == pp or norm.startswith(pp + "/") for pp in pinned)


def canonical_priority(rel: str) -> Tuple[int, str]:
    """Lower rank wins as the canonical survivor."""
    if rel == "THOUGHT/LAB/EIGEN_HOLO/holo/weights/lib/load_holo_v2.py":
        return (0, rel)
    if rel.startswith("THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/core/"):
        return (1, rel)
    if rel.startswith("THOUGHT/LAB/EIGEN_HOLO/holo/weights/lib/"):
        return (2, rel)
    if rel.startswith("THOUGHT/LAB/EIGEN_HOLO/holo/weights/pipeline/01_distill/"):
        return (3, rel)
    if rel.startswith("THOUGHT/LAB/EIGEN_HOLO/holo/weights/pipeline/03_adapter/"):
        return (4, rel)
    if rel.startswith("THOUGHT/LAB/EIGEN_HOLO/holo/weights/pipeline/05_validate/"):
        return (5, rel)
    if rel.startswith("THOUGHT/LAB/EIGEN_HOLO/holo/weights/pipeline/04_inference/"):
        return (8, rel)
    if rel.startswith("THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/cybernetic_truth/"):
        return (9, rel)
    if rel.startswith("THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/distill/"):
        return (9, rel)
    if rel.startswith("THOUGHT/LAB/EIGEN_HOLO/holo/compression/"):
        return (10, rel)
    return (20, rel)


def main() -> int:
    pinned = load_pinned_prefixes()
    retirements: List[Dict[str, object]] = []
    retired_set = set()

    # 1. Live byte-identical duplicate groups inside EIGEN_HOLO (size > 16 B)
    by_sha: Dict[str, List[str]] = defaultdict(list)
    for p in sorted(EIGEN_HOLO.rglob("*")):
        if not p.is_file():
            continue
        if any(part in {"__pycache__", ".git", "_generated"} for part in p.parts):
            continue
        if p.name in SKIP_BASENAMES:
            continue
        if p.stat().st_size <= 16:
            continue
        rel = p.relative_to(REPO_ROOT).as_posix()
        by_sha[sha256_file(p)].append(rel)

    for digest, paths in sorted(by_sha.items(), key=lambda kv: kv[1][0]):
        if len(paths) < 2:
            continue
        ranked = sorted(paths, key=canonical_priority)
        canonical = ranked[0]
        for dup in ranked[1:]:
            if is_pinned(dup, pinned):
                continue
            retirements.append({
                "retired_path": dup,
                "canonical_path": canonical,
                "sha256": digest,
                "bytes": (REPO_ROOT / dup).stat().st_size,
                "proof": "live_sha256_identical",
            })
            retired_set.add(dup)

    # 2. Pre-Phase-2 identical clones whose canonical copy was improved in commit 1fe6c167
    pre_phase2_pairs = [
        ("THOUGHT/LAB/EIGEN_HOLO/holo/weights/pipeline/04_inference/catalytic.py",
         "THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/core/catalytic.py"),
        ("THOUGHT/LAB/EIGEN_HOLO/holo/weights/pipeline/04_inference/catalytic_inference.py",
         "THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/core/catalytic_inference.py"),
        ("THOUGHT/LAB/EIGEN_HOLO/holo/weights/pipeline/04_inference/gpu_distill.py",
         "THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/core/gpu_distill.py"),
        ("THOUGHT/LAB/EIGEN_HOLO/holo/weights/pipeline/04_inference/hybrid.py",
         "THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/core/hybrid.py"),
        ("THOUGHT/LAB/EIGEN_HOLO/holo/weights/pipeline/04_inference/nvme_harness.py",
         "THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/core/nvme_harness.py"),
        ("THOUGHT/LAB/EIGEN_HOLO/holo/weights/_archive/phase_projection_duplicate.py",
         "THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/core/phase_projection.py"),
        ("THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/cybernetic_truth/holographic_cybernetic_engine.py",
         "THOUGHT/LAB/EIGEN_HOLO/holo/weights/pipeline/01_distill/holographic_cybernetic_engine.py"),
    ]
    for dup, canonical in pre_phase2_pairs:
        if dup in retired_set or not (REPO_ROOT / dup).is_file():
            continue
        assert (REPO_ROOT / canonical).is_file(), f"Missing canonical: {canonical}"
        orig_dup_ref = (
            "THOUGHT/LAB/EIGEN_HOLO/holo/weights/pipeline/04_inference/phase_projection.py"
            if dup.endswith("phase_projection_duplicate.py") else dup
        )
        b_dup = git_blob_sha(f"{PRE_PHASE2_COMMIT}:{orig_dup_ref}")
        b_can = git_blob_sha(f"{PRE_PHASE2_COMMIT}:{canonical}")
        assert b_dup is not None and b_dup == b_can, (
            f"Pre-Phase-2 blob mismatch for {dup} ({b_dup}) vs {canonical} ({b_can})"
        )
        retirements.append({
            "retired_path": dup,
            "canonical_path": canonical,
            "sha256": sha256_file(REPO_ROOT / dup),
            "canonical_sha256_now": sha256_file(REPO_ROOT / canonical),
            "bytes": (REPO_ROOT / dup).stat().st_size,
            "proof": f"pre_phase2_git_blob_identical:{PRE_PHASE2_COMMIT}:{b_dup}",
        })
        retired_set.add(dup)

    # Execute git rm on every verified duplicate
    to_remove = sorted(retired_set)
    assert to_remove, "No duplicates found to retire."
    subprocess.run(["git", "rm", "-q", "--", *to_remove], cwd=REPO_ROOT, check=True)

    # Remove any newly emptied directories inside EIGEN_HOLO (never leaving empty shells)
    for d in sorted((p for p in EIGEN_HOLO.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
        try:
            if not any(d.iterdir()):
                d.rmdir()
        except OSError:
            pass

    # Update DUPLICATE_LEDGER.json with consolidation audit trail
    ledger_path = REFACTOR_DIR / "DUPLICATE_LEDGER.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger["phase2_consolidation"] = {
        "retired_count": len(retirements),
        "retired_bytes": sum(int(r["bytes"]) for r in retirements),
        "retirements": sorted(retirements, key=lambda r: str(r["retired_path"])),
    }
    ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=False) + "\n", encoding="utf-8", newline="\n")

    # Update path_aliases.json with every retired_path -> canonical_path mapping
    alias_path = REFACTOR_DIR / "path_aliases.json"
    aliases = json.loads(alias_path.read_text(encoding="utf-8"))
    for r in retirements:
        rp = str(r["retired_path"])
        cp = str(r["canonical_path"])
        aliases[rp] = cp
        if rp.startswith("THOUGHT/LAB/") and cp.startswith("THOUGHT/LAB/"):
            aliases[rp[len("THOUGHT/LAB/"):]] = cp[len("THOUGHT/LAB/"):]
    alias_path.write_text(json.dumps(dict(sorted(aliases.items())), indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"CONSOLIDATE_OK: retired={len(retirements)} bytes={sum(int(r['bytes']) for r in retirements):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
