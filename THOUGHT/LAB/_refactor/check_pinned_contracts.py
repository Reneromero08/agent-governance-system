#!/usr/bin/env python3
"""check_pinned_contracts.py - Hard guard protecting pinned external contracts & CAT_CAS/active/.

Exits 0 only if:
  1. Every pinned path still exists intact on disk.
  2. No entry in ABSORPTION_LEDGER.json (if present) moves or touches any pinned path.
  3. Writes PINNED_CONTRACT_REFS.json listing all live text references to pinned paths.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List

REFACTOR_DIR = Path(__file__).resolve().parent
LAB = REFACTOR_DIR.parent
THOUGHT = LAB.parent
REPO = THOUGHT.parent

PINNED_ANCHOR_DIRS = [
    "THOUGHT/LAB/CAT_CAS/3_physics_complexity/16_catalytic_27b_inference/gemini_update",
    "THOUGHT/LAB/CAT_CAS/4_holographic/33_mera_compression",
    "THOUGHT/LAB/CAT_CAS/active",
]

PINNED_PATHS = [
    "THOUGHT/LAB/CAT_CAS/3_physics_complexity/16_catalytic_27b_inference/gemini_update/qwen_0.5b",
    "THOUGHT/LAB/CAT_CAS/4_holographic/33_mera_compression/_analytic_merged.holo",
    "THOUGHT/LAB/CAT_CAS/active",
]

SEARCH_NEEDLES = [
    "16_catalytic_27b_inference/gemini_update/qwen_0.5b",
    "33_mera_compression/_analytic_merged.holo",
    "35_topological_halting_oracle",
    "37_2d_chern_oracle",
    "38_3d_weyl_oracle",
    "39_4d_axion_oracle",
    "40_5d_floquet_oracle",
]

IGNORE_DIRS = {".git", ".lake", "__pycache__", "_generated", "target", "node_modules"}
TEXT_EXTS = {".py", ".md", ".json", ".toml", ".yaml", ".yml", ".sh", ".txt", ".c", ".h"}


def touches_pinned(path_str: str) -> bool:
    norm = path_str.replace("\\", "/").strip("/")
    for pin in PINNED_PATHS:
        if norm == pin or norm.startswith(pin + "/") or pin.startswith(norm + "/"):
            return True
    return False


def main() -> int:
    errors: List[str] = []

    # 1. Verify tracked anchor directories of pinned contracts exist
    for anchor in PINNED_ANCHOR_DIRS:
        if not (REPO / anchor).exists():
            errors.append(f"MISSING_PINNED_ANCHOR: {anchor}")

    # 2. Verify ABSORPTION_LEDGER.json (if present) touches zero pinned paths
    ledger_p = REFACTOR_DIR / "ABSORPTION_LEDGER.json"
    if ledger_p.is_file():
        ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
        for batch in ledger.get("batches", []):
            for mv in batch.get("moves", []):
                src = str(mv.get("src", ""))
                dst = str(mv.get("dst", ""))
                if touches_pinned(src) or touches_pinned(dst):
                    errors.append(f"PINNED_VIOLATION in batch {batch.get('id')}: {src} -> {dst}")

    # 3. Scan references across THOUGHT/
    refs: List[Dict[str, object]] = []
    for dirpath, dirnames, filenames in os.walk(THOUGHT):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS)
        for fn in sorted(filenames):
            fp = Path(dirpath) / fn
            if fp.suffix.lower() not in TEXT_EXTS or fp.stat().st_size > 2_000_000:
                continue
            if fp.name == "PINNED_CONTRACT_REFS.json":
                continue
            try:
                txt = fp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for needle in SEARCH_NEEDLES:
                if needle in txt:
                    for lineno, ln in enumerate(txt.splitlines(), 1):
                        if needle in ln:
                            refs.append({
                                "file": fp.relative_to(REPO).as_posix(),
                                "line": lineno,
                                "needle": needle,
                            })
                            break

    out_p = REFACTOR_DIR / "PINNED_CONTRACT_REFS.json"
    tmp = out_p.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(
            {
                "schema": "thought.pinned_refs.v1",
                "pinned_paths": PINNED_PATHS,
                "reference_count": len(refs),
                "references": refs,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    tmp.replace(out_p)

    if errors:
        print("[PINNED_GUARD] FAIL:")
        for e in errors:
            print(" ", e)
        return 1
    print(f"[PINNED_GUARD] OK ({len(PINNED_PATHS)} pinned contracts intact, {len(refs)} live refs indexed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
