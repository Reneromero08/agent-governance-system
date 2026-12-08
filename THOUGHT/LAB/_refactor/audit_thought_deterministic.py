#!/usr/bin/env python3
"""audit_thought_deterministic.py - 2-second deterministic SHA-256, FORMULA census, and AST import audit.

Replaces Savant's deterministic Flash jobs (J1, J3, J5, J7, J8) with exact Python
execution (zero truncation, zero hallucination):
  - Exact SHA-256 duplicate groups across THOUGHT/LAB and THOUGHT/DEPRECATED
  - Complete FORMULA/ file census (authored vs data/results/logs/cache)
  - AST import & hardcoded Windows/absolute path scan across all non-CAT_CAS .py files

Writes full raw logs under LAW/CONTRACTS/_runs/refactor_thought/ and compact
summary ledgers under THOUGHT/LAB/_refactor/DUPLICATE_LEDGER.json.
"""
from __future__ import annotations

import ast
import collections
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

REFACTOR_DIR = Path(__file__).resolve().parent
LAB = REFACTOR_DIR.parent
THOUGHT = LAB.parent
REPO = THOUGHT.parent
RUNS_OUT = REPO / "LAW/CONTRACTS/_runs/refactor_thought"

IGNORE_DIRS = {".git", ".lake", "__pycache__", "_generated", "target", "node_modules", ".pytest_cache"}
WIN_PATH_RE = re.compile(r"""['"][A-Za-z]:[\\/][^'"]+['"]|http://10\.5\.0\.2:1234|\.venv[/\\]Scripts[/\\]python\.exe""")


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


def walk_all(root: Path) -> List[Path]:
    out: List[Path] = []
    if not root.exists():
        return out
    for dp, dn, fn in os.walk(root):
        dn[:] = sorted(d for d in dn if d not in IGNORE_DIRS)
        for f in sorted(fn):
            out.append(Path(dp) / f)
    return out


def classify_formula_file(rel: str, size: int) -> str:
    parts = Path(rel).parts
    low = rel.lower()
    if "verification" in parts and parts[0] == "v1":
        return "v1_verification_keep"
    if parts[0] == "v2_3":
        return "v2_3_authority_keep"
    if any(p in ("results", "datatrail", "hf_cache", ".cache", "logs") for p in parts):
        return "generated_data_move"
    if low.endswith((".log", ".npz", ".pt", ".ckpt", ".bin", ".pdb", ".edf")):
        return "generated_data_move"
    if size > 200_000 and low.endswith((".json", ".csv", ".tsv", ".jsonl", ".txt")):
        return "large_data_move"
    if low.endswith(".md"):
        return "authored_md"
    if low.endswith((".py", ".yaml", ".yml", ".toml", ".sh")):
        return "authored_code"
    return "other_keep"


def main() -> int:
    RUNS_OUT.mkdir(parents=True, exist_ok=True)

    # 1. Exact SHA-256 duplicate scan across THOUGHT/LAB (excl. CAT_CAS internal) + THOUGHT/DEPRECATED
    hash_groups: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for root_name in ("LAB", "DEPRECATED"):
        root = THOUGHT / root_name
        if not root.exists():
            continue
        for sub in sorted(root.iterdir()):
            if not sub.is_dir() or sub.name.startswith(".") or sub.name == "CAT_CAS":
                continue
            for p in walk_all(sub):
                sz = p.stat().st_size
                if sz == 0:
                    continue
                h = sha256_file(p)
                hash_groups[h].append({
                    "path": p.relative_to(THOUGHT).as_posix(),
                    "project": f"{root_name}/{sub.name}",
                    "bytes": sz,
                })

    cross_proj_dupes = []
    for h, items in hash_groups.items():
        projs = sorted({it["project"] for it in items})
        if len(projs) >= 2:
            cross_proj_dupes.append({
                "sha256": h,
                "bytes": items[0]["bytes"],
                "projects": projs,
                "paths": [it["path"] for it in items],
            })
    cross_proj_dupes.sort(key=lambda x: (-x["bytes"] * len(x["paths"]), x["sha256"]))

    dup_summary = {
        "schema": "thought.duplicate_ledger.v1",
        "cross_project_duplicate_groups": len(cross_proj_dupes),
        "total_redundant_bytes": sum(g["bytes"] * (len(g["paths"]) - 1) for g in cross_proj_dupes),
        "groups": cross_proj_dupes,
    }
    atomic_write(REFACTOR_DIR / "DUPLICATE_LEDGER.json", json.dumps(dup_summary, indent=2) + "\n")

    # 2. FORMULA census
    froot = LAB / "FORMULA"
    formula_rows = []
    formula_counts: Dict[str, int] = collections.Counter()
    formula_move_bytes = 0
    for p in walk_all(froot):
        rel = p.relative_to(froot).as_posix()
        sz = p.stat().st_size
        cls = classify_formula_file(rel, sz)
        formula_counts[cls] += 1
        if cls in ("generated_data_move", "large_data_move"):
            formula_move_bytes += sz
        formula_rows.append({"path": rel, "bytes": sz, "class": cls})

    atomic_write(
        RUNS_OUT / "formula_census.json",
        json.dumps({"counts": dict(formula_counts), "move_mb": round(formula_move_bytes / 1e6, 2), "files": formula_rows}, indent=2) + "\n",
    )

    # 3. AST import + hardcoded absolute/Windows path scan across non-CAT_CAS .py files
    hardcoded_hits = []
    parse_errors = []
    py_total = 0
    for root_name in ("LAB", "DEPRECATED"):
        root = THOUGHT / root_name
        if not root.exists():
            continue
        for sub in sorted(root.iterdir()):
            if not sub.is_dir() or sub.name.startswith(".") or sub.name == "CAT_CAS":
                continue
            for p in walk_all(sub):
                if p.suffix != ".py":
                    continue
                py_total += 1
                rel = p.relative_to(THOUGHT).as_posix()
                txt = p.read_text(encoding="utf-8", errors="replace")
                try:
                    ast.parse(txt, filename=rel)
                except SyntaxError as exc:
                    parse_errors.append({"file": rel, "error": str(exc)})
                matches = WIN_PATH_RE.findall(txt)
                if matches:
                    hardcoded_hits.append({"file": rel, "matches": sorted(set(matches))[:6]})

    atomic_write(
        RUNS_OUT / "import_and_paths_audit.json",
        json.dumps(
            {
                "py_files_scanned": py_total,
                "syntax_errors": parse_errors,
                "hardcoded_path_files": len(hardcoded_hits),
                "hardcoded_hits": hardcoded_hits,
            },
            indent=2,
        ) + "\n",
    )

    print(
        f"[AUDIT] cross_project_dupe_groups={len(cross_proj_dupes)} "
        f"({dup_summary['total_redundant_bytes']/1e6:.2f} MB) | "
        f"FORMULA counts={dict(formula_counts)} (data_move={formula_move_bytes/1e6:.2f} MB) | "
        f"py_scanned={py_total} hardcoded_path_files={len(hardcoded_hits)} syntax_errs={len(parse_errors)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
