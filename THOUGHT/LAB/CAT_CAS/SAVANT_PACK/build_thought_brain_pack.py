#!/usr/bin/env python3
"""build_thought_brain_pack.py - Build chunked (<8.5 MiB) All-THOUGHT Brain Pack for SubQ Savant 1.4.

Covers ALL 19 projects across THOUGHT/LAB/ (11 projects) and THOUGHT/DEPRECATED/
(8 first-class peer projects staged there during rapid organization):
  - Section 1: Complete 19-project directory/size/file-count atlas
  - Section 2: CAT_CAS clean post-refactor brain (10 master maps/ledgers/atlases)
  - Section 3: ALL .md docs in the 10 non-CAT_CAS THOUGHT/LAB/ projects (incl. FORMULA v0..v4)
  - Section 4: ALL .md docs in all 8 THOUGHT/DEPRECATED/ projects
  - Section 5: Top 25-line headers/docstrings of ALL 2,194 code files across the 18 non-CAT_CAS projects

Auto-splits cleanly into <8.5 MiB chunks under SAVANT_PACK/_generated/PACK_THOUGHT_BRAIN_PART*.md
and prints exact o200k_base & calibrated Savant (1.047x) token/cost estimates.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Tuple

import tiktoken

SCRIPT_DIR = Path(__file__).resolve().parent
CC = SCRIPT_DIR.parent
LAB = CC.parent
THOUGHT = LAB.parent
OUT_DIR = SCRIPT_DIR / "_generated"

CHUNK_BYTES = 8_350_000  # < 8.5 MiB safe margin under opencode 10 MiB limit
SAVANT_TOKEN_RATIO = 1.047
PRICE_IN_PER_M = 0.10
PRICE_OUT_PER_M = 0.50

MAX_MD_BYTES = 80_000
CODE_HEADER_LINES = 25
CODE_SUFFIXES = {".py", ".c", ".h", ".rs", ".js", ".ts", ".lean", ".sh", ".toml", ".yaml", ".yml"}
IGNORE_DIRS = {".git", ".lake", "__pycache__", "_generated", "target", "node_modules", ".pytest_cache"}


def read_capped_md(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="replace")
    if len(raw.encode("utf-8")) <= MAX_MD_BYTES:
        return raw
    lines = raw.splitlines()
    head = "\n".join(lines[:250])
    tail = "\n".join(lines[-80:]) if len(lines) > 330 else ""
    omitted = max(0, len(lines) - 330)
    return f"{head}\n\n... [TRUNCATED {omitted} lines from {path.name} ({len(raw):,} chars)] ...\n\n{tail}\n"


def read_code_header(path: Path) -> str:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    head = "\n".join(lines[:CODE_HEADER_LINES])
    more = f"\n/* ... ({len(lines)} total lines) */" if len(lines) > CODE_HEADER_LINES else ""
    return head + more


def walk_project_files(proj_dir: Path) -> List[Path]:
    out: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(proj_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS)
        for fn in sorted(filenames):
            out.append(Path(dirpath) / fn)
    return out


def count_projects() -> int:
    """Count walkable project dirs under THOUGHT/LAB and THOUGHT/DEPRECATED."""
    total = 0
    for root_name in ("LAB", "DEPRECATED"):
        root = THOUGHT / root_name
        if root.is_dir():
            total += sum(1 for d in root.iterdir() if d.is_dir() and not d.name.startswith("."))
    return total


def build_atlas_section() -> str:
    lines = [
        "# SECTION 1: COMPLETE 19-PROJECT THOUGHT/ DIRECTORY & SIZE ATLAS",
        "",
        "Note: THOUGHT/DEPRECATED/ is NOT dead trash -- it was a rapid staging folder",
        "used during lab organization. Treat all 19 projects as first-class peers.",
        "",
        "| Root | Project | Total Files | Total MB | .md Files | Code Files | Top Subdirectories |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for root_name in ("LAB", "DEPRECATED"):
        root = THOUGHT / root_name
        if not root.is_dir():
            continue
        for sub in sorted(root.iterdir()):
            if not sub.is_dir() or sub.name.startswith("."):
                continue
            files = walk_project_files(sub)
            md_n = sum(1 for p in files if p.suffix.lower() == ".md")
            code_n = sum(1 for p in files if p.suffix.lower() in CODE_SUFFIXES)
            mb = sum(p.stat().st_size for p in files) / 1e6
            subdirs = sorted(d.name for d in sub.iterdir() if d.is_dir() and d.name not in IGNORE_DIRS and not d.name.startswith("."))
            sub_str = ", ".join(subdirs[:10]) + (f" (+{len(subdirs)-10})" if len(subdirs) > 10 else "")
            lines.append(f"| `THOUGHT/{root_name}` | `{sub.name}` | {len(files):,} | {mb:.2f} | {md_n:,} | {code_n:,} | {sub_str or '(flat)'} |")
    lines.append("")
    # Add sub-level tree of FORMULA and EIGEN_ALIGNMENT for clarity
    for label, pdir in [("LAB/FORMULA", LAB / "FORMULA"), ("DEPRECATED/EIGEN_ALIGNMENT", THOUGHT / "DEPRECATED/EIGEN_ALIGNMENT")]:
        if not pdir.is_dir():
            continue
        lines.append(f"## Subdirectory Breakdown: `THOUGHT/{label}`")
        for sub in sorted(pdir.iterdir()):
            if sub.is_dir() and sub.name not in IGNORE_DIRS:
                fs = walk_project_files(sub)
                mb = sum(p.stat().st_size for p in fs) / 1e6
                lines.append(f"- `{sub.name}/`: {len(fs):,} files ({mb:.2f} MB)")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("PACK_THOUGHT_BRAIN_PART*.md"):
        old.unlink()

    blocks: List[Tuple[str, str]] = []  # (section_label, text)

    # Section 1: Complete 19-project atlas
    blocks.append(("S1_ATLAS", build_atlas_section()))

    # Section 2: CAT_CAS clean post-refactor brain (10 master docs)
    cc_docs = [
        LAB / "LAB_INDEX.md",
        LAB / "SIBLING_PROJECTS_INDEX.json",
        CC / "LAB_MAP.md",
        CC / "THREE_WALLS_INDEX.md",
        CC / "AGENTS.md",
        CC / "control/EXPERIMENT_LEDGER.md",
        CC / "dormant_gold/ATLAS.md",
        CC / "archive/SALVAGE.md",
        CC / "_lib/README.md",
        CC / "active/external_frontiers/BOUNTY_STATUS.json",
        CC / "primitives/p03_qemu_phase_devices/PHASE_QEMU_REGISTRY.json",
    ]
    s2 = ["\n# SECTION 2: CAT_CAS CLEAN POST-REFACTOR BRAIN (ALREADY REFACTORED)\n"]
    for p in cc_docs:
        if p.is_file():
            rel = p.relative_to(THOUGHT).as_posix()
            s2.append(f"\n===== FILE: THOUGHT/{rel} ({p.stat().st_size:,} B) =====\n{read_capped_md(p).rstrip()}\n")
    blocks.append(("S2_CAT_CAS_BRAIN", "".join(s2)))

    # Section 3: ALL .md docs in the 10 non-CAT_CAS THOUGHT/LAB/ projects
    s3_count = 0
    blocks.append(("S3_HEADER", "\n# SECTION 3: ALL MARKDOWN DOCS IN NON-CAT_CAS THOUGHT/LAB/ PROJECTS (10 PROJECTS, INCL. FORMULA v0..v4)\n"))
    for sub in sorted(LAB.iterdir()):
        if not sub.is_dir() or sub.name.startswith(".") or sub.name == "CAT_CAS":
            continue
        for p in walk_project_files(sub):
            if p.suffix.lower() == ".md":
                rel = p.relative_to(THOUGHT).as_posix()
                blocks.append((f"S3_LAB_{sub.name}", f"\n===== FILE: THOUGHT/{rel} ({p.stat().st_size:,} B) =====\n{read_capped_md(p).rstrip()}\n"))
                s3_count += 1

    # Section 4: ALL .md docs in all 8 THOUGHT/DEPRECATED/ projects (if present)
    s4_count = 0
    blocks.append(("S4_HEADER", "\n# SECTION 4: ALL MARKDOWN DOCS IN THOUGHT/DEPRECATED/ (8 FIRST-CLASS PEER PROJECTS)\n"))
    dep_root = THOUGHT / "DEPRECATED"
    if dep_root.is_dir():
        for sub in sorted(dep_root.iterdir()):
            if not sub.is_dir() or sub.name.startswith("."):
                continue
            for p in walk_project_files(sub):
                if p.suffix.lower() == ".md":
                    rel = p.relative_to(THOUGHT).as_posix()
                    blocks.append((f"S4_DEP_{sub.name}", f"\n===== FILE: THOUGHT/{rel} ({p.stat().st_size:,} B) =====\n{read_capped_md(p).rstrip()}\n"))
                    s4_count += 1

    # Section 5: 25-line headers/docstrings of ALL code files across all 18 non-CAT_CAS projects
    s5_count = 0
    blocks.append(("S5_HEADER", "\n# SECTION 5: 25-LINE CODE HEADERS & DOCSTRINGS ACROSS ALL 18 NON-CAT_CAS PROJECTS\n"))
    for root_name, exclude in (("LAB", {"CAT_CAS"}), ("DEPRECATED", set())):
        root = THOUGHT / root_name
        if not root.is_dir():
            continue
        for sub in sorted(root.iterdir()):
            if not sub.is_dir() or sub.name.startswith(".") or sub.name in exclude:
                continue
            for p in walk_project_files(sub):
                if p.suffix.lower() in CODE_SUFFIXES:
                    rel = p.relative_to(THOUGHT).as_posix()
                    blocks.append((f"S5_CODE_{root_name}_{sub.name}", f"\n--- CODE HEADER: THOUGHT/{rel} ({p.stat().st_size:,} B) ---\n{read_code_header(p).rstrip()}\n"))
                    s5_count += 1

    # Pack into <8.5 MiB chunks cleanly
    chunks: List[str] = []
    cur: List[str] = []
    cur_bytes = 0
    for _, text in blocks:
        bb = len(text.encode("utf-8"))
        if cur_bytes + bb > CHUNK_BYTES and cur:
            chunks.append("".join(cur))
            cur = []
            cur_bytes = 0
        cur.append(text)
        cur_bytes += bb
    if cur:
        chunks.append("".join(cur))

    enc = tiktoken.get_encoding("o200k_base")
    chunk_meta = []
    total_o200k = 0
    for idx, text in enumerate(chunks, 1):
        out_p = OUT_DIR / f"PACK_THOUGHT_BRAIN_PART{idx}.md"
        out_p.write_text(text, encoding="utf-8")
        toks = len(enc.encode(text, disallowed_special=()))
        total_o200k += toks
        chunk_meta.append({
            "file": out_p.name,
            "path": str(out_p),
            "bytes": out_p.stat().st_size,
            "mb": round(out_p.stat().st_size / 1e6, 2),
            "o200k_tokens": toks,
        })

    est_savant = int(total_o200k * SAVANT_TOKEN_RATIO)
    est_in_usd = (est_savant / 1e6) * PRICE_IN_PER_M
    manifest = {
        "projects_covered": count_projects(),
        "cat_cas_master_docs": len([p for p in cc_docs if p.is_file()]),
        "non_cat_cas_lab_md_files": s3_count,
        "deprecated_md_files": s4_count,
        "code_header_files": s5_count,
        "chunks": chunk_meta,
        "total_o200k_tokens": total_o200k,
        "est_savant_input_tokens": est_savant,
        "headroom_under_4m": 4_000_000 - est_savant,
        "est_input_usd": round(est_in_usd, 3),
        "est_total_usd_with_100k_out": round(est_in_usd + 0.05, 3),
    }
    (OUT_DIR / "PACK_THOUGHT_BRAIN_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    if est_savant >= 3_800_000:
        print("ERROR: Pack exceeds safe 3.8M Savant token ceiling!")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
