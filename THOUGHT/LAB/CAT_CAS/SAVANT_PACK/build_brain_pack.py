#!/usr/bin/env python3
"""build_brain_pack.py - Deterministic Whole-Lab Cartographer and Savant Pack builder.

Builds a high-density, deduplicated synthesis pack (PACK_BRAIN.md) covering the
entire THOUGHT/LAB/ intellectual surface (including deprecated/, archive/, and
_scratch/ prose + code docstrings + Lean theorem signatures) sized safely inside
SubQ Savant's 4M-token context window.

Also emits machine-readable inventory artifacts under SAVANT_PACK/_generated/:
  - PACK_BRAIN.md         Whole-lab synthesis + Layer-0 refactor context pack
  - LAB_ATLAS.md          Standalone compact directory + token map
  - LEAN_INDEX.md         Standalone Lean 4 theorem/lemma signature index
  - FILE_INDEX.tsv        Deterministic per-file inventory (path, class, bytes, tokens, sha256)
  - PACK_MANIFEST.json    Exact token budget breakdown

Usage:
  python3 THOUGHT/LAB/CAT_CAS/SAVANT_PACK/build_brain_pack.py
  python3 THOUGHT/LAB/CAT_CAS/SAVANT_PACK/build_brain_pack.py --max-tokens 3200000
"""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
import os
import re
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import tiktoken
except ImportError as exc:
    raise SystemExit("tiktoken is required for exact token budgeting") from exc

ENC = tiktoken.get_encoding("o200k_base")

SCRIPT_DIR = Path(__file__).resolve().parent
CAT_CAS_ROOT = SCRIPT_DIR.parent
LAB_ROOT = CAT_CAS_ROOT.parent
OUT_DIR = SCRIPT_DIR / "_generated"

IGNORE_DIRS = {
    ".lake",
    "__pycache__",
    ".git",
    "target",
    ".pytest_cache",
    ".venv",
    ".venv-cuda",
    "node_modules",
    "_generated",
    "SAVANT_PACK",
}

BIN_EXTS = {
    ".bin", ".exe", ".png", ".jpg", ".jpeg", ".gif", ".wav", ".mp3", ".mp4",
    ".pyc", ".pyo", ".zip", ".tar", ".gz", ".xz", ".bz2", ".pack", ".idx",
    ".so", ".dll", ".dylib", ".o", ".a", ".pdf", ".olean", ".ilean", ".wasm",
    ".pt", ".pth", ".ckpt", ".npy", ".npz", ".parquet", ".db", ".sqlite",
    ".sqlite3", ".ico", ".ttf", ".woff", ".woff2", ".bmp", ".webp", ".efi",
    ".elf", ".rom", ".img", ".qcow2", ".iso", ".dat", ".raw", ".out", ".obj",
    ".lib", ".pdb", ".class", ".jar", ".c128le", ".f64le", ".holo", ".safetensors",
}
DATA_EXTS = {".tsv", ".csv", ".jsonl", ".json", ".log", ".sha256", ".cnf", ".lock"}
CODE_EXTS = {".py", ".c", ".h", ".cpp", ".hpp", ".rs", ".sh"}
DOC_EXTS = {".md", ".rst", ".tex"}
ARCHIVE_MARKERS = {"deprecated", "archive", "_archive", "_scratch", "cold_archive"}
GENERATED_MARKERS = {"generated_source", "source_snapshot"}

LEAN_DECL_RE = re.compile(
    r"^\s*(?:private\s+|protected\s+|noncomputable\s+|partial\s+|unsafe\s+)*"
    r"(theorem|lemma|axiom|structure|inductive|class|abbrev|def)\s+([^\s:(]+)(.*)$"
)
C_SIG_RE = re.compile(
    r"^(?:static\s+|inline\s+|extern\s+|const\s+|unsigned\s+|struct\s+)*"
    r"[A-Za-z_][A-Za-z0-9_*\s]{1,40}\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^;]{0,120}\)\s*\{?\s*$"
)
RS_SIG_RE = re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?(?:fn|struct|enum|trait)\s+[A-Za-z_][^{;]{0,120}")


def count_tokens(text: str) -> int:
    return len(ENC.encode(text, disallowed_special=()))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def is_scaffold(path: Path) -> bool:
    name = path.name
    ext = path.suffix.lower()
    if name.startswith("qualify_") and ext == ".sh":
        return True
    if name.endswith("_oracle.py") or "_separate_reference" in name or "_reference." in name:
        return True
    return False


def classify_file(rel: Path) -> str:
    parts = set(rel.parts[:-1])
    ext = rel.suffix.lower()
    if ext in BIN_EXTS:
        return "binary"
    if parts & GENERATED_MARKERS:
        return "generated_or_snapshot"
    if ext in DATA_EXTS:
        return "data_dump"
    if ext == ".lean":
        return "lean_proof"
    if ext in DOC_EXTS:
        return "doc_archived" if (parts & ARCHIVE_MARKERS) else "doc"
    if ext == ".txt":
        return "txt_note"
    if ext in CODE_EXTS:
        if parts & ARCHIVE_MARKERS:
            return "code_archived"
        if is_scaffold(rel):
            return "code_scaffold"
        return "code_core"
    return "other_text"


def extract_lean_signatures(path: Path, max_decls: int = 120) -> List[str]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    decls: List[str] = []
    # Grab leading module doc comment if present
    header_notes: List[str] = []
    in_block = False
    for line in lines[:40]:
        s = line.strip()
        if s.startswith("/-"):
            in_block = True
        if in_block:
            if s and not s.startswith("/-") and not s.startswith("-/"):
                header_notes.append(s[:140])
            if "-/" in s:
                in_block = False
                break
        elif s.startswith("--"):
            header_notes.append(s[2:].strip()[:140])
    if header_notes:
        decls.append("  // " + " | ".join(header_notes[:3]))

    i = 0
    n = len(lines)
    decl_count = 0
    while i < n:
        m = LEAN_DECL_RE.match(lines[i])
        if m:
            kind, name, rest = m.group(1), m.group(2), m.group(3).strip()
            # Keep theorems/lemmas/axioms; skip helper defs/structures to keep index tight
            if kind in {"theorem", "lemma", "axiom"} or (kind in {"structure", "inductive"} and decl_count < 6):
                sig = f"{kind} {name} {rest}".strip()
                # If signature continues to next line before ':=', grab up to 2 continuation lines
                j = i + 1
                while j < min(n, i + 3) and ":=" not in sig and "where" not in sig:
                    nxt = lines[j].strip()
                    if not nxt or nxt.startswith("--"):
                        break
                    sig += " " + nxt
                    j += 1
                # Strip proof body after ':='
                if ":=" in sig:
                    sig = sig.split(":=", 1)[0].strip()
                decls.append("  - " + sig[:220])
                decl_count += 1
                if decl_count >= max_decls:
                    decls.append(f"  - ... (truncated at {max_decls} decls)")
                    break
        i += 1
    return decls


def extract_code_digest(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    ext = path.suffix.lower()
    out: List[str] = []
    if ext == ".py":
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(text)
            doc = ast.get_docstring(tree)
            if doc:
                doc_lines = [ln.strip() for ln in doc.splitlines() if ln.strip()][:5]
                out.append("  doc: " + " | ".join(doc_lines)[:280])
            sigs: List[str] = []
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    sigs.append(f"class {node.name}")
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = [a.arg for a in node.args.args[:4]]
                    sigs.append(f"def {node.name}({', '.join(args)})")
            if sigs:
                out.append("  api: " + "; ".join(sigs[:8])[:220])
        except SyntaxError:
            head = [ln.strip() for ln in text.splitlines()[:12] if ln.strip()]
            if head:
                out.append("  head: " + " | ".join(head[:5])[:300])
    elif ext in {".c", ".h", ".cpp", ".hpp"}:
        comments = [ln.strip() for ln in text.splitlines()[:25] if ln.strip().startswith(("//", "/*", "*"))][:5]
        if comments:
            out.append("  doc: " + " | ".join(comments)[:320])
        sigs = [ln.strip()[:100] for ln in text.splitlines() if C_SIG_RE.match(ln)][:10]
        if sigs:
            out.append("  api: " + "; ".join(sigs)[:360])
    elif ext == ".rs":
        comments = [ln.strip() for ln in text.splitlines()[:20] if ln.strip().startswith(("//!", "///", "//"))][:5]
        if comments:
            out.append("  doc: " + " | ".join(comments)[:320])
        sigs = [ln.strip()[:100] for ln in text.splitlines() if RS_SIG_RE.match(ln)][:10]
        if sigs:
            out.append("  api: " + "; ".join(sigs)[:360])
    else:
        head = [ln.strip() for ln in text.splitlines()[:15] if ln.strip().startswith("#")][:5]
        if head:
            out.append("  doc: " + " | ".join(head)[:300])
    return "\n".join(out)


def extract_md_digest(text: str, max_chars: int = 1800) -> str:
    """High-density digest for FORMULA files: headings + key verdict/summary paragraphs."""
    lines = text.splitlines()
    picked: List[str] = []
    total = 0
    # Always capture title + headings + first 12 non-empty prose lines + verdict/conclusion lines
    prose_kept = 0
    verdict_mode = False
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        is_heading = s.startswith("#")
        low = s.lower()
        if is_heading:
            verdict_mode = any(k in low for k in ("summary", "verdict", "conclusion", "result", "finding", "status", "answer", "tl;dr", "takeaway", "key", "open", "wall", "bridge"))
            picked.append(s[:160])
            total += len(s) + 1
        elif prose_kept < 8 or verdict_mode or any(k in low for k in ("status:", "verdict:", "result:", "claim:", "ceiling:", "conclusion:", "frame:", "carrier:", "branch_status:")):
            picked.append(s[:220])
            total += len(s) + 1
            prose_kept += 1
        if total >= max_chars:
            picked.append("... [digest truncated]")
            break
    return "\n".join(picked)


def shrink_large_markdown(text: str, max_tokens: int) -> Tuple[str, bool]:
    """If a single giant rolling log exceeds max_tokens, keep head + all headings + tail."""
    toks = count_tokens(text)
    if toks <= max_tokens:
        return text, False
    lines = text.splitlines()
    # Keep first 180 lines, all headings + key status lines in middle, and last 260 lines
    head = lines[:180]
    tail = lines[-260:] if len(lines) > 440 else []
    mid_lines = lines[180:-260] if len(lines) > 440 else []
    mid_kept = [
        ln for ln in mid_lines
        if ln.lstrip().startswith("#")
        or any(k in ln for k in ("VERDICT", "STATUS", "PASS", "FAIL", "CLOSED", "OPEN", "CROSSED", "PRUNED", "FINDING", "WALL"))
    ][:400]
    combined = (
        "\n".join(head)
        + f"\n\n<!-- MIDDLE CONDENSED ({len(mid_lines)} lines -> {len(mid_kept)} heading/verdict lines; original {toks:,d} tokens) -->\n\n"
        + "\n".join(mid_kept)
        + "\n\n<!-- TAIL (MOST RECENT ENTRIES) -->\n\n"
        + "\n".join(tail)
    )
    return combined, True


def main() -> int:
    parser = argparse.ArgumentParser(description="Build deterministic Whole-Lab Brain Pack for SubQ Savant.")
    parser.add_argument("--max-tokens", type=int, default=3_200_000, help="Target max o200k_base tokens for PACK_BRAIN.md (default: 3,200,000).")
    parser.add_argument("--max-single-md", type=int, default=45_000, help="Condense any single .md file above this token threshold (default: 45,000).")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Pass 1: Inventory every file in THOUGHT/LAB
    records = []
    dir_stats: Dict[str, Dict[str, int]] = collections.defaultdict(
        lambda: {"files": 0, "bytes": 0, "doc_tok": 0, "code_tok": 0, "lean_tok": 0, "dump_bytes": 0, "arch_flag": 0}
    )
    dirs_with_md = set()
    hash_to_paths: Dict[str, List[str]] = collections.defaultdict(list)
    class_summary: Dict[str, List[int]] = collections.defaultdict(lambda: [0, 0, 0])  # files, bytes, tokens

    for dirpath, dirnames, filenames in os.walk(LAB_ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS)
        rel_dir = Path(dirpath).relative_to(LAB_ROOT)
        rel_dir_str = "." if str(rel_dir) == "." else rel_dir.as_posix()
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            rel = rel_dir / fn
            rel_str = rel.as_posix()
            try:
                raw = p.read_bytes()
            except OSError:
                continue
            sz = len(raw)
            cls = classify_file(rel)
            digest = sha256_bytes(raw) if cls not in {"binary", "data_dump"} or sz < 2_000_000 else f"size:{sz}"

            toks = 0
            if cls in {"doc", "doc_archived"}:
                text = raw.decode("utf-8", errors="replace")
                toks = count_tokens(text)
                dirs_with_md.add(rel_dir_str)
            elif cls in {"code_core", "code_archived", "code_scaffold"}:
                toks = max(1, sz // 4)
            elif cls == "lean_proof":
                toks = max(1, int(sz / 2.3))
            elif cls == "data_dump":
                toks = max(1, int(sz / 2.5))
            elif cls in {"txt_note", "other_text", "generated_or_snapshot"}:
                toks = max(1, sz // 4)

            records.append((p, rel, rel_str, cls, sz, toks, digest))
            if cls in {"doc", "doc_archived", "code_core", "code_archived", "generated_or_snapshot"}:
                hash_to_paths[digest].append(rel_str)

            class_summary[cls][0] += 1
            class_summary[cls][1] += sz
            class_summary[cls][2] += toks

            # Roll up into atlas key (depth 7 inside 50_phase_bm_cpu, depth 3 elsewhere)
            parts = rel.parts[:-1]
            if not parts:
                akey = "<LAB_ROOT>"
            elif len(parts) >= 3 and parts[0] == "CAT_CAS" and parts[1] == "7_decoder" and parts[2] == "50_phase_bm_cpu":
                akey = "/".join(parts[: min(len(parts), 9)])
            else:
                akey = "/".join(parts[: min(len(parts), 3)])
            st = dir_stats[akey]
            st["files"] += 1
            st["bytes"] += sz
            if cls in {"doc", "doc_archived"}:
                st["doc_tok"] += toks
            elif cls in {"code_core", "code_archived", "code_scaffold"}:
                st["code_tok"] += toks
            elif cls == "lean_proof":
                st["lean_tok"] += toks
            elif cls == "data_dump":
                st["dump_bytes"] += sz
            if set(parts) & ARCHIVE_MARKERS:
                st["arch_flag"] = 1

    # Emit FILE_INDEX.tsv
    tsv_lines = ["path\tclass\tbytes\ttokens\tsha256"]
    for _, _, rel_str, cls, sz, toks, digest in records:
        tsv_lines.append(f"{rel_str}\t{cls}\t{sz}\t{toks}\t{digest[:16]}")
    atomic_write_text(OUT_DIR / "FILE_INDEX.tsv", "\n".join(tsv_lines) + "\n")

    # Section 1: LAB_ATLAS.md
    atlas_lines = [
        "# SECTION 1: COMPLETE THOUGHT/LAB DIRECTORY & TOKEN ATLAS",
        "",
        "Columns: `files | doc_tok | code_tok_est | lean_tok_est | dump_MB | flags | path`",
        "",
        "```text",
    ]
    for akey in sorted(dir_stats.keys()):
        st = dir_stats[akey]
        if st["doc_tok"] == 0 and st["code_tok"] == 0 and st["lean_tok"] == 0 and st["dump_bytes"] < 1_000_000:
            continue
        flags = []
        if st["arch_flag"]:
            flags.append("ARCHIVE/DEPRECATED")
        if st["files"] >= 200 and st["code_tok"] > 200_000:
            flags.append("FLAT_OR_HEAVY")
        if st["dump_bytes"] >= 10_000_000:
            flags.append("DATA_HEAVY")
        if "source_snapshot" in akey or "generated_source" in akey:
            flags.append("SNAPSHOT/GEN")
        fstr = ",".join(flags) if flags else "-"
        atlas_lines.append(
            f"{st['files']:5d} | {st['doc_tok']:8,d} | {st['code_tok']:8,d} | {st['lean_tok']:9,d} | "
            f"{st['dump_bytes']/1e6:6.1f}MB | {fstr:18s} | {akey}"
        )
    atlas_lines.append("```")
    atlas_text = "\n".join(atlas_lines) + "\n"
    atomic_write_text(OUT_DIR / "LAB_ATLAS.md", atlas_text)

    # Section 2: LEAN_INDEX.md
    lean_lines = [
        "# SECTION 2: LEAN 4 FORMALIZATION SIGNATURE INDEX",
        "",
        "Compresses all 273 `.lean` proof files (~22.03M tokens) into exact module headers + theorem/lemma/structure signatures.",
        "",
    ]
    lean_count = 0
    for p, rel, rel_str, cls, sz, _, _ in records:
        if cls != "lean_proof":
            continue
        decls = extract_lean_signatures(p, max_decls=40)
        lean_count += 1
        lean_lines.append(f"### {rel_str} ({sz/1e3:.1f} KB)")
        if decls:
            lean_lines.extend(decls)
        else:
            lean_lines.append("  - (no top-level theorem/lemma declarations parsed)")
    lean_text = "\n".join(lean_lines) + "\n"
    atomic_write_text(OUT_DIR / "LEAN_INDEX.md", lean_text)

    # Section 3: Deprecated/Archive Code + Orphan Code-Only Directories Digest
    code_digest_lines = [
        "# SECTION 3: DEPRECATED / ARCHIVED CODE & ORPHAN CODE-ONLY FILE DIGEST",
        "",
        "Covers every unique `.py/.c/.h/.rs/.sh` file inside `deprecated/`, `archive/`, `_scratch/`,",
        "plus code files in directories with NO `.md` report, so undocumented ideas are never invisible.",
        "",
    ]
    seen_code_hashes = set()
    code_digest_count = 0
    for p, rel, rel_str, cls, sz, _, digest in records:
        if cls not in {"code_archived", "code_core"}:
            continue
        rel_dir_str = "." if str(rel.parent) == "." else rel.parent.as_posix()
        include_reason = None
        if cls == "code_archived":
            include_reason = "ARCHIVED_CODE"
        elif rel_dir_str not in dirs_with_md and rel.parts[0] != "FORMULA":
            include_reason = "ORPHAN_NO_MD"
        if not include_reason:
            continue
        if digest in seen_code_hashes:
            continue
        seen_code_hashes.add(digest)
        dupes = [x for x in hash_to_paths.get(digest, []) if x != rel_str]
        body = extract_code_digest(p)
        if not body and sz < 300:
            continue
        code_digest_count += 1
        dupe_note = f" [+{len(dupes)} identical copies]" if dupes else ""
        code_digest_lines.append(f"### [{include_reason}] {rel_str} ({sz/1e3:.1f} KB){dupe_note}")
        if body:
            code_digest_lines.append(body)
    code_digest_text = "\n".join(code_digest_lines) + "\n"

    # Section 4 & 5 & 6: Deduplicated Markdown across CAT_CAS, 10 siblings, and FORMULA
    seen_md_hashes: Dict[str, str] = {}
    cat_cas_md_blocks: List[str] = [
        "# SECTION 4: ALL UNIQUE MARKDOWN PROSE IN CAT_CAS (INCLUDING DEPRECATED & ARCHIVE)",
        "",
    ]
    sibling_md_blocks: List[str] = [
        "# SECTION 5: ALL UNIQUE MARKDOWN PROSE IN OTHER THOUGHT/LAB PROJECTS (NON-FORMULA)",
        "",
    ]
    formula_md_blocks: List[str] = [
        "# SECTION 6: FORMULA PROJECT IDEA DIGEST (690 MARKDOWN FILES CONDENSED)",
        "",
    ]

    dupe_pointers: List[str] = []
    condensed_files: List[Tuple[str, int, int]] = []
    stats = {
        "cat_cas_md_included": 0,
        "cat_cas_md_dupes_skipped": 0,
        "sibling_md_included": 0,
        "formula_md_full": 0,
        "formula_md_digested": 0,
    }

    # Prioritize canonical paths before source_snapshot/generated_source when deduplicating
    md_records = [r for r in records if r[3] in {"doc", "doc_archived"} or (r[3] == "generated_or_snapshot" and r[1].suffix.lower() in DOC_EXTS)]
    md_records.sort(key=lambda r: (1 if r[3] == "generated_or_snapshot" else 0, len(r[1].parts), r[2]))

    formula_full_budget = 100_000
    formula_full_used = 0

    for p, rel, rel_str, cls, sz, raw_toks, digest in md_records:
        if digest in seen_md_hashes:
            stats["cat_cas_md_dupes_skipped"] += 1
            dupe_pointers.append(f"- `{rel_str}` == `{seen_md_hashes[digest]}`")
            continue
        # Skip non-canonical source_snapshot copies even if slightly older versions of a file already included?
        # No: only skip exact SHA-256 duplicates OR explicit source_snapshot copies of giant >15K docs
        if cls == "generated_or_snapshot" and raw_toks > 15_000:
            stats["cat_cas_md_dupes_skipped"] += 1
            dupe_pointers.append(f"- `{rel_str}` [skipped large source_snapshot copy, {raw_toks:,d} tok]")
            continue

        seen_md_hashes[digest] = rel_str
        text = p.read_text(encoding="utf-8", errors="replace")
        proj = rel.parts[0] if len(rel.parts) > 1 else "<LAB_ROOT>"

        if proj == "FORMULA":
            # Full text for top-level / summary / README docs up to budget, high-density digest for the rest
            is_top_formula = len(rel.parts) <= 3 or rel.name.upper() in {
                "README.MD", "INDEX.MD", "SUMMARY.MD", "MASTER_REPORT.MD", "ROADMAP.MD", "AGENTS.MD"
            }
            if is_top_formula and formula_full_used + raw_toks <= formula_full_budget:
                formula_md_blocks.append(f"\n---\n## FILE: {rel_str} [{cls}, {raw_toks:,d} tok]\n\n{text}\n")
                formula_full_used += raw_toks
                stats["formula_md_full"] += 1
            else:
                dig = extract_md_digest(text, max_chars=900)
                formula_md_blocks.append(f"\n### {rel_str} ({raw_toks:,d} tok)\n{dig}\n")
                stats["formula_md_digested"] += 1
            continue

        # Condense giant rolling logs > args.max_single_md
        final_text, was_condensed = shrink_large_markdown(text, args.max_single_md)
        if was_condensed:
            new_toks = count_tokens(final_text)
            condensed_files.append((rel_str, raw_toks, new_toks))
        tag = f"{cls}, {raw_toks:,d} tok" + (" -> condensed" if was_condensed else "")
        block = f"\n---\n## FILE: {rel_str} [{tag}]\n\n{final_text}\n"
        if proj == "CAT_CAS":
            cat_cas_md_blocks.append(block)
            stats["cat_cas_md_included"] += 1
        else:
            sibling_md_blocks.append(block)
            stats["sibling_md_included"] += 1

    # Assemble sections and measure exact tokens per section
    sec1 = atlas_text
    sec2 = lean_text
    sec3 = code_digest_text
    sec4 = "".join(cat_cas_md_blocks)
    sec5 = "".join(sibling_md_blocks)
    sec6 = "".join(formula_md_blocks)

    t1 = count_tokens(sec1)
    t2 = count_tokens(sec2)
    t3 = count_tokens(sec3)
    t4 = count_tokens(sec4)
    t5 = count_tokens(sec5)
    t6 = count_tokens(sec6)

    # Trim FORMULA digest or Lean index gently if total exceeds max_tokens
    overhead = 8_000
    total_est = overhead + t1 + t2 + t3 + t4 + t5 + t6
    trim_notes: List[str] = []

    if total_est > args.max_tokens:
        # First tighten FORMULA digest
        excess = total_est - args.max_tokens
        if t6 > 80_000:
            keep_ratio = max(0.25, (t6 - excess) / t6)
            cut_chars = int(len(sec6) * keep_ratio)
            sec6 = sec6[:cut_chars] + "\n\n[FORMULA digest trimmed to respect token budget; full FORMULA pack buildable separately]\n"
            t6 = count_tokens(sec6)
            trim_notes.append(f"Trimmed Section 6 (FORMULA digest) to {t6:,d} tokens.")
            total_est = overhead + t1 + t2 + t3 + t4 + t5 + t6

    if total_est > args.max_tokens and t2 > 50_000:
        excess = total_est - args.max_tokens
        keep_ratio = max(0.35, (t2 - excess) / t2)
        cut_chars = int(len(sec2) * keep_ratio)
        sec2 = sec2[:cut_chars] + "\n\n[Lean signature index trimmed; full index saved in LEAN_INDEX.md]\n"
        t2 = count_tokens(sec2)
        trim_notes.append(f"Trimmed Section 2 (Lean index) to {t2:,d} tokens.")
        total_est = overhead + t1 + t2 + t3 + t4 + t5 + t6

    # Build Section 0 Manifest
    sec0_lines = [
        "# PACK_BRAIN: WHOLE-LAB SYNTHESIS & LAYER-0 REFACTOR PACK",
        "",
        "Scope: Complete `THOUGHT/LAB/` intellectual surface (post-merge `main`), including `deprecated/`,",
        "`archive/`, and `_scratch/` prose + code digests + Lean 4 theorem signatures.",
        "Excluded ONLY: raw numeric dumps (`.tsv/.json/.jsonl/.log`), binaries, `.lake` caches, and exact/snapshot duplicates.",
        "",
        "## Exact Token Budget (o200k_base)",
        "",
        "| Section | Contents | Exact Tokens |",
        "| :--- | :--- | ---: |",
        f"| Section 1 | Complete Directory & Token Atlas | {t1:,d} |",
        f"| Section 2 | Lean 4 Theorem Signature Index ({lean_count} files) | {t2:,d} |",
        f"| Section 3 | Deprecated/Archive & Orphan Code Digests ({code_digest_count} files) | {t3:,d} |",
        f"| Section 4 | All Unique `CAT_CAS` Markdown ({stats['cat_cas_md_included']} files, incl. deprecated/archive) | {t4:,d} |",
        f"| Section 5 | All Unique Sibling Lab Markdown ({stats['sibling_md_included']} files, 10 projects) | {t5:,d} |",
        f"| Section 6 | `FORMULA` Idea Digest ({stats['formula_md_full']} full + {stats['formula_md_digested']} digested) | {t6:,d} |",
        "",
        "## Deduplication & Condensation Log",
        f"- Exact / snapshot duplicate `.md` files skipped: {stats['cat_cas_md_dupes_skipped']}",
    ]
    if condensed_files:
        sec0_lines.append("- Giant rolling logs condensed (head + headings/verdicts + tail):")
        for path_s, old_t, new_t in condensed_files:
            sec0_lines.append(f"  - `{path_s}`: {old_t:,d} -> {new_t:,d} tokens")
    if trim_notes:
        sec0_lines.extend(f"- {n}" for n in trim_notes)
    if dupe_pointers:
        sec0_lines.append("\n### Skipped Duplicate Pointers (first 40)")
        sec0_lines.extend(dupe_pointers[:40])
    sec0 = "\n".join(sec0_lines) + "\n\n"

    full_pack = "\n\n".join([sec0, sec1, sec2, sec3, sec4, sec5, sec6]) + "\n"
    final_tokens = count_tokens(full_pack)
    pack_path = OUT_DIR / "PACK_BRAIN.md"
    atomic_write_text(pack_path, full_pack)

    # Also emit <8.5 MiB chunks for opencode run -f (which caps single files at 10 MiB)
    max_chunk_bytes = 8_500_000
    chunk_paths: List[str] = []
    lines = full_pack.splitlines(keepends=True)
    cur: List[str] = []
    cur_bytes = 0
    idx = 1
    for ln in lines:
        b = len(ln.encode("utf-8"))
        if cur and cur_bytes + b > max_chunk_bytes:
            cp = OUT_DIR / f"PACK_BRAIN_PART{idx}.md"
            atomic_write_text(cp, "".join(cur))
            chunk_paths.append(str(cp.relative_to(LAB_ROOT)))
            idx += 1
            cur = [f"# PACK_BRAIN (CONTINUED - PART {idx})\n\n"]
            cur_bytes = len(cur[0].encode("utf-8"))
        cur.append(ln)
        cur_bytes += b
    if cur:
        cp = OUT_DIR / f"PACK_BRAIN_PART{idx}.md"
        atomic_write_text(cp, "".join(cur))
        chunk_paths.append(str(cp.relative_to(LAB_ROOT)))

    manifest = {
        "pack_path": str(pack_path.relative_to(LAB_ROOT)),
        "chunk_paths": chunk_paths,
        "size_bytes": pack_path.stat().st_size,
        "exact_tokens_o200k": final_tokens,
        "share_of_4m_pct": round(final_tokens / 4_000_000 * 100, 2),
        "headroom_4m_tokens": 4_000_000 - final_tokens,
        "sections": {
            "manifest": count_tokens(sec0),
            "atlas": t1,
            "lean_index": t2,
            "code_digest": t3,
            "cat_cas_md": t4,
            "sibling_md": t5,
            "formula_digest": t6,
        },
        "stats": stats,
        "condensed_files": condensed_files,
        "class_summary": {
            k: {"files": v[0], "bytes": v[1], "tokens_est": v[2]}
            for k, v in sorted(class_summary.items())
        },
    }
    atomic_write_text(OUT_DIR / "PACK_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")

    print(f"Wrote {pack_path} ({pack_path.stat().st_size/1e6:.2f} MB)")
    print(f"Exact tokens (o200k_base): {final_tokens:,d} ({final_tokens/4e6*100:.1f}% of 4M, headroom {4_000_000 - final_tokens:,d})")
    for k, v in manifest["sections"].items():
        print(f"  {k:16s}: {v:10,d} tok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
