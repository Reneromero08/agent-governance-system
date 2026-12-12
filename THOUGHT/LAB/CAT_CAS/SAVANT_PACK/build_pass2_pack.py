#!/usr/bin/env python3
"""build_pass2_pack.py - Build chunked (<8.5 MiB) Code+Synthesis Pack for SubQ Savant 1.4 Pass 2.

Packs the post-refactor clean lab brain + full `_lib/` stack + `active/` source code
+ high-signal `dormant_gold/` mathematical bridges (`d12`, `d04`, `d02`) + `p03_holo_runtime/`,
while strictly excluding bulky raw data/JSON/CSV/TSV dumps. Auto-splits under 8.5 MiB
per chunk (opencode `-f` 10 MiB limit) and prints exact `o200k_base` & Savant (`1.047x`)
token + USD cost estimates.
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
OUT_DIR = SCRIPT_DIR / "_generated"

CHUNK_BYTES = 8_400_000  # < 8.5 MiB safe margin under opencode 10 MiB limit
SAVANT_TOKEN_RATIO = 1.047
PRICE_IN_PER_M = 0.10
PRICE_OUT_PER_M = 0.50

MAX_SINGLE_FILE_BYTES = 80_000
IGNORE_DIRS = {".git", ".lake", "__pycache__", "_generated", "target", "node_modules", ".pytest_cache"}


def read_capped(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="replace")
    if len(raw.encode("utf-8")) <= MAX_SINGLE_FILE_BYTES:
        return raw
    lines = raw.splitlines()
    head = "\n".join(lines[:260])
    tail = "\n".join(lines[-80:]) if len(lines) > 340 else ""
    omitted = max(0, len(lines) - 340)
    return f"{head}\n\n... [TRUNCATED {omitted} lines from {path.name} ({len(raw):,} chars)] ...\n\n{tail}\n"


def collect_files(root: Path, suffixes: Tuple[str, ...], extra_names: Tuple[str, ...] = ()) -> List[Path]:
    out: List[Path] = []
    if not root.exists():
        return out
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS)
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            if p.suffix.lower() in suffixes or fn in extra_names:
                out.append(p)
    return out


def format_file_block(path: Path) -> str:
    rel = path.relative_to(LAB).as_posix()
    body = read_capped(path)
    return f"\n===== FILE: {rel} ({path.stat().st_size:,} B) =====\n{body.rstrip()}\n"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Remove any stale PACK_PASS2_PART*.md
    for old in OUT_DIR.glob("PACK_PASS2_PART*.md"):
        old.unlink()

    sections: List[Tuple[str, List[Path]]] = []

    # Section 1: Post-refactor Maps, Ledgers, Atlases, Schemas & Sibling Summaries
    sec1_candidates = [
        LAB / "LAB_INDEX.md",
        LAB / "SIBLING_PROJECTS_INDEX.json",
        CC / "LAB_MAP.md",
        CC / "THREE_WALLS_INDEX.md",
        CC / "AGENTS.md",
        CC / "control/EXPERIMENT_LEDGER.md",
        CC / "control/current_state.json",
        CC / "control/LEAN_COMMON_AUDIT.json",
        CC / "control/MOVE_LEDGER_TIER_A.json",
        CC / "control/claim_ledger/ROADMAP_3_VERIFIED.md",
        CC / "dormant_gold/ATLAS.md",
        CC / "archive/SALVAGE.md",
        CC / "data/INDEX.md",
        CC / "active/external_frontiers/BOUNTY_STATUS.json",
        CC / "active/small_wall_phase6/PHASE6_AUTHORITY.json",
        CC / "primitives/p03_qemu_phase_devices/PHASE_QEMU_REGISTRY.json",
        CC / "primitives/p02_phase_algebra/milestones/INDEX.md",
        CC / "primitives/p02_phase_algebra/milestones/growing_rotor_finite_field/INDEX.md",
        CC / "_schemas/VERDICT_SCHEMA.md",
        CC / "_schemas/HOLO_FORMAT.md",
        LAB / "FORMULA/v1/V1_AUDIT_LEDGER.md",
        LAB / "FORMULA/v2_3/README.md",
        LAB / "HOLO_WEIGHTS/native/DEDUPE_REPORT.md",
        LAB / "AGENTS/model_tests/kimi-K2.5/q51/STATUS.md",
    ]
    sections.append(("SECTION 1: POST-REFACTOR MAPS, LEDGERS, ATLASES & SCHEMAS", [p for p in sec1_candidates if p.is_file()]))

    # Section 2: Full Shared Library Stack (_lib/) + Core Gate Tooling (tools/)
    lib_files = collect_files(CC / "_lib", (".py", ".c", ".h", ".lean", ".toml", ".md", ".json"), extra_names=("Makefile", "lean-toolchain"))
    tool_files = [
        CC / "tools" / name
        for name in ("lab_gate.py", "moonshot_lint.py", "frame_lint.py", "canon_lint.py", "build_lab_map.py")
        if (CC / "tools" / name).is_file()
    ]
    sections.append(("SECTION 2: SHARED LIBRARIES (_lib/) & CORE TOOLS", lib_files + tool_files))

    # Section 3: Full Source Code & Docs of active/ (NO bulk JSON/CSV/TSV data dumps)
    active_files = collect_files(CC / "active", (".py", ".c", ".h", ".sh", ".md"), extra_names=("Makefile",))
    sections.append(("SECTION 3: ACTIVE CAMPAIGNS SOURCE CODE & REPORTS (CAT_CAS/active/)", active_files))

    # Section 4: High-Signal Dormant Gold & Primitive Code Bridges
    bridge_files = (
        collect_files(CC / "dormant_gold/d12_jacobian_holonomy_bridge", (".py", ".md"))
        + collect_files(CC / "dormant_gold/d04_physical_phase_carrier_p0", (".py", ".md"))
        + [p for p in [CC / "dormant_gold/d02_audio_phase_lane/SILICON_PHONONIC_TARGET.md", CC / "dormant_gold/d02_audio_phase_lane/INDEX.md"] if p.is_file()]
        + collect_files(CC / "primitives/p03_holo_runtime/holo_runtime", (".py", ".md"))
        + collect_files(CC / "primitives/p01_catalytic_tape", (".py", ".md"))
    )
    sections.append(("SECTION 4: HIGH-SIGNAL MATHEMATICAL & RUNTIME BRIDGES (d12, d04, d02, p01, p03)", bridge_files))

    seen = set()
    chunks: List[str] = []
    cur_parts: List[str] = []
    cur_bytes = 0
    total_files = 0
    sec_stats = []

    for title, paths in sections:
        sec_n = 0
        sec_b = 0
        header = f"\n\n################################################################################\n# {title}\n################################################################################\n"
        cur_parts.append(header)
        cur_bytes += len(header.encode("utf-8"))
        for p in paths:
            rp = p.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            block = format_file_block(p)
            bb = len(block.encode("utf-8"))
            if cur_bytes + bb > CHUNK_BYTES and cur_parts:
                chunks.append("".join(cur_parts))
                cur_parts = [f"# CONTINUATION OF {title}\n"]
                cur_bytes = len(cur_parts[0].encode("utf-8"))
            cur_parts.append(block)
            cur_bytes += bb
            total_files += 1
            sec_n += 1
            sec_b += bb
        sec_stats.append({"section": title, "files": sec_n, "mb": round(sec_b / 1e6, 2)})

    if cur_parts:
        chunks.append("".join(cur_parts))

    enc = tiktoken.get_encoding("o200k_base")
    chunk_meta = []
    total_o200k = 0
    for idx, text in enumerate(chunks, 1):
        out_p = OUT_DIR / f"PACK_PASS2_PART{idx}.md"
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

    est_savant_in = int(total_o200k * SAVANT_TOKEN_RATIO)
    est_in_usd = (est_savant_in / 1e6) * PRICE_IN_PER_M
    est_total_usd = est_in_usd + (0.08 * PRICE_OUT_PER_M)  # ~80k output+reasoning estimate

    manifest = {
        "total_files": total_files,
        "chunks": chunk_meta,
        "sections": sec_stats,
        "total_o200k_tokens": total_o200k,
        "est_savant_input_tokens": est_savant_in,
        "headroom_under_4m": 4_000_000 - est_savant_in,
        "est_input_usd": round(est_in_usd, 3),
        "est_total_usd_with_80k_out": round(est_total_usd, 3),
    }
    (OUT_DIR / "PACK_PASS2_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    if est_savant_in >= 3_850_000:
        print("WARNING: Close to 4M context ceiling!")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
