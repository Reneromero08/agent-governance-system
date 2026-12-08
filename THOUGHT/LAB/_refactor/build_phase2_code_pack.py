#!/usr/bin/env python3
"""build_phase2_code_pack.py - Build Scoped Phase-2 Full-Code Savant Audit Pack.

Packs the exact post-merge high-risk code recommended by Savant Section 6.4:
  - Section 1: Post-merge maps, cards, _lib/, _schemas/, and hardcoded-path audit
  - Section 2: EIGEN_HOLO/ Python bindings, alignment libs, .holo codecs & pipelines (NO vendored qgt_lib/src C)
  - Section 3: FORMULA/active/v2_3/_meta/*.py + FORMULA/_lib/spc/
  - Section 4: AGENTS/ & ORACLE/ integration-seam Python modules

Auto-splits <8.5 MiB per chunk and prints exact calibrated Savant token/cost estimates.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Tuple

import tiktoken

REFACTOR_DIR = Path(__file__).resolve().parent
LAB = REFACTOR_DIR.parent
REPO = LAB.parent.parent
OUT_DIR = LAB / "CAT_CAS/SAVANT_PACK/_generated"

CHUNK_BYTES = 8_350_000
SAVANT_TOKEN_RATIO = 1.047
MAX_FILE_BYTES = 100_000
IGNORE_DIRS = {".git", "__pycache__", "_generated", "_archive", "target", "node_modules"}


def read_capped(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="replace")
    if len(raw.encode("utf-8")) <= MAX_FILE_BYTES:
        return raw
    lines = raw.splitlines()
    return "\n".join(lines[:300]) + f"\n\n# ... [TRUNCATED {len(lines)-380} lines] ...\n\n" + "\n".join(lines[-80:]) + "\n"


def glob_py(root: Path) -> List[Path]:
    out: List[Path] = []
    if not root.exists():
        return out
    for dp, dn, fn in os.walk(root):
        dn[:] = sorted(d for d in dn if d not in IGNORE_DIRS)
        for f in sorted(fn):
            if f.endswith(".py"):
                out.append(Path(dp) / f)
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("PACK_PHASE2_CODE_PART*.md"):
        old.unlink()

    sections: List[Tuple[str, List[Path]]] = []

    # Section 1: Post-merge structural truth, _lib/, _schemas/, cards, hardcoded-path audit
    sec1: List[Path] = [
        LAB / "LAB_INDEX.md",
        LAB / "_refactor/ABSORPTION_LEDGER.json",
        LAB / "_refactor/PINNED_CONTRACT_REFS.json",
        LAB / "_refactor/path_aliases.json",
        LAB / "FORMULA/FORMULA_MAP.md",
        REPO / "LAW/CONTRACTS/_runs/refactor_thought/import_and_paths_audit.json",
    ]
    sec1.extend(sorted(LAB.glob("_lib/*.py")))
    sec1.extend(sorted(LAB.glob("_schemas/*.md")))
    for rel_card in [
        "CAT_CAS", "ORACLE", "FORMULA",
        "EIGEN_HOLO/eigen_buddy", "EIGEN_HOLO/holo",
        "AGENTS/commonsense", "AGENTS/feral_resident", "AGENTS/cat_chat",
        "AGENTS/turbo_swarm", "AGENTS/model_tests", "AGENTS/market_bot",
    ]:
        sec1.append(LAB / rel_card / "PROJECT_CARD.json")
    sections.append(("SECTION 1: POST-MERGE STRUCTURE, SHARED _LIB, SCHEMAS & HARDCODED-PATH AUDIT", [p for p in sec1 if p.is_file()]))

    # Section 2: EIGEN_HOLO live Python bindings, alignment libs, .holo codecs & pipelines
    sec2: List[Path] = []
    for sub in [
        LAB / "_lib/qgt_lib/python",
        LAB / "EIGEN_HOLO/eigen_buddy/_lib",
        LAB / "EIGEN_HOLO/eigen_buddy/core",
        LAB / "EIGEN_HOLO/eigen_buddy/feral",
        LAB / "EIGEN_HOLO/eigen_buddy/vector_communication/lib",
        LAB / "EIGEN_HOLO/holo/pipeline",
        LAB / "EIGEN_HOLO/holo/compression/image",
        LAB / "EIGEN_HOLO/holo/compression/llm_spectral",
        LAB / "EIGEN_HOLO/holo/weights/pipeline",
        LAB / "EIGEN_HOLO/holo/weights/lib",
    ]:
        sec2.extend(glob_py(sub))
    for top_py in [LAB / "EIGEN_HOLO/holo/compression/holo_core.py"]:
        if top_py.is_file():
            sec2.append(top_py)
    sections.append(("SECTION 2: PILLAR P3 (EIGEN_HOLO/) LIVE PYTHON CODE, BINDINGS & CODECS", sec2))

    # Section 3: FORMULA active v2_3 validator/meta + _lib/spc/
    sec3: List[Path] = (
        glob_py(LAB / "FORMULA/active/v2_3/_meta")
        + [p for p in [LAB / "FORMULA/active/v2_3/_meta/RUNBOOK.md", LAB / "FORMULA/active/v2_3/_meta/VERDICT_SCHEMA.md"] if p.is_file()]
        + glob_py(LAB / "FORMULA/_lib")
    )
    sections.append(("SECTION 3: PILLAR P2 (FORMULA/) ACTIVE v2_3 GATE CODE & _LIB/SPC", sec3))

    # Section 4: AGENTS/ & ORACLE/ integration-seam modules
    seam_candidates = [
        LAB / "AGENTS/cat_chat/catalytic_chat/context_partitioner.py",
        LAB / "AGENTS/cat_chat/catalytic_chat/auto_context_manager.py",
        LAB / "AGENTS/cat_chat/catalytic_chat/hierarchy_retriever.py",
        LAB / "AGENTS/cat_chat/catalytic_chat/bundle.py",
        LAB / "AGENTS/cat_chat/catalytic_chat/receipt.py",
        LAB / "AGENTS/feral_resident/cognition/vector_brain.py",
        LAB / "AGENTS/feral_resident/cognition/native_eigen_reasoner.py",
        LAB / "AGENTS/feral_resident/memory/geometric_memory.py",
        LAB / "AGENTS/feral_resident/memory/e_graph.py",
        LAB / "AGENTS/feral_resident/collective/swarm_coordinator.py",
        LAB / "AGENTS/commonsense/resolver.py",
        LAB / "AGENTS/commonsense/translate.py",
        LAB / "AGENTS/model_tests/scripts/tool_executor_v2.py",
        LAB / "AGENTS/turbo_swarm/models_beta/swarm_orchestrator_caddy_deluxe.py",
        LAB / "AGENTS/turbo_swarm/models_beta/swarm_orchestrator_professional.py",
        LAB / "ORACLE/visualizer/server.py",
        LAB / "ORACLE/visualizer/launch_server.py",
    ]
    sec4 = [p for p in seam_candidates if p.is_file()]
    sec4.extend(glob_py(LAB / "AGENTS/commonsense/bridge"))
    sec4.extend(glob_py(LAB / "AGENTS/market_bot/core"))
    sec4.extend(glob_py(LAB / "ORACLE/engines"))
    sections.append(("SECTION 4: PILLAR P4 (AGENTS/) & ORACLE/ INTEGRATION SEAM MODULES", sec4))

    seen = set()
    chunks: List[str] = []
    cur: List[str] = []
    cur_bytes = 0
    sec_stats = []
    total_files = 0

    for title, paths in sections:
        hdr = f"\n\n################################################################################\n# {title}\n################################################################################\n"
        cur.append(hdr)
        cur_bytes += len(hdr.encode("utf-8"))
        sn = sb = 0
        for p in paths:
            rp = p.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            rel = p.relative_to(REPO).as_posix()
            blk = f"\n===== FILE: {rel} ({p.stat().st_size:,} B) =====\n{read_capped(p).rstrip()}\n"
            bb = len(blk.encode("utf-8"))
            if cur_bytes + bb > CHUNK_BYTES and cur:
                chunks.append("".join(cur))
                cur = [f"# CONTINUATION OF {title}\n"]
                cur_bytes = len(cur[0].encode("utf-8"))
            cur.append(blk)
            cur_bytes += bb
            total_files += 1
            sn += 1
            sb += bb
        sec_stats.append({"section": title, "files": sn, "mb": round(sb / 1e6, 2)})
    if cur:
        chunks.append("".join(cur))

    enc = tiktoken.get_encoding("o200k_base")
    chunk_meta = []
    total_o200k = 0
    for idx, text in enumerate(chunks, 1):
        out_p = OUT_DIR / f"PACK_PHASE2_CODE_PART{idx}.md"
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
    manifest = {
        "total_files": total_files,
        "sections": sec_stats,
        "chunks": chunk_meta,
        "total_o200k_tokens": total_o200k,
        "est_savant_input_tokens": est_savant,
        "headroom_under_4m": 4_000_000 - est_savant,
        "est_input_usd": round((est_savant / 1e6) * 0.10, 3),
    }
    (OUT_DIR / "PACK_PHASE2_CODE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
