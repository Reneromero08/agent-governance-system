#!/usr/bin/env python3
"""execute_batch_0a.py - Deterministic Batch 0A: pure THOUGHT/LAB 5-door restructure.

Executes all LAB-internal git mv operations cleanly (ZERO touches to CAT_CAS/
or THOUGHT/DEPRECATED/), separates FORMULA bulk data dumps into FORMULA/data/,
and writes path_aliases.json + ABSORPTION_LEDGER.json.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

REFACTOR_DIR = Path(__file__).resolve().parent
LAB = REFACTOR_DIR.parent
THOUGHT = LAB.parent
REPO = THOUGHT.parent
CENSUS_PATH = REPO / "LAW/CONTRACTS/_runs/refactor_thought/formula_census.json"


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


def git_mv(src: Path, dst: Path, moves_log: List[Dict[str, str]], aliases: Dict[str, str]) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_rel = src.relative_to(REPO).as_posix()
    dst_rel = dst.relative_to(REPO).as_posix()
    res = subprocess.run(["git", "mv", src_rel, dst_rel], cwd=str(REPO), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"git mv failed: {src_rel} -> {dst_rel}\n{res.stderr}")
    moves_log.append({"src": src_rel, "dst": dst_rel})
    aliases[src_rel] = dst_rel
    if src_rel.startswith("THOUGHT/LAB/") and dst_rel.startswith("THOUGHT/LAB/"):
        aliases[src_rel[len("THOUGHT/LAB/"):]] = dst_rel[len("THOUGHT/LAB/"):]
    return True


def prune_empty_dirs(root: Path) -> None:
    if not root.exists():
        return
    for dp, _, _ in os.walk(root, topdown=False):
        p = Path(dp)
        try:
            if not any(p.iterdir()):
                p.rmdir()
        except OSError:
            pass


def main() -> int:
    moves: List[Dict[str, str]] = []
    aliases: Dict[str, str] = {}
    alias_path = REFACTOR_DIR / "path_aliases.json"
    if alias_path.is_file():
        aliases = json.loads(alias_path.read_text(encoding="utf-8"))

    # =========================================================================
    # 1. FORMULA data separation (from deterministic formula_census.json)
    # =========================================================================
    froot = LAB / "FORMULA"
    data_rows = []
    data_moved = 0
    data_bytes = 0
    if CENSUS_PATH.is_file():
        census = json.loads(CENSUS_PATH.read_text(encoding="utf-8"))
        for row in census.get("files", []):
            if row.get("class") not in ("generated_data_move", "large_data_move"):
                continue
            rel = row["path"]
            src = froot / rel
            if not src.is_file():
                continue
            # Check if tracked by git; if tracked, git mv; if untracked, shutil move
            dst = froot / "data" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            h = sha256_file(src)
            sz = src.stat().st_size
            chk = subprocess.run(["git", "ls-files", "--error-unmatch", str(src.relative_to(REPO))], cwd=str(REPO), capture_output=True)
            if chk.returncode == 0:
                git_mv(src, dst, moves, aliases)
            else:
                src.replace(dst)
            assert sha256_file(dst) == h
            data_moved += 1
            data_bytes += sz
            ver = Path(rel).parts[0]
            data_rows.append({"version": ver, "original_path": rel, "bytes": sz, "sha256": h[:16], "class": row["class"]})

        # Prune now-empty results/datatrail dirs inside FORMULA versions
        for sub in ("v0", "v1", "v2", "v2_2", "v3", "v4"):
            prune_empty_dirs(froot / sub)

    # Write FORMULA/data/INDEX.md
    by_ver: Dict[str, Tuple[int, int]] = collections.defaultdict(lambda: (0, 0))
    for r in data_rows:
        c, b = by_ver[r["version"]]
        by_ver[r["version"]] = (c + 1, b + r["bytes"])
    idx_lines = [
        "# `FORMULA/data/` Bulk & Generated Results Index",
        "",
        f"Separated **{data_moved}** generated/large run artifacts (**{data_bytes/1e6:.2f} MB**) from authored",
        "code and reports (`v1/verification/` and `active/v2_3/` preserved 100% intact).",
        "",
        "| Version | Files | Size (MB) |",
        "| :--- | ---: | ---: |",
    ]
    for v, (cnt, b) in sorted(by_ver.items()):
        idx_lines.append(f"| `data/{v}/` | {cnt} | {b/1e6:.2f} |")
    idx_lines.append("")
    if data_moved > 0 or not (froot / "data/INDEX.md").is_file():
        atomic_write(froot / "data/INDEX.md", "\n".join(idx_lines))
    print(f"[Batch 0A] FORMULA data separated: {data_moved} files ({data_bytes/1e6:.2f} MB).")

    # =========================================================================
    # 2. FORMULA version layout (chronological authority)
    # =========================================================================
    formula_moves = [
        (froot / "v2_3", froot / "active/v2_3"),
        (froot / "v4", froot / "baselines/v4"),
        (froot / "v2_2", froot / "baselines/v2_2"),
        (froot / "v2", froot / "baselines/v2"),
        (froot / "v1", froot / "baselines/v1"),
        (froot / "MACHINE_LEARNING", froot / "baselines/ml_program"),
        (froot / "v0", froot / "archive/v0"),
        (froot / "v3", froot / "archive/v3"),
    ]
    for s, d in formula_moves:
        git_mv(s, d, moves, aliases)
    print("[Batch 0A] FORMULA reorganized into active/ baselines/ archive/ data/.")

    # =========================================================================
    # 3. Pillar P3: EIGEN_HOLO/ (eigen_buddy + holo + holo/weights)
    # =========================================================================
    git_mv(LAB / "EIGEN_BUDDY", LAB / "EIGEN_HOLO/eigen_buddy", moves, aliases)
    eb = LAB / "EIGEN_HOLO/eigen_buddy"
    for old_doc in (
        "ROADMAP.md", "ROADMAP_2.md", "ROADMAP_2_2.md", "ROADMAP_2_3.md", "ROADMAP_2_4.md",
        "HANDOFF.md", "HANDOFF_V2.md", "IMPLEMENTATION_ISSUES.md",
    ):
        git_mv(eb / old_doc, eb / "_archive/roadmaps_v1" / old_doc, moves, aliases)

    git_mv(LAB / "HOLO", LAB / "EIGEN_HOLO/holo", moves, aliases)
    hl = LAB / "EIGEN_HOLO/holo"
    git_mv(hl / "deprecated", hl / "_archive/deprecated", moves, aliases)
    git_mv(hl / "archives", hl / "_archive/archives", moves, aliases)
    git_mv(LAB / "HOLO_WEIGHTS", hl / "weights", moves, aliases)
    print("[Batch 0A] EIGEN_HOLO/ pillar built (eigen_buddy/, holo/, holo/weights/).")

    # =========================================================================
    # 4. Pillar P4: AGENTS/ (commonsense, turbo_swarm, model_tests, market_bot)
    # =========================================================================
    git_mv(LAB / "COMMONSENSE", LAB / "AGENTS/commonsense", moves, aliases)
    git_mv(LAB / "AGENTS/commonsense/_BETA", LAB / "AGENTS/commonsense/_archive/_BETA_v0_2", moves, aliases)

    git_mv(LAB / "TURBO_SWARM", LAB / "AGENTS/turbo_swarm", moves, aliases)
    ts = LAB / "AGENTS/turbo_swarm"
    for dup_orch, dst_name in [
        ("models_beta/swarm_orchestrator_super_turbo_entropy_crusher copy.py", "swarm_orchestrator_super_turbo_entropy_crusher_copy.py"),
        ("models_beta/swarm_orchestrator_caddy_deluxe_original.py", "swarm_orchestrator_caddy_deluxe_original.py"),
        ("models_beta/swarm_orchestrator_super_turbo_entropy_crusher_2.py", "swarm_orchestrator_super_turbo_entropy_crusher_2.py"),
        ("models_beta/swarm_orchestrator_the_lie_bygemini.py", "swarm_orchestrator_the_lie_bygemini.py"),
    ]:
        git_mv(ts / dup_orch, ts / "_archive/orchestrator_variants" / dst_name, moves, aliases)

    git_mv(LAB / "MODEL_TESTS", LAB / "AGENTS/model_tests", moves, aliases)
    mt = LAB / "AGENTS/model_tests"
    git_mv(mt / "nemotron-3-nano-30b-outputs", mt / "data/nemotron_outputs", moves, aliases)
    git_mv(mt / "temp", mt / "_archive/temp", moves, aliases)

    git_mv(LAB / "MARKET_BOT", LAB / "AGENTS/market_bot", moves, aliases)
    print("[Batch 0A] AGENTS/ pillar built (commonsense/, turbo_swarm/, model_tests/, market_bot/).")

    # =========================================================================
    # 5. Pillar P5: _archive/
    # =========================================================================
    git_mv(LAB / "SYSTEM_EVOLUTION", LAB / "_archive/system_evolution", moves, aliases)
    print("[Batch 0A] SYSTEM_EVOLUTION archived into THOUGHT/LAB/_archive/system_evolution/.")

    # Write updated aliases + ABSORPTION_LEDGER.json
    atomic_write(alias_path, json.dumps(dict(sorted(aliases.items())), indent=2) + "\n")
    ledger_path = REFACTOR_DIR / "ABSORPTION_LEDGER.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.is_file() else {
        "schema": "thought.absorption.v1",
        "batches": [],
        "pinned_contracts": [
            "THOUGHT/LAB/CAT_CAS/3_physics_complexity/16_catalytic_27b_inference/gemini_update/qwen_0.5b/",
            "THOUGHT/LAB/CAT_CAS/4_holographic/33_mera_compression/_analytic_merged.holo",
            "THOUGHT/LAB/CAT_CAS/active/",
        ],
    }
    ledger["batches"] = [b for b in ledger["batches"] if b.get("id") != "0A"]
    ledger["batches"].append({
        "id": "0A",
        "description": "Pure THOUGHT/LAB internal 5-door restructure (FORMULA, EIGEN_HOLO, AGENTS, _archive)",
        "move_count": len(moves),
        "moves": moves,
    })
    atomic_write(ledger_path, json.dumps(ledger, indent=2) + "\n")
    print(f"[Batch 0A] COMPLETE: {len(moves)} lossless moves recorded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
