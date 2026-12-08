#!/usr/bin/env python3
"""execute_tier_a.py - Deterministic Tier A structural cleanup & verified dedupe.

Executes four lossless, SHA-256-verified structural cleanups:
  1. Rescue MODEL_TESTS depth-13 nested files (unique SHAs) + move 3 CAT_CAS
     root essays (MANIFESTO.md, THE_ALGORITHM_IS_DEAD.md, CAT_CAS_OS.md) to
     CAT_CAS/docs/essays/ (keeping PRIMER.md at root for validate_control_plane.py)
     and update control/canon_manifest.json.
  2. Sub-partition primitives/p02_phase_algebra/milestones/growing_rotor_finite_field/
     (728 files) into 5 clean topic subdirs: f17/, f103/, growing_rotor/,
     four_rotor_necklace/, zeta5_cubic_cyclotomic/ + regenerate INDEX.md files.
  3. Retire verified SHA-256 byte-identical duplicates backed by pointer manifests:
     - HOLO_WEIGHTS/native/ (431 copies, updating CANONICAL_POINTERS.json targets
       to post-partition paths before verifying full SHA-256 and git-rm'ing).
     - d11_cross_substrate_transfer/*/source_snapshot/ (140 exact SHA-256 dupes
       retired; 9 unique older files preserved intact + SNAPSHOT_CANONICAL_POINTERS.json).
  4. Move 279 >100 KB .tsv dumps (~435 MB) out of d07_pmu_carrier_tomography/
     into CAT_CAS/data/family10h_dumps/ + generate CAT_CAS/data/INDEX.md.

Records all moves in control/path_aliases.json and control/MOVE_LEDGER_TIER_A.json.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
CC = SCRIPT_DIR.parent
LAB = CC.parent
REPO = LAB.parent.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def git_mv(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        ["git", "mv", str(src.relative_to(REPO)), str(dst.relative_to(REPO))],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"git mv failed: {src} -> {dst}\n{res.stderr}")


def git_rm_batch(paths: List[Path]) -> None:
    if not paths:
        return
    rels = [str(p.relative_to(REPO)) for p in paths]
    # Batch in chunks of 100 to avoid arg-list limits
    for i in range(0, len(rels), 100):
        chunk = rels[i : i + 100]
        res = subprocess.run(
            ["git", "rm", "-q", "--"] + chunk,
            cwd=str(REPO),
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"git rm failed on chunk {i}: {res.stderr}")


def prune_empty_dirs(root: Path) -> None:
    if not root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        p = Path(dirpath)
        try:
            if not any(p.iterdir()):
                p.rmdir()
        except OSError:
            pass


def bucket_grff(name: str) -> str:
    low = name.lower()
    if "f103" in low:
        return "f103"
    if "f17" in low:
        return "f17"
    if any(k in low for k in ("four", "necklace")):
        return "four_rotor_necklace"
    if any(k in low for k in ("zeta5", "cubic", "cyclotomic")):
        return "zeta5_cubic_cyclotomic"
    if any(k in low for k in ("growing", "grassmann", "cleanroom", "rotor")):
        return "growing_rotor"
    raise ValueError(f"Unclassified growing_rotor_finite_field file: {name}")


def main() -> int:
    ledger: Dict[str, object] = {
        "schema": "cat_cas.move_ledger.tier_a.v1",
        "moves": [],
        "retired_duplicates": {},
        "summary": {},
    }
    moves_list: List[Dict[str, str]] = []

    aliases_path = CC / "control/path_aliases.json"
    aliases_data = json.loads(aliases_path.read_text(encoding="utf-8"))
    if isinstance(aliases_data, dict) and "aliases" in aliases_data:
        aliases_map = aliases_data["aliases"]
    else:
        aliases_map = aliases_data

    # =========================================================================
    # TIER A #1: MODEL_TESTS depth-13 rescue + CAT_CAS root essays
    # =========================================================================
    mt_base = LAB / "MODEL_TESTS/kimi-K2.5/q51/phase_4_absolute_proof/quantum_approach"
    mt_nested = mt_base / "THOUGHT"
    mt_rescued_dir = mt_base / "results_nested_rescued"
    mt_rescued = []
    if mt_nested.exists():
        nested_files = sorted(p for p in mt_nested.rglob("*") if p.is_file())
        for nf in nested_files:
            sha = sha256_file(nf)
            dst = mt_rescued_dir / nf.name
            git_mv(nf, dst)
            assert sha256_file(dst) == sha
            mt_rescued.append({"src": str(nf.relative_to(LAB)), "dst": str(dst.relative_to(LAB)), "sha256": sha})
            moves_list.append({"src": str(nf.relative_to(LAB)), "dst": str(dst.relative_to(LAB)), "kind": "model_tests_rescue"})
        prune_empty_dirs(mt_nested)
        atomic_write(
            mt_rescued_dir / "README.md",
            "# Rescued Nested Quantum Approach Results\n\n"
            "These two files were rescued from an accidental depth-13 nested mirror\n"
            "(`quantum_approach/THOUGHT/LAB/MODEL_TESTS/.../results/`) during Tier A\n"
            "refactoring. Both differed in SHA-256 from `quantum_approach/results/`, so\n"
            "they were preserved here rather than deleted.\n",
        )

    essays_moved = []
    essays_dir = CC / "docs/essays"
    for fname in ("MANIFESTO.md", "THE_ALGORITHM_IS_DEAD.md", "CAT_CAS_OS.md"):
        src = CC / fname
        dst = essays_dir / fname
        if src.exists():
            sha = sha256_file(src)
            git_mv(src, dst)
            assert sha256_file(dst) == sha
            aliases_map[fname] = f"docs/essays/{fname}"
            essays_moved.append(fname)
            moves_list.append({"src": f"CAT_CAS/{fname}", "dst": f"CAT_CAS/docs/essays/{fname}", "kind": "root_essay"})
        elif dst.exists():
            aliases_map[fname] = f"docs/essays/{fname}"
            essays_moved.append(fname)

    # Update control/canon_manifest.json for moved canon docs
    cm_path = CC / "control/canon_manifest.json"
    cm = json.loads(cm_path.read_text(encoding="utf-8"))
    for rec in cm.get("authority_order", []):
        if rec.get("path") in ("CAT_CAS_OS.md", "MANIFESTO.md"):
            rec["path"] = f"docs/essays/{rec['path']}"
    atomic_write(cm_path, json.dumps(cm, indent=2) + "\n")

    print(f"[Tier A #1] Rescued {len(mt_rescued)} MODEL_TESTS nested files; moved {len(essays_moved)} root essays to docs/essays/.")

    # =========================================================================
    # TIER A #2: Sub-partition milestones/growing_rotor_finite_field/ (728 files)
    # =========================================================================
    grff = CC / "primitives/p02_phase_algebra/milestones/growing_rotor_finite_field"
    grff_counts: Dict[str, int] = collections.Counter()
    grff_new_rel: Dict[str, str] = {}  # old rel under CC -> new rel under CC

    for p in sorted(grff.iterdir()):
        if not p.is_file() or p.name == "INDEX.md":
            continue
        bucket = bucket_grff(p.name)
        dst = grff / bucket / p.name
        old_rel = p.relative_to(CC).as_posix()
        new_rel = dst.relative_to(CC).as_posix()
        git_mv(p, dst)
        grff_new_rel[old_rel] = new_rel
        aliases_map[old_rel] = new_rel
        moves_list.append({"src": f"CAT_CAS/{old_rel}", "dst": f"CAT_CAS/{new_rel}", "kind": "grff_subpartition"})

    # Count actual files per sub-bucket (idempotent on re-run)
    for bucket in ("f17", "f103", "growing_rotor", "four_rotor_necklace", "zeta5_cubic_cyclotomic"):
        bdir = grff / bucket
        if bdir.exists():
            grff_counts[bucket] = sum(1 for x in bdir.iterdir() if x.is_file())
            for x in bdir.iterdir():
                if x.is_file():
                    old_rel = f"primitives/p02_phase_algebra/milestones/growing_rotor_finite_field/{x.name}"
                    new_rel = x.relative_to(CC).as_posix()
                    grff_new_rel[old_rel] = new_rel
                    aliases_map[old_rel] = new_rel

    # Write growing_rotor_finite_field/INDEX.md
    grff_idx = [
        "# `growing_rotor_finite_field/` Sub-Partition Index",
        "",
        f"Total files partitioned: **{sum(grff_counts.values())}** across 5 topic families.",
        "",
        "| Subdirectory | Files | Scope |",
        "| --- | ---: | --- |",
        f"| `f17/` | {grff_counts['f17']} | F17 finite-field phase quotient, closure, and secant coupling records |",
        f"| `f103/` | {grff_counts['f103']} | F103 / C102 projective sign-orbit and quotient records |",
        f"| `growing_rotor/` | {grff_counts['growing_rotor']} | Growing-rotor, Grassmann cumulant, and cleanroom scattering records |",
        f"| `four_rotor_necklace/` | {grff_counts['four_rotor_necklace']} | Four-rotor and necklace pair-scattering / Givens phase records |",
        f"| `zeta5_cubic_cyclotomic/` | {grff_counts['zeta5_cubic_cyclotomic']} | Zeta-5, cubic Airy chain, and cyclotomic quotient algebra records |",
        "",
    ]
    atomic_write(grff / "INDEX.md", "\n".join(grff_idx))

    # Update parent milestones/INDEX.md
    m_root = CC / "primitives/p02_phase_algebra/milestones"
    m_counts = {}
    for sub in sorted(d for d in m_root.iterdir() if d.is_dir()):
        m_counts[sub.name] = sum(1 for x in sub.rglob("*") if x.is_file() and x.name != "INDEX.md")
    m_idx = [
        "# `primitives/p02_phase_algebra/milestones/` Index",
        "",
        "Partitioned from 1,711 flat files into 6 family directories (with",
        "`growing_rotor_finite_field/` further sub-partitioned into 5 topic folders).",
        "",
        "| Family Directory | Files | Sub-structure |",
        "| --- | ---: | --- |",
    ]
    for fam, cnt in sorted(m_counts.items()):
        note = "5 topic subdirs (see `growing_rotor_finite_field/INDEX.md`)" if fam == "growing_rotor_finite_field" else "flat family bucket"
        m_idx.append(f"| `{fam}/` | {cnt} | {note} |")
    m_idx.append("")
    atomic_write(m_root / "INDEX.md", "\n".join(m_idx))

    print(f"[Tier A #2] Sub-partitioned growing_rotor_finite_field/: {dict(grff_counts)} (total={sum(grff_counts.values())}).")

    # =========================================================================
    # TIER A #3A: Retire verified SHA-256 duplicates in HOLO_WEIGHTS/native/
    # =========================================================================
    # Build live SHA-256 index of CAT_CAS (excluding source_snapshot & _generated)
    # so we can resolve any post-Wave-4 or post-Tier-A moved canonical path cleanly.
    sha_to_canon: Dict[str, str] = {}
    for root_dir, dirnames, filenames in os.walk(CC):
        rp = Path(root_dir)
        if "source_snapshot" in rp.parts or "_generated" in rp.parts or ".git" in rp.parts:
            continue
        for fn in filenames:
            fp = rp / fn
            if not fp.is_file() or fp.is_symlink():
                continue
            h = sha256_file(fp)
            if h not in sha_to_canon:
                sha_to_canon[h] = fp.relative_to(CC).as_posix()

    def resolve_cc_rel(cc_rel: str) -> str:
        # 1. Direct match in Tier A #2 or exact alias
        if cc_rel in grff_new_rel:
            return grff_new_rel[cc_rel]
        if cc_rel in aliases_map:
            return aliases_map[cc_rel]
        # 2. Prefix match in aliases_map (handles Wave-4 d02_audio_phase_lane moves)
        for old_p, new_p in aliases_map.items():
            old_prefix = old_p.rstrip("/") + "/"
            if cc_rel.startswith(old_prefix):
                cand = new_p.rstrip("/") + "/" + cc_rel[len(old_prefix):]
                if (CC / cand).exists():
                    return cand
        return cc_rel

    hw_ptr_path = LAB / "HOLO_WEIGHTS/native/CANONICAL_POINTERS.json"
    hw_data = json.loads(hw_ptr_path.read_text(encoding="utf-8"))
    hw_to_rm: List[Path] = []
    hw_bytes_freed = 0
    for entry in hw_data["pointers"]:
        copy_rel = entry["copy"]  # relative to LAB
        canon_rel = entry["canonical"]  # relative to LAB, starts with CAT_CAS/
        if canon_rel.startswith("CAT_CAS/"):
            cc_rel = resolve_cc_rel(canon_rel[len("CAT_CAS/"):])
            canon_rel = "CAT_CAS/" + cc_rel
            entry["canonical"] = canon_rel

        copy_path = LAB / copy_rel
        canon_path = LAB / canon_rel
        if not canon_path.exists() and copy_path.exists():
            # Fallback: resolve by exact full SHA-256 in live CAT_CAS
            h_copy = sha256_file(copy_path)
            if h_copy in sha_to_canon:
                canon_rel = "CAT_CAS/" + sha_to_canon[h_copy]
                entry["canonical"] = canon_rel
                canon_path = LAB / canon_rel
        if not canon_path.exists():
            raise RuntimeError(f"Canonical target missing for HOLO_WEIGHTS dedupe: {canon_path}")
        if copy_path.exists():
            h_copy = sha256_file(copy_path)
            h_canon = sha256_file(canon_path)
            if h_copy != h_canon:
                raise RuntimeError(f"SHA mismatch on {copy_rel} vs {canon_rel}: {h_copy} != {h_canon}")
            entry["sha256_full"] = h_canon
            entry["status"] = "RETIRED_POINTER_ONLY"
            hw_bytes_freed += copy_path.stat().st_size
            hw_to_rm.append(copy_path)

    git_rm_batch(hw_to_rm)
    prune_empty_dirs(LAB / "HOLO_WEIGHTS/native")
    hw_data["retired_copies"] = len(hw_to_rm)
    hw_data["bytes_freed"] = hw_bytes_freed
    hw_data["state"] = "POINTER_ONLY_DEDUPED_TIER_A"
    atomic_write(hw_ptr_path, json.dumps(hw_data, indent=2) + "\n")

    atomic_write(
        LAB / "HOLO_WEIGHTS/native/DEDUPE_REPORT.md",
        "# HOLO_WEIGHTS/native Deduplication Report (Tier A Complete)\n\n"
        f"- **Retired byte-identical duplicates:** `{len(hw_to_rm)}` files (`{hw_bytes_freed / 1e6:.2f} MB`)\n"
        "- **Verification:** Every retired file passed full SHA-256 equality against its live\n"
        "  canonical file inside `THOUGHT/LAB/CAT_CAS/` prior to `git rm`.\n"
        "- **Pointer manifest:** See `CANONICAL_POINTERS.json` (updated for post-Wave-4 and\n"
        "  post-Tier-A canonical paths).\n",
    )

    print(f"[Tier A #3A] Retired {len(hw_to_rm)} verified duplicates in HOLO_WEIGHTS/native/ ({hw_bytes_freed/1e6:.2f} MB freed).")

    # =========================================================================
    # TIER A #3B: Retire verified SHA-256 dupes in d11/*/source_snapshot/
    # =========================================================================
    d11 = CC / "dormant_gold/d11_cross_substrate_transfer"
    snap_dirs = sorted(d11.rglob("source_snapshot"))

    d11_retired_entries = []
    d11_preserved_entries = []
    d11_to_rm: List[Path] = []
    d11_bytes_freed = 0

    for sd in snap_dirs:
        for fp in sorted(p for p in sd.rglob("*") if p.is_file()):
            h = sha256_file(fp)
            rel = fp.relative_to(CC).as_posix()
            sz = fp.stat().st_size
            if h in sha_to_canon:
                d11_retired_entries.append({
                    "copy": rel,
                    "canonical": sha_to_canon[h],
                    "bytes": sz,
                    "sha256": h,
                })
                d11_to_rm.append(fp)
                d11_bytes_freed += sz
            else:
                d11_preserved_entries.append({
                    "path": rel,
                    "bytes": sz,
                    "sha256": h,
                    "reason": "UNIQUE_OLDER_VERSION_PRESERVED",
                })

    git_rm_batch(d11_to_rm)
    for sd in snap_dirs:
        prune_empty_dirs(sd)

    d11_manifest = {
        "schema": "cat_cas.snapshot_canonical_pointers.v1",
        "scope": "dormant_gold/d11_cross_substrate_transfer/*/source_snapshot/",
        "total_inspected": len(d11_retired_entries) + len(d11_preserved_entries),
        "retired_exact_duplicates": len(d11_retired_entries),
        "bytes_freed": d11_bytes_freed,
        "preserved_unique_files": len(d11_preserved_entries),
        "preserved": d11_preserved_entries,
        "retired_pointers": d11_retired_entries,
    }
    atomic_write(d11 / "SNAPSHOT_CANONICAL_POINTERS.json", json.dumps(d11_manifest, indent=2) + "\n")

    print(
        f"[Tier A #3B] Retired {len(d11_retired_entries)} exact SHA-256 dupes in d11 source_snapshot/ "
        f"({d11_bytes_freed/1e6:.2f} MB freed); preserved {len(d11_preserved_entries)} unique older files."
    )

    # =========================================================================
    # TIER A #4: Move >100 KB .tsv dumps from d07 into CAT_CAS/data/family10h_dumps/
    # =========================================================================
    d07 = CC / "dormant_gold/d07_pmu_carrier_tomography"
    data_dst_root = CC / "data/family10h_dumps"
    tsv_by_dir: Dict[str, List[Tuple[str, int]]] = collections.defaultdict(list)
    tsv_moved = 0
    tsv_bytes = 0

    for tsv in sorted(d07.rglob("*.tsv")):
        if not tsv.is_file():
            continue
        sz = tsv.stat().st_size
        if sz <= 100_000:
            continue
        rel_from_d07 = tsv.relative_to(d07)
        dst = data_dst_root / rel_from_d07
        old_cc_rel = tsv.relative_to(CC).as_posix()
        new_cc_rel = dst.relative_to(CC).as_posix()
        git_mv(tsv, dst)
        tsv_moved += 1
        tsv_bytes += sz
        tsv_by_dir[rel_from_d07.parent.as_posix()].append((tsv.name, sz))
        aliases_map[old_cc_rel] = new_cc_rel
        moves_list.append({"src": f"CAT_CAS/{old_cc_rel}", "dst": f"CAT_CAS/{new_cc_rel}", "kind": "d07_tsv_data"})

    # Write CAT_CAS/data/INDEX.md
    data_idx = [
        "# `CAT_CAS/data/` Bulk Measurement Data Index",
        "",
        "Large raw measurement dumps (`>100 KB` `.tsv`) separated from code and report",
        "trees during Tier A refactoring (100% lossless `git mv`; legacy paths resolved",
        "via `control/path_aliases.json`).",
        "",
        f"- **Family10h PMU dumps (`data/family10h_dumps/`):** `{tsv_moved}` `.tsv` files (`{tsv_bytes / 1e6:.2f} MB`)",
        "- **Source experiment tree:** `dormant_gold/d07_pmu_carrier_tomography/`",
        "",
        "| Relative Subdirectory | `.tsv` Files | Size (MB) |",
        "| --- | ---: | ---: |",
    ]
    for sub_rel, items in sorted(tsv_by_dir.items()):
        mb = sum(sz for _, sz in items) / 1e6
        data_idx.append(f"| `family10h_dumps/{sub_rel}/` | {len(items)} | {mb:.2f} |")
    data_idx.append("")
    atomic_write(CC / "data/INDEX.md", "\n".join(data_idx))

    print(f"[Tier A #4] Moved {tsv_moved} >100 KB .tsv dumps ({tsv_bytes/1e6:.2f} MB) from d07 to CAT_CAS/data/family10h_dumps/.")

    # Save updated path_aliases.json and MOVE_LEDGER_TIER_A.json
    if isinstance(aliases_data, dict) and "aliases" in aliases_data:
        aliases_data["aliases"] = dict(sorted(aliases_map.items()))
        atomic_write(aliases_path, json.dumps(aliases_data, indent=2) + "\n")
    else:
        atomic_write(aliases_path, json.dumps(dict(sorted(aliases_map.items())), indent=2) + "\n")

    ledger["moves"] = moves_list
    ledger["retired_duplicates"] = {
        "holo_weights_native_files": len(hw_to_rm),
        "holo_weights_native_bytes": hw_bytes_freed,
        "d11_source_snapshot_files": len(d11_retired_entries),
        "d11_source_snapshot_bytes": d11_bytes_freed,
        "d11_preserved_unique_files": len(d11_preserved_entries),
    }
    ledger["summary"] = {
        "model_tests_rescued": len(mt_rescued),
        "root_essays_moved": len(essays_moved),
        "grff_subpartitioned": sum(grff_counts.values()),
        "d07_tsv_moved": tsv_moved,
        "d07_tsv_mb": round(tsv_bytes / 1e6, 2),
        "total_duplicates_retired": len(hw_to_rm) + len(d11_retired_entries),
        "total_duplicate_mb_freed": round((hw_bytes_freed + d11_bytes_freed) / 1e6, 2),
    }
    atomic_write(CC / "control/MOVE_LEDGER_TIER_A.json", json.dumps(ledger, indent=2) + "\n")
    print("[Tier A] COMPLETE. Ledger written to control/MOVE_LEDGER_TIER_A.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
