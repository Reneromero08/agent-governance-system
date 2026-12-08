#!/usr/bin/env python3
"""execute_wave2_partitions.py - Deterministic Wave-2 Layer-2 git mv partitions.

Uses Wave-1 Flash-generated plans to:
  1. Partition primitives/p02_phase_algebra/milestones/ (1,712 flat files) into
     6 clean family subdirectories + milestones/INDEX.md.
  2. Split dormant_gold/d07_pmu_carrier_tomography/ (51 subdirs) into official/
     vs screens/ (stamping `claim: NONE` headers on unmarked exploratory summaries),
     keeping orbit_coupling/ and runs/ as peers.
  3. Render archive/SALVAGE.md from WAVE1_SALVAGE_AND_TOMO_INDEX.json.
  4. Update control/path_aliases.json, tests/family10h_holonomy_integration/,
     and .criticignore, and record control/MOVE_LEDGER_WAVE2.json.
"""
from __future__ import annotations

import collections
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
CC = SCRIPT_DIR.parent
REPO = CC.parents[2]


def run_git(args: List[str]) -> str:
    res = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {res.stderr.strip()}")
    return res.stdout.strip()


def partition_milestones() -> Tuple[int, Dict[str, int], Dict[str, str]]:
    plan = json.loads((CC / "primitives/p02_phase_algebra/PARTITION_PLAN.json").read_text(encoding="utf-8"))
    pref_to_fam: Dict[str, str] = {}
    for fam, prefixes in plan["families"].items():
        for p in prefixes:
            pref_to_fam[p.lower()] = fam

    mdir = CC / "primitives/p02_phase_algebra/milestones"
    counts: Dict[str, int] = collections.Counter()
    moved_map: Dict[str, str] = {}
    by_fam_files: Dict[str, List[str]] = collections.defaultdict(list)

    files = [p for p in sorted(mdir.iterdir()) if p.is_file()]
    for fp in files:
        if fp.name in {".gitignore", "INDEX.md"}:
            continue
        pref = fp.name.split("_")[0].lower()
        fam = pref_to_fam.get(pref, "misc_docs")
        dst_dir = mdir / fam
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / fp.name
        run_git(["mv", str(fp.relative_to(REPO)), str(dst.relative_to(REPO))])
        counts[fam] += 1
        by_fam_files[fam].append(fp.name)
        moved_map[f"primitives/p02_phase_algebra/milestones/{fp.name}"] = (
            f"primitives/p02_phase_algebra/milestones/{fam}/{fp.name}"
        )

    # Emit milestones/INDEX.md
    idx_lines = [
        "# Phase Algebra Milestones Index (`primitives/p02_phase_algebra/milestones/`)",
        "",
        "Partitioned deterministically from the 1,712-file flat `cat_cas_phase_frontier` directory.",
        "",
        "| Family Subdirectory | Files | Sample Prefixes |",
        "| :--- | ---: | :--- |",
    ]
    for fam in sorted(counts.keys()):
        samples = sorted({fn.split("_")[0].lower() for fn in by_fam_files[fam]})[:8]
        idx_lines.append(f"| `{fam}/` | {counts[fam]} | {', '.join(samples)} |")
    idx_lines.append("")
    (mdir / "INDEX.md").write_text("\n".join(idx_lines), encoding="utf-8")
    return sum(counts.values()), dict(counts), moved_map


def partition_tomography() -> Tuple[int, int, Dict[str, str]]:
    tomo_root = CC / "dormant_gold/d07_pmu_carrier_tomography"
    idx_data = json.loads((tomo_root / "WAVE1_SALVAGE_AND_TOMO_INDEX.json").read_text(encoding="utf-8"))

    dir_aliases: Dict[str, str] = {}
    moved_dirs = 0
    stamped_headers = 0
    claim_banner = "<!-- claim: NONE (exploratory screen; see official/ for sealed adjudication) -->\n"

    for entry in idx_data.get("tomography_dirs", []):
        dname = entry["dir"]
        bucket = entry["bucket"]
        src = tomo_root / dname
        if not src.is_dir():
            continue
        if bucket == "official":
            target_parent = tomo_root / "official"
        elif bucket == "exploratory_screen":
            target_parent = tomo_root / "screens"
        else:
            # orbit_coupling and runs stay at d07 root
            continue
        target_parent.mkdir(parents=True, exist_ok=True)
        dst = target_parent / dname
        run_git(["mv", str(src.relative_to(REPO)), str(dst.relative_to(REPO))])
        moved_dirs += 1
        old_rel = f"dormant_gold/d07_pmu_carrier_tomography/{dname}"
        new_rel = f"dormant_gold/d07_pmu_carrier_tomography/{target_parent.name}/{dname}"
        dir_aliases[old_rel] = new_rel

        if bucket == "exploratory_screen" and entry.get("needs_claim_none_header"):
            for md in sorted(dst.glob("*SUMMARY*.md")):
                txt = md.read_text(encoding="utf-8", errors="replace")
                if "claim: NONE" not in txt[:300]:
                    md.write_text(claim_banner + txt, encoding="utf-8")
                    stamped_headers += 1

    # Also catch any unlisted family10h_* dirs left at root (if any)
    for child in sorted(tomo_root.iterdir()):
        if not child.is_dir():
            continue
        if child.name in {"official", "screens", "orbit_coupling", "runs"}:
            continue
        bucket_dir = tomo_root / ("official" if "holonomy_integration" in child.name or "carrier_tomography_v1" in child.name or "primary_minus_sham" in child.name else "screens")
        bucket_dir.mkdir(parents=True, exist_ok=True)
        dst = bucket_dir / child.name
        run_git(["mv", str(child.relative_to(REPO)), str(dst.relative_to(REPO))])
        moved_dirs += 1
        dir_aliases[f"dormant_gold/d07_pmu_carrier_tomography/{child.name}"] = (
            f"dormant_gold/d07_pmu_carrier_tomography/{bucket_dir.name}/{child.name}"
        )

    # Render d07 README / STATUS index
    lines = [
        "# PMU Carrier State Tomography (`dormant_gold/d07_pmu_carrier_tomography/`)",
        "",
        "- `official/` -- sealed / official tomography packages and holonomy integration (`family10h_holonomy_integration_v1`)",
        "- `screens/` -- exploratory discovery screens (non-adjudicative; `claim: NONE`)",
        "- `orbit_coupling/` -- gain-covariant projection transduction records",
        "- `runs/` -- raw run outputs (read-only)",
        "",
    ]
    (tomo_root / "INDEX.md").write_text("\n".join(lines), encoding="utf-8")
    return moved_dirs, stamped_headers, dir_aliases


def render_archive_salvage() -> int:
    idx_data = json.loads((CC / "dormant_gold/d07_pmu_carrier_tomography/WAVE1_SALVAGE_AND_TOMO_INDEX.json").read_text(encoding="utf-8"))
    items = idx_data.get("archive_salvage", [])
    order = {"IDEA_GOLD_REIMPLEMENT": 0, "EVIDENCE_INVALID_DO_NOT_CITE": 1, "HISTORY_ONLY": 2}
    items_sorted = sorted(items, key=lambda x: (order.get(x.get("tag", ""), 9), x.get("path", "")))
    lines = [
        "# Archive Salvage Ledger (`CAT_CAS/archive/SALVAGE.md`)",
        "",
        "Generated from Wave-1 classification so archived **ideas** are never lost while",
        "invalid **evidence** is never re-cited.",
        "",
        "| Tag | Path | Rationale |",
        "| :--- | :--- | :--- |",
    ]
    for it in items_sorted:
        tag = it.get("tag", "HISTORY_ONLY")
        path = it.get("path", "")
        reason = it.get("reason", "").replace("|", "/")
        lines.append(f"| `{tag}` | `{path}` | {reason} |")
    lines.append("")
    (CC / "archive/SALVAGE.md").write_text("\n".join(lines), encoding="utf-8")
    return len(items_sorted)


def update_aliases_and_refs(milestone_map: Dict[str, str], tomo_aliases: Dict[str, str]) -> None:
    # Update control/path_aliases.json: compose existing aliases with new Wave-2 moves
    alias_path = CC / "control/path_aliases.json"
    aliases: Dict[str, str] = json.loads(alias_path.read_text(encoding="utf-8"))
    # Add specific tomo dir aliases (and remap old carrier_state_tomography/<dir> -> new path too!)
    new_aliases = dict(aliases)
    for old_d7, new_d7 in tomo_aliases.items():
        new_aliases[old_d7] = new_d7
        # Also map pre-Layer-0A carrier_state_tomography/<dname> directly to new_d7
        dname = old_d7.split("/")[-1]
        pre_l0 = (
            "7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/"
            f"phase6b6/live_small_wall/carrier_state_tomography/{dname}"
        )
        new_aliases[pre_l0] = new_d7
    # Add milestone file aliases only for waived/referenced files (keep path_aliases compact) + family note
    for old_m, new_m in milestone_map.items():
        if old_m.endswith("_independent_oracle.py"):
            new_aliases[old_m] = new_m

    ordered = dict(sorted(new_aliases.items(), key=lambda kv: (-len(kv[0]), kv[0])))
    alias_path.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")

    # Update tests/family10h_holonomy_integration/*.py for official/
    f10_tests = CC / "tests/family10h_holonomy_integration"
    for f in sorted(f10_tests.glob("*.py")):
        t = f.read_text(encoding="utf-8")
        t2 = t.replace(
            '/ "dormant_gold"\n    / "d07_pmu_carrier_tomography"\n    / "family10h_holonomy_integration_v1"',
            '/ "dormant_gold"\n    / "d07_pmu_carrier_tomography"\n    / "official"\n    / "family10h_holonomy_integration_v1"',
        )
        if t2 != t:
            f.write_text(t2, encoding="utf-8")

    # Update .criticignore for moved oracle/holonomy files
    ci = REPO / ".criticignore"
    ci_txt = ci.read_text(encoding="utf-8")
    ci_new = ci_txt
    for k, v in sorted({**tomo_aliases, **milestone_map}.items(), key=lambda kv: -len(kv[0])):
        ci_new = ci_new.replace(k, v)
    if ci_new != ci_txt:
        ci.write_text(ci_new, encoding="utf-8")
        print("Updated .criticignore for Wave-2 paths")


def main() -> int:
    m_total, m_counts, m_map = partition_milestones()
    print(f"Milestones partitioned: {m_total} files -> {m_counts}")
    t_dirs, t_stamped, t_aliases = partition_tomography()
    print(f"Tomography partitioned: {t_dirs} dirs moved, {t_stamped} exploratory summaries stamped claim: NONE")
    s_count = render_archive_salvage()
    print(f"Rendered archive/SALVAGE.md ({s_count} entries)")
    update_aliases_and_refs(m_map, t_aliases)

    ledger = {
        "layer": "Layer-2-Wave-2",
        "milestones_partitioned": m_total,
        "milestone_family_counts": m_counts,
        "tomography_dirs_moved": t_dirs,
        "exploratory_summaries_stamped": t_stamped,
        "archive_salvage_entries": s_count,
    }
    (CC / "control/MOVE_LEDGER_WAVE2.json").write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
