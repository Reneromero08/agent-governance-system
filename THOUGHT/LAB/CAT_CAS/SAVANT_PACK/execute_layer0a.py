#!/usr/bin/env python3
"""execute_layer0a.py - Deterministic Layer-0A block relocation for CAT_CAS.

Records pre-move commit + tree hashes in control/MOVE_LEDGER.json, executes
ordered deepest-first `git mv` operations (zero deletions), and emits
control/path_aliases.json (old_rel -> new_rel) for reference sweeping.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
CC = SCRIPT_DIR.parent
REPO = CC.parents[2]

F_NEON = (
    "7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/"
    "phase6b6/live_small_wall/audio_frequency_wave_substrate/neon_catalytic_phase_frontier"
)
F_AUDIO = (
    "7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/"
    "phase6b6/live_small_wall/audio_frequency_wave_substrate"
)
F_LSW = (
    "7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/"
    "phase6b6/live_small_wall"
)
F_P6B6 = "7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6"
F_14 = "7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier"
F_506 = "7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate"
F_50 = "7_decoder/50_phase_bm_cpu"

# Ordered deepest-first so children move cleanly before remaining parent shells.
MOVES: List[Tuple[str, str]] = [
    # 1. Neon catalytic phase frontier
    (f"{F_NEON}/moonshot_core", "active/c_wall_2_multitape/moonshot_core"),
    (f"{F_NEON}/n10_t0_sat_calibration", "archive/a03_retired_frontiers/gen5_sat_and_zk_killtest/n10_t0_sat_calibration"),
    (f"{F_NEON}/n10_t2_zk_audit_killtest", "archive/a03_retired_frontiers/gen5_sat_and_zk_killtest/n10_t2_zk_audit_killtest"),
    (f"{F_NEON}/phase_qemu_v14", "archive/a03_retired_frontiers/phase_qemu_v14"),
    (F_NEON, "baselines/b09_catalytic_register_records/n_stages"),

    # 2. Audio frequency wave substrate
    (f"{F_AUDIO}/cat_cas_phase_frontier", "primitives/p02_phase_algebra/milestones"),
    (f"{F_AUDIO}/phase_qemu_v0", "primitives/p03_qemu_phase_devices/phase_qemu_v0"),
    (f"{F_AUDIO}/phase_qemu_v1", "primitives/p03_qemu_phase_devices/phase_qemu_v1"),
    (f"{F_AUDIO}/phase_qemu_v2", "primitives/p03_qemu_phase_devices/phase_qemu_v2"),
    (f"{F_AUDIO}/phase_qemu_v3", "primitives/p03_qemu_phase_devices/phase_qemu_v3"),
    (f"{F_AUDIO}/phase_qemu_v4", "primitives/p03_qemu_phase_devices/phase_qemu_v4"),
    (f"{F_AUDIO}/phase_qemu_v5", "primitives/p03_qemu_phase_devices/phase_qemu_v5"),
    (f"{F_AUDIO}/phase_qemu_v6", "primitives/p03_qemu_phase_devices/phase_qemu_v6"),
    (f"{F_AUDIO}/phase_qemu_v7", "primitives/p03_qemu_phase_devices/phase_qemu_v7"),
    (f"{F_AUDIO}/phase_qemu_v8", "primitives/p03_qemu_phase_devices/phase_qemu_v8"),
    (f"{F_AUDIO}/phase_qemu_v9", "primitives/p03_qemu_phase_devices/phase_qemu_v9"),
    (f"{F_AUDIO}/phase_qemu_v10", "primitives/p03_qemu_phase_devices/phase_qemu_v10"),
    (f"{F_AUDIO}/phase_qemu_v11", "primitives/p03_qemu_phase_devices/phase_qemu_v11"),
    (f"{F_AUDIO}/phase_qemu_v12_authenticated_adapter_stub", "primitives/p03_qemu_phase_devices/phase_qemu_v12_authenticated_adapter_stub"),
    (f"{F_AUDIO}/phase_qemu_v13_hardware_adapter_gate", "primitives/p03_qemu_phase_devices/phase_qemu_v13_hardware_adapter_gate"),
    (f"{F_AUDIO}/physical_phase_carrier_v1", "dormant_gold/d04_physical_phase_carrier_p0"),
    (F_AUDIO, "dormant_gold/d02_audio_phase_lane"),

    # 3. Live small wall
    (f"{F_LSW}/carrier_state_tomography", "dormant_gold/d07_pmu_carrier_tomography"),
    (f"{F_LSW}/orbit_coupling", "dormant_gold/d07_pmu_carrier_tomography/orbit_coupling"),
    (f"{F_LSW}/cross_substrate_transfer", "dormant_gold/d11_cross_substrate_transfer"),
    (F_LSW, "active/small_wall_phase6/live_small_wall"),

    # 4. Phase 6B.6 remainder
    (F_P6B6, "active/small_wall_phase6/phase6b6"),

    # 5. 14_noncollapse_frontier
    (f"{F_14}/constraint_relational_trace_v1", "active/p_vs_np_constraint_trace/constraint_relational_trace_v1"),
    (f"{F_14}/jacobian_holonomy_small_wall_bridge_v1", "dormant_gold/d12_jacobian_holonomy_bridge/jacobian_holonomy_small_wall_bridge_v1"),
    (f"{F_14}/holo_runtime", "primitives/p03_holo_runtime/holo_runtime"),
    (f"{F_14}/holo_runtime_v2", "active/small_wall_phase6/holo_runtime_v2"),
    (f"{F_14}/combined_observability_campaign", "active/small_wall_phase6/combined_observability_campaign"),
    (f"{F_14}/gate_r", "active/small_wall_phase6/gate_r"),
    (f"{F_14}/l4a_mechanism_screen", "dormant_gold/d13_class_b_pdn_screen"),
    (F_14, "active/small_wall_phase6/frontier_core"),

    # 6. 50_6_fixed_point_substrate
    (f"{F_506}/PHASE6_NAVIGATION.md", "active/small_wall_phase6/PHASE6_NAVIGATION.md"),
    (f"{F_506}/PHASE6_ROADMAP.md", "active/small_wall_phase6/PHASE6_ROADMAP.md"),
    (f"{F_506}/PHASE6_ROADMAP_STATUS_ADDENDUM_2026-07-02.md", "active/small_wall_phase6/PHASE6_ROADMAP_STATUS_ADDENDUM_2026-07-02.md"),
    (f"{F_506}/SPEC.md", "archive/a02_superseded_reports/SPEC_PHASE6_PRE_PIVOT.md"),
    (F_506, "baselines/b08_phase_bm_reference/phase6_construct_terminus"),

    # 7. 50_phase_bm_cpu
    (f"{F_50}/50_7_wall_and_dynamics_audit", "active/c_wall_0_dihedral/wall_and_dynamics_audit"),
    (f"{F_50}/50_5_10_encoding_wall", "active/c_wall_0_dihedral/encoding_wall_50_5_10"),
    (f"{F_50}/50_5_1_limit_violations", "dormant_gold/d18_boundary_program/50_5_1_limit_violations"),
    (f"{F_50}/50_5_6_polytope_geometry", "dormant_gold/d18_boundary_program/50_5_6_polytope_geometry"),
    (f"{F_50}/50_5_7_entropic_boundary", "dormant_gold/d18_boundary_program/50_5_7_entropic_boundary"),
    (f"{F_50}/50_5_8_boundary_scaling", "dormant_gold/d18_boundary_program/50_5_8_boundary_scaling"),
    (f"{F_50}/50_5_9_instability_edge", "dormant_gold/d18_boundary_program/50_5_9_instability_edge"),
    (f"{F_50}/50_1_subthreshold_msr", "dormant_gold/d14_k10_voltage_tape"),
    (f"{F_50}/50_2_undervolt_research", "dormant_gold/d14_k10_voltage_tape/undervolt_research"),
    (f"{F_50}/50_2_firmware", "dormant_gold/d15_agesa_firmware"),
    (f"{F_50}/50_2_phase_locked_network", "archive/a03_retired_frontiers/phenom_phase_network/50_2_phase_locked_network"),
    (f"{F_50}/50_2b_blackbox", "archive/a03_retired_frontiers/phenom_phase_network/50_2b_blackbox"),
    (f"{F_50}/50_3_catalytic_ladder", "primitives/p01_catalytic_tape/ladder"),
    (f"{F_50}/50_3b_substrate_primitive", "primitives/p01_catalytic_tape/relational_carrier"),
    (f"{F_50}/50_4_holo_eigenbasis", "primitives/p03_holo_runtime/eigenbasis"),
    (F_50, "baselines/b08_phase_bm_reference/exp50_root"),

    # 8. 7_decoder remainder
    ("7_decoder/49_the_decoder", "baselines/b07_decoder_49"),

    # 9. External frontiers
    ("8_external_frontiers", "active/external_frontiers"),

    # 10. docs/REPORTS
    ("docs/REPORTS/VIOLATIONS/archive", "archive/a02_superseded_reports/violations_archive"),
    ("docs/REPORTS/VIOLATIONS", "control/claim_ledger"),
    ("docs/REPORTS/POLICIES", "control/lessons"),
    ("docs/REPORTS/PUSHED_REPORT_FINAL_14.md", "archive/a01_deprecated_claims/PUSHED_REPORT_FINAL_14.md"),
    ("docs/REPORTS/PUSHED_REPORT_INFINITY.md", "archive/a01_deprecated_claims/PUSHED_REPORT_INFINITY.md"),
    ("docs/REPORTS/ROADMAP_DONE.md", "archive/a02_superseded_reports/ROADMAP_DONE.md"),
    ("docs/REPORTS/explainer.md", "archive/a02_superseded_reports/explainer.md"),
]


def tree_fingerprint(path: Path) -> Tuple[int, str]:
    h = hashlib.sha256()
    count = 0
    if path.is_file():
        h.update(path.read_bytes())
        return 1, h.hexdigest()
    for root, dirs, files in os.walk(path):
        dirs.sort()
        for fn in sorted(files):
            fp = Path(root) / fn
            rel = fp.relative_to(path).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(hashlib.sha256(fp.read_bytes()).digest())
            count += 1
    return count, h.hexdigest()


def run_git(args: List[str]) -> str:
    res = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {res.stderr.strip()}")
    return res.stdout.strip()


def main() -> int:
    dry = "--dry-run" in sys.argv
    head = run_git(["rev-parse", "HEAD"])
    status_before = run_git(["status", "--porcelain"])

    # Pre-flight: verify every source exists and no destination already exists
    missing = [src for src, _ in MOVES if not (CC / src).exists()]
    if missing:
        print("ERROR missing sources:", missing)
        return 1
    collisions = [dst for _, dst in MOVES if (CC / dst).exists()]
    if collisions:
        print("ERROR destination already exists:", collisions)
        return 1

    if dry:
        print(f"DRY RUN OK: {len(MOVES)} ordered block moves verified on HEAD {head[:12]}")
        return 0

    ledger_entries = []
    aliases = {}
    for src_rel, dst_rel in MOVES:
        src = CC / src_rel
        dst = CC / dst_rel
        n_files, pre_hash = tree_fingerprint(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        run_git(["mv", str(src.relative_to(REPO)), str(dst.relative_to(REPO))])
        post_files, post_hash = tree_fingerprint(dst)
        if post_files != n_files or post_hash != pre_hash:
            raise RuntimeError(f"Hash mismatch after move {src_rel} -> {dst_rel}")
        ledger_entries.append({
            "src": src_rel,
            "dst": dst_rel,
            "files": n_files,
            "sha256": pre_hash,
        })
        aliases[src_rel] = dst_rel

    # Clean empty shell directories left behind by git mv (if any)
    for shell in [CC / "7_decoder", CC / "docs/REPORTS"]:
        if shell.exists() and not any(shell.iterdir()):
            shell.rmdir()

    ctrl = CC / "control"
    ctrl.mkdir(parents=True, exist_ok=True)
    ledger = {
        "layer": "Layer-0A",
        "base_head": head,
        "moves_count": len(ledger_entries),
        "total_files_verified": sum(e["files"] for e in ledger_entries),
        "pinned_no_move": [
            "3_physics_complexity/16_catalytic_27b_inference/gemini_update/qwen_0.5b/",
            "4_holographic/33_mera_compression/_analytic_merged.holo",
        ],
        "status_before": status_before.splitlines(),
        "moves": ledger_entries,
    }
    (ctrl / "MOVE_LEDGER.json").write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    # Sort aliases longest-prefix first for safe deterministic path rewriting
    ordered_aliases = dict(sorted(aliases.items(), key=lambda kv: (-len(kv[0]), kv[0])))
    (ctrl / "path_aliases.json").write_text(json.dumps(ordered_aliases, indent=2) + "\n", encoding="utf-8")

    print(f"Layer-0A COMPLETE: {len(ledger_entries)} block moves, {ledger['total_files_verified']:,d} file hashes verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
