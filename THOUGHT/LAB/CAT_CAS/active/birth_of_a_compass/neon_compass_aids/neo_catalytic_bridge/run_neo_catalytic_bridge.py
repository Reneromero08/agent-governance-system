"""
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_neo_catalytic_bridge.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: disk-backed Layer-Striped cat_crashsafe + Clean-Tile ReLU + Fixed-Point RevNet bridge for NEO inference
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite systems/architectural bridge unblocking NEO catalytic inference, no complexity crossing claim.
Research-Gate: diagnostic layer-striped cat_crashsafe, clean-tile nonlinearity, and fixed-point RevNet bridge for NEO
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

HERE = Path(__file__).resolve().parent
CAT_CAS_ROOT = HERE.parents[3]
REPO_ROOT = CAT_CAS_ROOT.parents[2]
SCRATCH_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "neo_catalytic_bridge"
C_SRC = HERE / "neo_layer_striped_bridge.c"
FROZEN_OUT = HERE / "neo_catalytic_bridge_results.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_deterministic_checks(raw: Dict[str, Any]) -> Dict[str, Any]:
    e1 = raw["exp1"]
    e2 = raw["exp2"]
    e3 = raw["exp3"]
    return {
        "scratch_mode": raw["scratch_mode"],
        "forward_passes": e1["forward_passes"],
        "graph": e1["graph"],
        "weights_sha256_bank0_initial": e1["weights_sha256_bank0_initial"],
        "weights_sha256_bank1_initial": e1["weights_sha256_bank1_initial"],
        "ref_logits_sha256": e1["arm_a_raw"]["logits_sha256"],
        "arm_b_zero_logit_drift": e1["arm_b_all_mciv"]["zero_logit_drift"],
        "arm_b_logits_sha256": e1["arm_b_all_mciv"]["logits_sha256"],
        "arm_b_max_reads_le_4": e1["arm_b_all_mciv"]["max_reads"] <= 4,
        "arm_b_restored": (
            e1["arm_b_all_mciv"]["bank0_sha256_restored"]
            and e1["arm_b_all_mciv"]["bank1_sha256_restored"]
        ),
        "arm_c_zero_logit_drift": e1["arm_c_pingpong"]["zero_logit_drift"],
        "arm_c_logits_sha256": e1["arm_c_pingpong"]["logits_sha256"],
        "arm_c_max_reads_le_4": e1["arm_c_pingpong"]["max_reads"] <= 4,
        "arm_c_restored": (
            e1["arm_c_pingpong"]["bank0_sha256_restored"]
            and e1["arm_c_pingpong"]["bank1_sha256_restored"]
        ),
        "crash_raw_corrupted": e1["crash_test"]["raw_bank1_sha256_corrupted"],
        "crash_mciv_zero_drift": e1["crash_test"]["mciv_zero_logit_drift"],
        "crash_mciv_max_reads": e1["crash_test"]["mciv_max_reads"],
        "crash_restored": e1["crash_test"]["bank1_sha256_restored"],
        "crash_bank1_sha256_after": e1["crash_test"]["bank1_sha256_after_recovery"],
        "exp2": e2,
        "exp3": e3,
    }


def main() -> None:
    freeze = "--freeze" in sys.argv[1:]
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    bin_path = SCRATCH_DIR / "neo_layer_striped_bridge"
    mmap_path = SCRATCH_DIR / "neo_weights_mmap.bin"

    cmd = [
        "gcc",
        "-O3",
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Werror",
        str(C_SRC),
        "-o",
        str(bin_path),
    ]
    subprocess.run(cmd, check=True)

    try:
        proc = subprocess.run(
            [str(bin_path), str(mmap_path)],
            check=True,
            capture_output=True,
            text=True,
        )
    finally:
        if mmap_path.exists():
            mmap_path.unlink()

    raw = json.loads(proc.stdout)
    det = extract_deterministic_checks(raw)

    # Hard fail-closed invariant checks (independent of -O)
    e1 = raw["exp1"]
    e2 = raw["exp2"]
    e3 = raw["exp3"]
    checks = [
        raw["scratch_mode"] == "disk_mmap_MAP_SHARED",
        e1["graph"]["stconn_truth_1"] is True,
        e1["graph"]["stconn_truth_0"] is False,
        e1["graph"]["catalytic_stconn_ans_1"] == 1,
        e1["graph"]["catalytic_stconn_ans_0"] == 0,
        e1["graph"]["catalytic_stconn_restored"] is True,
        e1["arm_b_all_mciv"]["zero_logit_drift"] is True,
        e1["arm_b_all_mciv"]["logits_sha256"] == e1["arm_a_raw"]["logits_sha256"],
        e1["arm_b_all_mciv"]["max_reads"] <= 4,
        e1["arm_b_all_mciv"]["bank0_sha256_restored"] is True,
        e1["arm_b_all_mciv"]["bank1_sha256_restored"] is True,
        e1["arm_c_pingpong"]["zero_logit_drift"] is True,
        e1["arm_c_pingpong"]["logits_sha256"] == e1["arm_a_raw"]["logits_sha256"],
        e1["arm_c_pingpong"]["max_reads"] <= 4,
        e1["arm_c_pingpong"]["raw_word_reads"] > 0,
        e1["arm_c_pingpong"]["stconn_jobs_completed"] >= 1,
        e1["arm_c_pingpong"]["bank0_sha256_restored"] is True,
        e1["arm_c_pingpong"]["bank1_sha256_restored"] is True,
        e1["crash_test"]["raw_bank1_sha256_corrupted"] is True,
        e1["crash_test"]["mciv_zero_logit_drift"] is True,
        e1["crash_test"]["mciv_max_reads"] >= 3,
        e1["crash_test"]["mciv_max_reads"] <= 4,
        e1["crash_test"]["bank1_sha256_restored"] is True,
        e2["naive_dirty_register_relu"]["corrupted_neurons"] > 0,
        e2["naive_dirty_register_relu"]["weight_sha256_restored"] is False,
        e2["clean_tile_relu"]["corrupted_neurons"] == 0,
        e2["clean_tile_relu"]["max_abs_err"] == 0,
        e2["clean_tile_relu"]["rollback_journal_bytes"] == 0,
        e2["clean_tile_relu"]["layer2_weight_sha256_restored"] is True,
        e3["reversible_residual"]["max_abs_err"] == 0,
        e3["reversible_residual"]["rollback_journal_bytes"] == 0,
        e3["reversible_residual"]["sha256_match"] is True,
    ]
    if not all(checks):
        failed = [i for i, ok in enumerate(checks) if not ok]
        raise RuntimeError(f"NEO bridge invariant check(s) failed: {failed}")

    wall_a = float(e1["arm_a_raw"]["wall_ms"])
    wall_b = float(e1["arm_b_all_mciv"]["wall_ms"])
    wall_c = float(e1["arm_c_pingpong"]["wall_ms"])
    overhead_b = wall_b - wall_a
    overhead_c = wall_c - wall_a
    overhead_reduction_pct = (
        round(100.0 * (overhead_b - overhead_c) / overhead_b, 2)
        if overhead_b > 0
        else 0.0
    )

    payload = {
        "research_gate": "diagnostic layer-striped cat_crashsafe, clean-tile nonlinearity, and fixed-point RevNet bridge for NEO",
        "c_source_sha256": sha256_file(C_SRC),
        "all_invariants_passed": True,
        "deterministic_checks": det,
        "live_run_summary": {
            "arm_a_raw_ms": wall_a,
            "arm_b_all_mciv_ms": wall_b,
            "arm_c_pingpong_ms": wall_c,
            "arm_b_vs_raw_x": round(wall_b / wall_a, 3) if wall_a > 0 else None,
            "arm_c_vs_raw_x": round(wall_c / wall_a, 3) if wall_a > 0 else None,
            "mciv_overhead_reduction_pct": overhead_reduction_pct,
            "arm_c_raw_read_pct": e1["arm_c_pingpong"]["raw_read_pct"],
            "arm_c_mciv_read_pct": e1["arm_c_pingpong"]["mciv_read_pct"],
            "arm_c_jobs_completed": e1["arm_c_pingpong"]["stconn_jobs_completed"],
            "arm_c_mutations_bank0": e1["arm_c_pingpong"]["mutations_bank0"],
            "arm_c_mutations_bank1": e1["arm_c_pingpong"]["mutations_bank1"],
            "crash_mutations_before_kill": e1["crash_test"]["mutations_before_kill"],
            "crash_recovered_ops": e1["crash_test"]["recovered_ops"],
        },
    }

    replay_path = SCRATCH_DIR / "neo_catalytic_bridge_replay.json"
    replay_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="ascii")

    parity_msg = "frozen"
    if freeze or not FROZEN_OUT.exists():
        FROZEN_OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="ascii")
    else:
        frozen_obj = json.loads(FROZEN_OUT.read_text(encoding="utf-8"))
        if frozen_obj["deterministic_checks"] != det:
            raise RuntimeError("Deterministic check mismatch against frozen neo_catalytic_bridge_results.json")
        parity_msg = "0.0 deterministic drift vs frozen JSON (tracked file untouched)"

    print("Wave 48B | NEO Catalytic Bridge (Disk-MMAP Layer-Striped + Clean-Tile ReLU + Fixed-Point RevNet)")
    print(
        f"  Exp1 (256 passes, 1MB live weights, disk MAP_SHARED): "
        f"Raw={wall_a:.2f}ms | AllMCIV={wall_b:.2f}ms ({payload['live_run_summary']['arm_b_vs_raw_x']}x) | "
        f"LayerStriped={wall_c:.2f}ms ({payload['live_run_summary']['arm_c_vs_raw_x']}x, "
        f"raw_reads={e1['arm_c_pingpong']['raw_read_pct']}%, jobs={e1['arm_c_pingpong']['stconn_jobs_completed']}, "
        f"0 drift, 100% SHA-256 restore)"
    )
    print(
        f"  Crash SIGKILL (PUSH_FWD @ {e1['crash_test']['mutations_before_kill']} muts): "
        f"raw_corrupt=True | dead_mciv_drift=0 (max_reads={e1['crash_test']['mciv_max_reads']}) | "
        f"healed={e1['crash_test']['recovered_ops']} ops | sha256_restored=True"
    )
    print(
        f"  Exp2 Clean-Tile ReLU: naive_corrupt={e2['naive_dirty_register_relu']['corrupted_neurons']}/256 "
        f"(err={e2['naive_dirty_register_relu']['max_abs_err']}) vs "
        f"clean_tile_1024B=0/256 (err=0, journal=0B, restored=True)"
    )
    print(
        f"  Exp3 Fixed-Point RevNet (T=64, d=256): max_abs_err=0, sha256_match=True, "
        f"journal=0B vs non_reversible={e3['non_reversible_overwrite']['overwrite_journal_bytes']}B"
    )
    print(f"  Replay parity: {parity_msg}")


if __name__ == "__main__":
    main()
