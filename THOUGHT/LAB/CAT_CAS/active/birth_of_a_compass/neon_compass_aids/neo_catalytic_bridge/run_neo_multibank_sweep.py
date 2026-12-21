#!/usr/bin/env python3
"""Wave 49C: Multi-Bank (K = 2, 4, 8, 28) Disk-Mmap Sweep + Cgroup MemoryMax Contrast.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: .venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_neo_multibank_sweep.py

Uses cat_crashsafe_v2.h over a verified disk-backed MAP_SHARED file (zero POSIX shm_open):
  1. Sweeps K in {2, 4, 8, 28} banks across 4 job burst sizes on a 28-layer micro weight
     tensor (917,504 B) with matched-1-worker count (blind round-robin per-word reader vs
     Dekker seq_cst layer-striped reader), reporting overlap_fraction_pct, raw fast-path %,
     worker job/mutation counts, 0 logit drift, and 100% FIPS SHA-256 restoration.
  2. Executes a live Linux systemd-run --user --scope -p MemoryMax=48M -p MemorySwapMax=0
     cgroup head-to-head contrasting non-reclaimable private anonymous RAM (64 MiB malloc ->
     SIGKILL) vs reclaimable disk-backed MAP_SHARED catalytic borrowing (64 MiB -> rc=0,
     exact STCONN, 100% SHA-256 restore), verifying disk filesystem backing via mountinfo.

Default mode writes all scratch to <repo>/LAW/CONTRACTS/_runs/_tmp/wave49c/ and leaves
the frozen JSON artifact untouched unless --freeze is passed.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[6]
SCRATCH_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "wave49c"
C_SRC = SCRIPT_DIR / "neo_multibank_sweep.c"
FROZEN_JSON = SCRIPT_DIR / "neo_multibank_sweep_results.json"


def detect_mount_fstype(target: Path) -> str:
    """Resolve the backing filesystem type of target from /proc/self/mountinfo."""
    resolved = str(target.resolve())
    best_mp = ""
    best_fs = "unknown"
    mountinfo = Path("/proc/self/mountinfo")
    if not mountinfo.is_file():
        return best_fs
    for line in mountinfo.read_text(encoding="utf-8").splitlines():
        parts = line.split(" - ")
        if len(parts) != 2:
            continue
        left = parts[0].split()
        right = parts[1].split()
        if len(left) < 5 or not right:
            continue
        mp = left[4].replace("\\040", " ")
        if resolved == mp or resolved.startswith(mp.rstrip("/") + "/"):
            if len(mp) > len(best_mp):
                best_mp = mp
                best_fs = right[0]
    return best_fs


def check_zero_ram_shm_source(paths: List[Path]) -> Dict[str, Any]:
    hits: Dict[str, List[int]] = {}
    rx = re.compile(r"\b(?:shm_open|shmget|shmat|memfd_create)\s*\(|\"[^\"]*/(?:dev|run)/shm[^\"]*\"")
    for p in paths:
        lines: List[int] = []
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            if rx.search(line):
                lines.append(lineno)
        hits[p.name] = lines
    return {"zero_ram_shm_source_verified": all(len(v) == 0 for v in hits.values()), "matches": hits}


def run_cgroup_case(exe: Path, mode_flag: str, scratch_file: Path, mb: int, mem_max: str) -> Dict[str, Any]:
    cmd = [
        "systemd-run", "--user", "--scope", "--quiet",
        "-p", f"MemoryMax={mem_max}",
        "-p", "MemorySwapMax=0",
        str(exe), mode_flag, str(scratch_file), str(mb),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=90)
    parsed = None
    out = proc.stdout.strip()
    if out.startswith("{") and out.endswith("}"):
        try:
            parsed = json.loads(out)
        except json.JSONDecodeError:
            parsed = None
    return {
        "returncode": proc.returncode,
        "sigkill_exit": proc.returncode in (-9, 137),
        "stdout_json": parsed,
        "stderr_tail": proc.stderr.strip()[-200:] if proc.stderr else "",
    }


def run_suite(freeze: bool) -> Dict[str, Any]:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    fs_type = detect_mount_fstype(SCRATCH_DIR)
    is_disk_backed_fs = fs_type not in ("tmpfs", "ramfs", "devtmpfs", "unknown")

    exe = SCRATCH_DIR / "neo_multibank_sweep"
    sweep_file = SCRATCH_DIR / "multibank_weights.mmap"
    oom_file = SCRATCH_DIR / "oom_64mb_weights.mmap"

    comp = subprocess.run(
        ["gcc", "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", "-I", str(SCRIPT_DIR), str(C_SRC), "-o", str(exe)],
        capture_output=True, text=True, check=False, timeout=60,
    )
    if comp.returncode != 0:
        raise RuntimeError(f"Compile failed:\n{comp.stderr}")

    try:
        sw = subprocess.run([str(exe), "--sweep", str(sweep_file)], capture_output=True, text=True, check=False, timeout=90)
        if sw.returncode != 0:
            raise RuntimeError(f"Sweep failed (rc={sw.returncode}):\n{sw.stdout}\n{sw.stderr}")
        sweep_data = json.loads(sw.stdout.strip())

        oom_ctrl = run_cgroup_case(exe, "--oom-control", oom_file, 64, "48M")
        oom_cat = run_cgroup_case(exe, "--oom-catalytic", oom_file, 64, "48M")
    finally:
        for p in (exe, sweep_file, oom_file):
            p.unlink(missing_ok=True)

    rows = sweep_data["rows"]
    all_zero_drift = all(r["blind_drift"] == 0 and r["striped_drift"] == 0 for r in rows)
    all_restored = all(r["blind_restored"] and r["striped_restored"] for r in rows) and bool(sweep_data["stconn_restored"])
    all_reads_le_4 = all(r["striped_max_reads"] <= 4 for r in rows)
    stconn_exact = (sweep_data["stconn_ans_1"] == 1 and sweep_data["stconn_ans_0"] == 0)
    k28_rows = [r for r in rows if r["K"] == 28]
    all_k28_ge_95pct = len(k28_rows) == 4 and all(r["striped_raw_pct"] >= 95.0 for r in k28_rows)

    oom_cat_ok = (
        oom_cat["returncode"] == 0
        and isinstance(oom_cat["stdout_json"], dict)
        and oom_cat["stdout_json"].get("ans_1") == 1
        and oom_cat["stdout_json"].get("ans_0") == 0
        and oom_cat["stdout_json"].get("restored_exact") is True
    )
    oom_ctrl_killed = bool(oom_ctrl["sigkill_exit"])
    shm_check = check_zero_ram_shm_source([C_SRC, SCRIPT_DIR / "cat_crashsafe_v2.h", Path(__file__)])

    result: Dict[str, Any] = {
        "schema_version": "neo_multibank_sweep_v2",
        "research_gate": "diagnostic multibank sweep and disk-mmap vs anon-ram cgroup contrast with zero posix shm",
        "storage_and_shm_audit": {
            "scratch_dir": str(SCRATCH_DIR.relative_to(REPO_ROOT)),
            "scratch_fs_type": fs_type,
            "disk_backed_fs_verified": is_disk_backed_fs,
            **shm_check,
        },
        "multibank_sweep": sweep_data,
        "cgroup_oom_head_to_head": {
            "cgroup_memory_max": "48M",
            "cgroup_swap_max": "0",
            "buffer_mb": 64,
            "conventional_clean_anon_control": oom_ctrl,
            "disk_mmap_catalytic_borrowing": oom_cat,
            "conventional_sigkill_exit": oom_ctrl_killed,
            "catalytic_survived_and_restored": oom_cat_ok,
        },
        "honest_caveats": [
            "Micro 28-layer tensor (917,504 B) fits in CPU cache; it tests bank-scheduling layout, not full 2B-parameter page-fault latency.",
            "Arm B uses per-word cat_v2_concurrent_read_u64 while Arm C uses layer-level Dekker raw skipping, and overlap_fraction_pct grows with K (reported per row); speedup_vs_blind combines scheduling + layer-level dispatch.",
            "Cgroup contrast compares non-reclaimable private anonymous malloc RAM against reclaimable disk-backed MAP_SHARED page cache (trading disk backing + I/O for anon-RAM survival, not lower algorithmic space complexity); run_oom_catalytic runs single-mapping direct catalytic loops rather than concurrent multibank serving.",
        ],
        "summary_checks": {
            "all_zero_drift": all_zero_drift,
            "all_sha256_restored": all_restored,
            "all_max_reads_le_4": all_reads_le_4,
            "stconn_truth_exact": stconn_exact,
            "all_k28_fast_path_ge_95pct": all_k28_ge_95pct,
            "cgroup_oom_separation_verified": oom_ctrl_killed and oom_cat_ok,
            "disk_backed_fs_verified": is_disk_backed_fs,
            "zero_ram_shm_source_verified": shm_check["zero_ram_shm_source_verified"],
        },
        "all_invariants_passed": bool(
            all_zero_drift
            and all_restored
            and all_reads_le_4
            and stconn_exact
            and all_k28_ge_95pct
            and oom_ctrl_killed
            and oom_cat_ok
            and is_disk_backed_fs
            and shm_check["zero_ram_shm_source_verified"]
        ),
    }

    out_path = FROZEN_JSON if freeze else (SCRATCH_DIR / FROZEN_JSON.name)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description="Wave 49C Multi-Bank Sweep + Cgroup OOM Proof")
    ap.add_argument("--freeze", action="store_true", help="Write canonical frozen JSON artifact")
    args = ap.parse_args(argv)
    res = run_suite(freeze=args.freeze)
    print(json.dumps(res, indent=2))
    return 0 if res["all_invariants_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
